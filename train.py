# ---------------------------------------------------------------
# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# for I2SB. To view a copy of this license, see the LICENSE file.
# ---------------------------------------------------------------

from __future__ import absolute_import, division, print_function, unicode_literals

import os
import sys
import random
import argparse

import copy
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.multiprocessing as mp
from torch.multiprocessing import Process

from logger import Logger
from distributed_util import init_processes
from corruption import build_corruption
from dataset import imagenet
from i2sb import Runner, download_ckpt

try:
    import colored_traceback.always
except Exception:
    pass
from ipdb import set_trace as debug

RESULT_DIR = Path("results")

def set_seed(seed):
    # https://github.com/pytorch/pytorch/issues/7068
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) # if you are using multi-GPU.

def create_training_options():
    # --------------- basic ---------------
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed",           type=int,   default=0)
    parser.add_argument("--name",           type=str,   default=None,        help="experiment ID")
    parser.add_argument("--ckpt",           type=str,   default=None,        help="resumed checkpoint name")
    parser.add_argument("--gpu",            type=int,   default=None,        help="set only if you wish to run on a particular device")
    parser.add_argument("--n-gpu-per-node", type=int,   default=1,           help="number of gpu on each node")
    parser.add_argument("--master-address", type=str,   default='localhost', help="address for master")
    parser.add_argument("--master-port",    type=str,   default='6036',      help="port for distributed init")
    parser.add_argument("--node-rank",      type=int,   default=0,           help="the index of node")
    parser.add_argument("--num-proc-node",  type=int,   default=1,           help="The number of nodes in multi node env")
    # parser.add_argument("--amp",            action="store_true")

    # --------------- SB model ---------------
    parser.add_argument("--image-size",     type=int,   default=256)
    parser.add_argument("--corrupt",        type=str,   default=None,        help="restoration task")
    parser.add_argument("--t0",             type=float, default=1e-4,        help="sigma start time in network parametrization")
    parser.add_argument("--T",              type=float, default=1.,          help="sigma end time in network parametrization")
    parser.add_argument("--interval",       type=int,   default=1000,        help="number of interval")
    parser.add_argument("--beta-max",       type=float, default=0.3,         help="max diffusion for the diffusion model")
    # parser.add_argument("--beta-min",       type=float, default=0.1)
    parser.add_argument("--ot-ode",         action="store_true",             help="use OT-ODE model")
    parser.add_argument("--clip-denoise",   action="store_true",             help="clamp predicted image to [-1,1] at each")

    # optional configs for conditional network
    parser.add_argument("--cond-x1",        action="store_true",             help="conditional the network on degraded images")
    parser.add_argument("--add-x1-noise",   action="store_true",             help="add noise to conditional network")

    # --------------- prompt conditioning ---------------
    parser.add_argument("--use-prompt",     action="store_true",             help="condition I2SB on structured prompt attributes")
    parser.add_argument("--prompt-mode",    type=str,   default="attrs",     choices=["attrs", "clip", "hybrid"], help="prompt representation")
    parser.add_argument("--prompt-embed-dim", type=int, default=256,          help="fallback prompt embedding dim")
    parser.add_argument("--clip-embed-dim", type=int,   default=0,            help="CLIP text embedding dim; inferred from cache for SegMed")
    parser.add_argument("--prompt-drop-prob", type=float, default=0.0,        help="classifier-free prompt dropout probability")
    parser.add_argument("--cfg-scale",      type=float, default=1.0,          help="prompt CFG scale at sampling time")

    # --------------- optimizer and loss ---------------
    parser.add_argument("--batch-size",     type=int,   default=256)
    parser.add_argument("--microbatch",     type=int,   default=2,           help="accumulate gradient over microbatch until full batch-size")
    parser.add_argument("--num-workers",    type=int,   default=4,           help="DataLoader worker processes per rank")
    parser.add_argument("--num-itr",        type=int,   default=1000000,     help="training iteration")
    parser.add_argument("--lr",             type=float, default=5e-5,        help="learning rate")
    parser.add_argument("--lr-gamma",       type=float, default=0.99,        help="learning rate decay ratio")
    parser.add_argument("--lr-step",        type=int,   default=1000,        help="learning rate decay step size")
    parser.add_argument("--l2-norm",        type=float, default=0.0)
    parser.add_argument("--ema",            type=float, default=0.99)
    parser.add_argument("--reset-optimizer", action="store_true",            help="load model/EMA from checkpoint but start a fresh optimizer and scheduler")

    # --------------- path and logging ---------------
    parser.add_argument("--dataset-dir",    type=Path,  default="/mnt/CAG_Dataset/datasets/CAG_small_512",  help="path to LMDB dataset")
    parser.add_argument("--log-dir",        type=Path,  default=".log",      help="path to log std outputs and writer data")
    parser.add_argument("--log-writer",     type=str,   default=None,        help="log writer: can be tensorbard, wandb, or None")
    parser.add_argument("--wandb-api-key",  type=str,   default=None,        help="unique API key of your W&B account; see https://wandb.ai/authorize")
    parser.add_argument("--wandb-user",     type=str,   default=None,        help="user name of your W&B account")

    # --------------- dataset format ---------------
    parser.add_argument("--dataset-format", type=str,   default="lmdb", choices=["lmdb", "segmed"], help="dataset backend")
    parser.add_argument("--segmed-root",    type=Path,  default=None,        help="path to Seg-Med-data root")
    parser.add_argument("--segmed-datasets", type=str,  default="all",       help="comma separated Seg-Med dataset names, or all")
    parser.add_argument("--segmed-prompt-variant", type=str, default="original", help="test prompt variant")
    parser.add_argument("--segmed-mask-threshold", type=float, default=0.5,  help="threshold for binarizing Seg-Med masks")
    parser.add_argument("--segmed-drop-duplicates", action="store_true",     help="drop duplicate prompt rows")
    parser.add_argument("--segmed-limit-per-dataset", type=int, default=0,   help="optional cap per dataset for debugging")
    parser.add_argument("--segmed-empty-val-fallback", type=str, default="train", choices=["train"], help="fallback for empty val splits")
    parser.add_argument("--segmed-clip-cache", type=Path, default=None,       help="precomputed CLIP text embedding cache for prompt_mode=clip/hybrid")
    parser.add_argument("--segmed-modality-oversample", type=str, default="", help="train-only modality oversampling, e.g. endoscopy=2,dermoscopy=3,ultrasound=2")

    # --------------- ROI high-frequency auxiliary loss ---------------
    parser.add_argument("--roi-highfreq-loss-weight", type=float, default=0.0, help="weight for lesion-ROI high-frequency reconstruction loss on pred_x0")
    parser.add_argument("--roi-highfreq-loss", type=str, default="sobel_laplacian", choices=["sobel", "laplacian", "sobel_laplacian"], help="ROI high-frequency loss type")
    parser.add_argument("--roi-highfreq-dilate-radius", type=int, default=3, help="dilate lesion mask before ROI high-frequency loss")
    parser.add_argument("--roi-highfreq-laplacian-weight", type=float, default=0.5, help="relative Laplacian term weight when using sobel_laplacian")
    
    # --------------- segmentation specific ---------------
    parser.add_argument("--seg-dir",        type=Path,  default=None,        help="path to segmentation maps directory (optional, auto-detect if not provided)")
    parser.add_argument("--invert-seg",     action="store_true",             help="invert segmentation map (black bg + white vessel -> white bg + black vessel)")
    
    # --------------- SPADE specific ---------------
    parser.add_argument("--use-spade",      action="store_true",             help="use SPADE (Spatially-Adaptive Normalization) for segmentation conditioning")
    parser.add_argument("--spade-layers",   type=str,   default='all',       help="where to apply SPADE: 'all', 'decoder', 'encoder', or 'middle'")
    parser.add_argument("--spade-nhidden",  type=int,   default=128,         help="hidden dimension for SPADE MLP")

    opt = parser.parse_args()

    # ========= auto setup =========
    opt.device='cuda' if opt.gpu is None else f'cuda:{opt.gpu}'
    if opt.name is None:
        opt.name = opt.corrupt
    opt.distributed = opt.n_gpu_per_node > 1
    opt.use_fp16 = False # disable fp16 for training

    # log ngc meta data
    if "NGC_JOB_ID" in os.environ.keys():
        opt.ngc_job_id = os.environ["NGC_JOB_ID"]

    # ========= path handle =========
    os.makedirs(opt.log_dir, exist_ok=True)
    opt.ckpt_path = RESULT_DIR / opt.name
    os.makedirs(opt.ckpt_path, exist_ok=True)

    if opt.ckpt is not None:
        ckpt_file = RESULT_DIR / opt.ckpt / "latest.pt"
        assert ckpt_file.exists()
        print(f"Loading checkpoint from {ckpt_file}")
        opt.load = ckpt_file
    else:
        opt.load = None

    # ========= auto assert =========
    assert opt.batch_size % opt.microbatch == 0, f"{opt.batch_size=} is not dividable by {opt.microbatch}!"
    return opt

def main(opt):
    log = Logger(opt.global_rank, opt.log_dir)
    log.info("=======================================================")
    log.info("         Image-to-Image Schrodinger Bridge")
    log.info("=======================================================")
    log.info("Command used:\n{}".format(" ".join(sys.argv)))
    log.info(f"Experiment ID: {opt.name}")

    # set seed: make sure each gpu has differnet seed!
    if opt.seed is not None:
        set_seed(opt.seed + opt.global_rank)

    if opt.dataset_format == "segmed":
        from dataset.segmed_prompt_dataset import PROMPT_ATTR_VOCAB_SIZES, build_segmed_dataset

        train_dataset = build_segmed_dataset(opt, log, train=True)
        val_dataset = build_segmed_dataset(opt, log, train=False)
        opt.use_seg = True
        opt.seg_channels = 1
        opt.use_prompt = True
        opt.prompt_num_attrs = len(PROMPT_ATTR_VOCAB_SIZES)
        opt.prompt_vocab_sizes = PROMPT_ATTR_VOCAB_SIZES
        opt.use_clip_prompt = opt.prompt_mode in ("clip", "hybrid")
        if opt.use_clip_prompt:
            opt.clip_embed_dim = getattr(train_dataset, "clip_embedding_dim", opt.clip_embed_dim)
            if not opt.clip_embed_dim:
                raise ValueError("Could not infer clip_embed_dim from --segmed-clip-cache")
        log.info(
            f"[Prompt] Enabled prompt conditioning: mode={opt.prompt_mode}, "
            f"vocab_sizes={opt.prompt_vocab_sizes}, clip_embed_dim={getattr(opt, 'clip_embed_dim', 0)}"
        )
    else:
        # build imagenet dataset
        train_dataset = imagenet.build_lmdb_dataset(opt, log, train=True)
        val_dataset   = imagenet.build_lmdb_dataset(opt, log, train=False)
        # note: images should be normalized to [-1,1] for corruption methods to work properly

    if opt.dataset_format != "segmed" and opt.corrupt == "mixture":
        import corruption.mixture as mix
        train_dataset = mix.MixtureCorruptDatasetTrain(opt, train_dataset)
        val_dataset = mix.MixtureCorruptDatasetVal(opt, val_dataset)
    elif opt.dataset_format != "segmed" and (
        "dogm_seg" in opt.corrupt
        or "medical_structure_prior" in opt.corrupt
        or "vessel_composite" in opt.corrupt
    ):
        # 使用分割图wrapper for dogm_seg corruption
        from dataset.segmentation_dataset import SegmentationLMDBWrapper
        
        # 自动检测分割图目录
        seg_dir = getattr(opt, 'seg_dir', None)
        if seg_dir is None:
            # 尝试从dataset_dir自动检测
            dataset_dir = Path(opt.dataset_dir)
            train_seg_dir = dataset_dir / "train_annotations"
            val_seg_dir = dataset_dir / "val_annotations"
            
            if train_seg_dir.exists() and val_seg_dir.exists():
                log.info(f"[Dataset] Auto-detected segmentation directories:")
                log.info(f"[Dataset]   train: {train_seg_dir}")
                log.info(f"[Dataset]   val:   {val_seg_dir}")
                train_seg_dir = str(train_seg_dir)
                val_seg_dir = str(val_seg_dir)
            else:
                log.warning(f"[Dataset] No segmentation directory found in {dataset_dir}")
                log.warning(f"[Dataset] Expected: {train_seg_dir} and {val_seg_dir}")
                train_seg_dir = seg_dir
                val_seg_dir = seg_dir
        else:
            train_seg_dir = seg_dir
            val_seg_dir = seg_dir
        
        invert_seg = getattr(opt, 'invert_seg', True)  # 默认反转（黑底白血管→白底黑血管）
        train_dataset = SegmentationLMDBWrapper(train_dataset, seg_dir=train_seg_dir, image_size=opt.image_size, invert_seg=invert_seg)
        val_dataset = SegmentationLMDBWrapper(val_dataset, seg_dir=val_seg_dir, image_size=opt.image_size, invert_seg=invert_seg)
        log.info(f"[Dataset] Wrapped with SegmentationLMDBWrapper for structure-aware corruption")
        log.info(f"[Dataset] train_seg_dir={train_seg_dir}, val_seg_dir={val_seg_dir}, invert_seg={invert_seg}")
        
        opt.use_seg = "vessel_composite" not in opt.corrupt
        opt.seg_channels = 1
    elif opt.dataset_format != "segmed" and "segmentation" in opt.corrupt:
        # 使用分割图wrapper
        from dataset.segmentation_dataset import SegmentationLMDBWrapper
        seg_dir = getattr(opt, 'seg_dir', None)
        invert_seg = getattr(opt, 'invert_seg', True)  # 默认反转（黑底白血管→白底黑血管）
        train_dataset = SegmentationLMDBWrapper(train_dataset, seg_dir=seg_dir, image_size=opt.image_size, invert_seg=invert_seg)
        val_dataset = SegmentationLMDBWrapper(val_dataset, seg_dir=seg_dir, image_size=opt.image_size, invert_seg=invert_seg)
        log.info(f"[Dataset] Wrapped with SegmentationLMDBWrapper, seg_dir={seg_dir}, invert_seg={invert_seg}")
        
        # 设置use_seg标志，表示数据集包含分割图
        opt.use_seg = True
        opt.seg_channels = 1  # 单通道分割图
    
    # 如果使用SPADE但不是segmentation corruption，也需要加载分割图
    # 这种情况下分割图作为条件控制，而不是作为corruption的输入
    if (
        opt.dataset_format != "segmed"
        and getattr(opt, 'use_spade', False)
        and "segmentation" not in opt.corrupt
        and "dogm_seg" not in opt.corrupt
        and "medical_structure_prior" not in opt.corrupt
        and "vessel_composite" not in opt.corrupt
    ):
        from dataset.segmentation_dataset import SegmentationLMDBWrapper
        seg_dir = getattr(opt, 'seg_dir', None)
        invert_seg = getattr(opt, 'invert_seg', True)
        train_dataset = SegmentationLMDBWrapper(train_dataset, seg_dir=seg_dir, image_size=opt.image_size, invert_seg=invert_seg)
        val_dataset = SegmentationLMDBWrapper(val_dataset, seg_dir=seg_dir, image_size=opt.image_size, invert_seg=invert_seg)
        log.info(f"[Dataset] Using SPADE with {opt.corrupt} corruption: wrapped with SegmentationLMDBWrapper for condition control")
        log.info(f"[Dataset] seg_dir={seg_dir}, invert_seg={invert_seg}")
        
        opt.use_seg = True
        opt.seg_channels = 1

    # build corruption method
    corrupt_method = build_corruption(opt, log)

    run = Runner(opt, log)
    run.train(opt, train_dataset, val_dataset, corrupt_method)
    log.info("Finish!")

if __name__ == '__main__':
    mp.set_start_method("spawn", force=True)
    opt = create_training_options()

    assert opt.corrupt is not None

    # one-time download: ADM checkpoint
    download_ckpt("data/")

    if opt.distributed:
        size = opt.n_gpu_per_node

        processes = []
        for rank in range(size):
            opt = copy.deepcopy(opt)
            opt.local_rank = rank
            global_rank = rank + opt.node_rank * opt.n_gpu_per_node
            global_size = opt.num_proc_node * opt.n_gpu_per_node
            opt.global_rank = global_rank
            opt.global_size = global_size
            print('Node rank %d, local proc %d, global proc %d, global_size %d' % (opt.node_rank, rank, global_rank, global_size))
            p = Process(target=init_processes, args=(global_rank, global_size, main, opt))
            p.start()
            processes.append(p)

        for p in processes:
            p.join()
    else:
        torch.cuda.set_device(0)
        opt.global_rank = 0
        opt.local_rank = 0
        opt.global_size = 1
        init_processes(0, opt.n_gpu_per_node, main, opt)
