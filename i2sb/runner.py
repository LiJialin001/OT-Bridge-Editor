# ---------------------------------------------------------------
# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# for I2SB. To view a copy of this license, see the LICENSE file.
# ---------------------------------------------------------------

import os
import numpy as np
import pickle

import torch
import torch.nn.functional as F
from torch.optim import AdamW, lr_scheduler
from torch.nn.parallel import DistributedDataParallel as DDP

from torch_ema import ExponentialMovingAverage
import torchvision.utils as tu
import torchmetrics

import distributed_util as dist_util
from evaluation import build_resnet50

from . import util
from .network import Image256Net
from .diffusion import Diffusion

from ipdb import set_trace as debug

from pathlib import Path


def build_optimizer_sched(opt, net, log):

    optim_dict = {"lr": opt.lr, 'weight_decay': opt.l2_norm}
    optimizer = AdamW(net.parameters(), **optim_dict)
    log.info(f"[Opt] Built AdamW optimizer {optim_dict=}!")

    if opt.lr_gamma < 1.0:
        sched_dict = {"step_size": opt.lr_step, 'gamma': opt.lr_gamma}
        sched = lr_scheduler.StepLR(optimizer, **sched_dict)
        log.info(f"[Opt] Built lr step scheduler {sched_dict=}!")
    else:
        sched = None

    if opt.load and getattr(opt, "reset_optimizer", False):
        log.info(f"[Opt] reset_optimizer=True; skipped optimizer/scheduler states from {opt.load}.")
    elif opt.load:
        checkpoint = torch.load(opt.load, map_location="cpu")
        if "optimizer" in checkpoint.keys():
            optimizer.load_state_dict(checkpoint["optimizer"])
            log.info(f"[Opt] Loaded optimizer ckpt {opt.load}!")
        else:
            log.warning(f"[Opt] Ckpt {opt.load} has no optimizer!")
        if sched is not None and "sched" in checkpoint.keys() and checkpoint["sched"] is not None:
            sched.load_state_dict(checkpoint["sched"])
            log.info(f"[Opt] Loaded lr sched ckpt {opt.load}!")
        else:
            log.warning(f"[Opt] Ckpt {opt.load} has no lr sched!")

    return optimizer, sched

def make_beta_schedule(n_timestep=1000, linear_start=1e-4, linear_end=2e-2):
    # return np.linspace(linear_start, linear_end, n_timestep)
    betas = (
        torch.linspace(linear_start ** 0.5, linear_end ** 0.5, n_timestep, dtype=torch.float64) ** 2
    )
    return betas.numpy()

def all_cat_cpu(opt, log, t):
    if not opt.distributed: return t.detach().cpu()
    # gathered_t = dist_util.all_gather(t.to(opt.device), log=log)
    tt = t.to(opt.device, non_blocking=True)
    tt = tt.contiguous()
    gathered_t = dist_util.all_gather(tt, log=log)
    return torch.cat(gathered_t).detach().cpu()

def _dilate_binary_mask(mask, radius):
    if radius <= 0:
        return mask
    kernel = int(radius) * 2 + 1
    return F.max_pool2d(mask, kernel_size=kernel, stride=1, padding=int(radius))

class Runner(object):
    def __init__(self, opt, log, save_opt=True):
        super(Runner,self).__init__()

        # Save opt.
        if save_opt:
            opt_pkl_path = opt.ckpt_path / "options.pkl"
            with open(opt_pkl_path, "wb") as f:
                pickle.dump(opt, f)
            log.info("Saved options pickle to {}!".format(opt_pkl_path))

        betas = make_beta_schedule(n_timestep=opt.interval, linear_end=opt.beta_max / opt.interval)
        betas = np.concatenate([betas[:opt.interval//2], np.flip(betas[:opt.interval//2])])
        self.diffusion = Diffusion(betas, opt.device)
        log.info(f"[Diffusion] Built I2SB diffusion: steps={len(betas)}!")

        noise_levels = torch.linspace(opt.t0, opt.T, opt.interval, device=opt.device) * opt.interval
        self.net = Image256Net(
            log, 
            noise_levels=noise_levels, 
            use_fp16=opt.use_fp16, 
            cond=opt.cond_x1,
            use_seg=getattr(opt, 'use_seg', False),
            seg_channels=getattr(opt, 'seg_channels', 1),
            image_size=opt.image_size,
            use_spade=getattr(opt, 'use_spade', False),
            spade_layers=getattr(opt, 'spade_layers', 'all'),
            spade_nhidden=getattr(opt, 'spade_nhidden', 128),
            use_prompt=getattr(opt, 'use_prompt', False),
            prompt_vocab_sizes=getattr(opt, 'prompt_vocab_sizes', None),
            prompt_embed_dim=getattr(opt, 'prompt_embed_dim', 256),
            prompt_mode=getattr(opt, 'prompt_mode', 'attrs'),
            clip_embed_dim=getattr(opt, 'clip_embed_dim', 0),
        )
        self.ema = ExponentialMovingAverage(self.net.parameters(), decay=opt.ema)

        if opt.load:
            checkpoint = torch.load(opt.load, map_location="cpu")
            strict = not getattr(opt, 'use_prompt', False)
            missing, unexpected = self.net.load_state_dict(checkpoint['net'], strict=strict)
            log.info(f"[Net] Loaded network ckpt: {opt.load}!")
            if missing:
                log.warning(f"[Net] Missing keys while loading ckpt: {missing[:8]}{'...' if len(missing) > 8 else ''}")
            if unexpected:
                log.warning(f"[Net] Unexpected keys while loading ckpt: {unexpected[:8]}{'...' if len(unexpected) > 8 else ''}")
            self.ema.load_state_dict(checkpoint["ema"])
            log.info(f"[Ema] Loaded ema ckpt: {opt.load}!")

        self.net.to(opt.device)
        self.ema.to(opt.device)

        self.log = log

        self.accuracy = None

    def compute_label(self, step, x0, xt):
        """ Eq 12 """
        std_fwd = self.diffusion.get_std_fwd(step, xdim=x0.shape[1:])
        label = (xt - x0) / std_fwd
        return label.detach()

    def compute_pred_x0(self, step, xt, net_out, clip_denoise=False):
        """ Given network output, recover x0. This should be the inverse of Eq 12 """
        std_fwd = self.diffusion.get_std_fwd(step, xdim=xt.shape[1:])
        pred_x0 = xt - std_fwd * net_out
        if clip_denoise: pred_x0.clamp_(-1., 1.)
        return pred_x0

    def _roi_mask_from_seg(self, seg, dilate_radius=0):
        roi = (seg > 0).float()
        # Some medical masks are stored with inverted polarity. Lesions are
        # usually the minority area, so invert only when foreground dominates.
        mean = roi.flatten(1).mean(dim=1).view(-1, 1, 1, 1)
        roi = torch.where(mean > 0.5, 1.0 - roi, roi)
        return _dilate_binary_mask(roi, dilate_radius).clamp(0, 1)

    def _channel_conv(self, x, kernel):
        channels = x.shape[1]
        weight = kernel.to(device=x.device, dtype=x.dtype).view(1, 1, *kernel.shape).repeat(channels, 1, 1, 1)
        return F.conv2d(x, weight, padding=kernel.shape[-1] // 2, groups=channels)

    def compute_roi_highfreq_loss(self, opt, pred_x0, target_x0, seg):
        if seg is None or getattr(opt, "roi_highfreq_loss_weight", 0.0) <= 0:
            return pred_x0.new_zeros(())
        roi = self._roi_mask_from_seg(seg, getattr(opt, "roi_highfreq_dilate_radius", 0))
        if roi.sum() < 1:
            return pred_x0.new_zeros(())

        pred_x0 = pred_x0.clamp(-1, 1)
        target_x0 = target_x0.clamp(-1, 1)
        denom = roi.sum() * pred_x0.shape[1] + 1e-6

        loss_type = getattr(opt, "roi_highfreq_loss", "sobel_laplacian")
        total = pred_x0.new_zeros(())
        if loss_type in ("sobel", "sobel_laplacian"):
            kx = pred_x0.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8.0
            ky = pred_x0.new_tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]) / 8.0
            pred_gx = self._channel_conv(pred_x0, kx)
            pred_gy = self._channel_conv(pred_x0, ky)
            target_gx = self._channel_conv(target_x0, kx)
            target_gy = self._channel_conv(target_x0, ky)
            total = total + ((pred_gx - target_gx).abs() * roi).sum() / denom
            total = total + ((pred_gy - target_gy).abs() * roi).sum() / denom
        if loss_type in ("laplacian", "sobel_laplacian"):
            lap = pred_x0.new_tensor([[0, 1, 0], [1, -4, 1], [0, 1, 0]]) / 4.0
            pred_lap = self._channel_conv(pred_x0, lap)
            target_lap = self._channel_conv(target_x0, lap)
            lap_loss = ((pred_lap - target_lap).abs() * roi).sum() / denom
            total = total + float(getattr(opt, "roi_highfreq_laplacian_weight", 0.5)) * lap_loss
        return total

    def sample_batch(self, opt, loader, corrupt_method):
        # 检查数据集是否包含分割图
        batch_data = next(loader)
        prompt = None
        clip_prompt = None
        has_clip_prompt = len(batch_data) == 5  # (img, seg, prompt, clip_prompt, label)
        has_prompt = len(batch_data) == 4 or has_clip_prompt  # (img, seg, prompt, label)
        has_seg = len(batch_data) == 3 or has_prompt  # (img, seg, label) / prompt variants / (img, label)
        
        if has_clip_prompt:
            clean_img, seg, prompt, clip_prompt, y = batch_data
        elif has_prompt:
            clean_img, seg, prompt, y = batch_data
        elif has_seg:
            # 数据集返回 (img, seg, label)
            if opt.corrupt == "mixture":
                # mixture corruption 返回 (clean_img, corrupt_img, y)
                # 但我们的数据集包装后返回 (img, seg, y)
                # 需要特殊处理
                clean_img, seg, y = batch_data
                # mixture需要进一步处理
                raise NotImplementedError("mixture corruption with segmentation not yet supported")
            else:
                clean_img, seg, y = batch_data
        else:
            # 兼容原始数据集 (img, label)
            if opt.corrupt == "mixture":
                clean_img, corrupt_img, y = batch_data
                seg = None
            else:
                clean_img, y = batch_data
                seg = None
        
        # 生成corruption
        if opt.corrupt == "mixture":
            mask = None
        elif "inpaint" in opt.corrupt:
            with torch.no_grad():
                corrupt_img, mask = corrupt_method(clean_img.to(opt.device))
        elif "dogm_seg" in opt.corrupt or "medical_structure_prior" in opt.corrupt or "vessel_composite" in opt.corrupt:
            # Structure-prior corruptions need the segmentation map.
            with torch.no_grad():
                corrupt_img = corrupt_method(clean_img.to(opt.device), seg=seg.to(opt.device) if seg is not None else None)
            mask = None
        elif "segmentation" in opt.corrupt:
            # segmentation需要seg参数
            with torch.no_grad():
                corrupt_img = corrupt_method(clean_img.to(opt.device), seg=seg)
            mask = None
        else:
            with torch.no_grad():
                corrupt_img = corrupt_method(clean_img.to(opt.device))
            mask = None

        # 转移到GPU
        y  = y.detach().to(opt.device)
        x0 = clean_img.detach().to(opt.device)
        x1 = corrupt_img.detach().to(opt.device)
        if mask is not None:
            mask = mask.detach().to(opt.device)
            x1 = (1. - mask) * x1 + mask * torch.randn_like(x1)
        cond = x1.detach() if opt.cond_x1 else None
        
        # 处理分割图
        if seg is not None:
            seg = seg.detach().to(opt.device)
        if prompt is not None:
            prompt = prompt.detach().long().to(opt.device)
        if clip_prompt is not None:
            clip_prompt = clip_prompt.detach().float().to(opt.device)

        if opt.add_x1_noise: # only for decolor
            x1 = x1 + torch.randn_like(x1)

        assert x0.shape == x1.shape

        return x0, x1, mask, y, cond, seg, prompt, clip_prompt

    def train(self, opt, train_dataset, val_dataset, corrupt_method):
        self.writer = util.build_log_writer(opt)
        log = self.log

        net = DDP(self.net, device_ids=[opt.device])
        ema = self.ema
        optimizer, sched = build_optimizer_sched(opt, net, log)

        train_loader = util.setup_loader(train_dataset, opt.microbatch, num_workers=opt.num_workers)
        val_loader   = util.setup_loader(val_dataset,   opt.microbatch, num_workers=opt.num_workers)

        self.resnet = None
        if self.accuracy is not None:
            self.accuracy = torchmetrics.Accuracy().to(opt.device)
            self.resnet = build_resnet50().to(opt.device)

        net.train()
        n_inner_loop = opt.batch_size // (opt.global_size * opt.microbatch)
        for it in range(opt.num_itr):
            optimizer.zero_grad()

            for _ in range(n_inner_loop):
                # ===== sample boundary pair =====
                x0, x1, mask, y, cond, seg, prompt, clip_prompt = self.sample_batch(opt, train_loader, corrupt_method)
                if getattr(opt, 'prompt_drop_prob', 0.0) > 0 and (prompt is not None or clip_prompt is not None):
                    base = prompt if prompt is not None else clip_prompt
                    drop = torch.rand(base.shape[0], device=base.device) < opt.prompt_drop_prob
                    if prompt is not None:
                        prompt = prompt.clone()
                        prompt[drop] = 0
                    if clip_prompt is not None:
                        clip_prompt = clip_prompt.clone()
                        clip_prompt[drop] = 0

                # ===== compute loss =====
                step = torch.randint(0, opt.interval, (x0.shape[0],))

                xt = self.diffusion.q_sample(step, x0, x1, ot_ode=opt.ot_ode)
                label = self.compute_label(step, x0, xt)

                pred = net(xt, step, cond=cond, seg=seg, prompt=prompt, clip_prompt=clip_prompt)
                assert xt.shape == label.shape == pred.shape

                if mask is not None:
                    pred = mask * pred
                    label = mask * label

                base_loss = F.mse_loss(pred, label)
                roi_hf_loss = pred.new_zeros(())
                if getattr(opt, "roi_highfreq_loss_weight", 0.0) > 0 and seg is not None:
                    pred_x0_for_hf = self.compute_pred_x0(step, xt, pred, clip_denoise=False)
                    roi_hf_loss = self.compute_roi_highfreq_loss(opt, pred_x0_for_hf, x0, seg)
                loss = base_loss + float(getattr(opt, "roi_highfreq_loss_weight", 0.0)) * roi_hf_loss
                loss.backward()

            optimizer.step()
            ema.update()
            if sched is not None: sched.step()

            # -------- logging --------
            msg = "train_it {}/{} | lr:{} | loss:{}".format(
                1+it,
                opt.num_itr,
                "{:.2e}".format(optimizer.param_groups[0]['lr']),
                "{:+.4f}".format(loss.item()),
            )
            if getattr(opt, "roi_highfreq_loss_weight", 0.0) > 0:
                msg += " | base:{} | roi_hf:{} | roi_hf_w:{:.3g}".format(
                    "{:+.4f}".format(base_loss.item()),
                    "{:+.4f}".format(roi_hf_loss.item()),
                    float(getattr(opt, "roi_highfreq_loss_weight", 0.0)),
                )
            log.info(msg)
            if it % 10 == 0:
                self.writer.add_scalar(it, 'loss', loss.detach())
                if getattr(opt, "roi_highfreq_loss_weight", 0.0) > 0:
                    self.writer.add_scalar(it, 'loss/base', base_loss.detach())
                    self.writer.add_scalar(it, 'loss/roi_highfreq', roi_hf_loss.detach())

            if it % 5000 == 0:
                if opt.global_rank == 0:
                    torch.save({
                        "net": self.net.state_dict(),
                        "ema": ema.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "sched": sched.state_dict() if sched is not None else sched,
                    }, opt.ckpt_path / "latest.pt")
                    log.info(f"Saved latest({it=}) checkpoint to {opt.ckpt_path=}!")
                if opt.distributed:
                    torch.distributed.barrier()

            if it == 500 or it % 3000 == 0: # 0, 0.5k, 3k, 6k 9k
                net.eval()
                self.evaluation(opt, it, val_loader, corrupt_method)
                net.train()
        self.writer.close()
        if opt.global_rank == 0:
            final_state = {
                "net": self.net.state_dict(),
                "ema": ema.state_dict(),
                "optimizer": optimizer.state_dict(),
                "sched": sched.state_dict() if sched is not None else sched,
            }
            torch.save(final_state, opt.ckpt_path / "latest.pt")
            torch.save(final_state, opt.ckpt_path / "final.pt")
            log.info(f"Saved final checkpoint to {opt.ckpt_path / 'final.pt'} and refreshed latest.pt!")
        if opt.distributed:
            torch.distributed.barrier()

    @torch.no_grad()
    def ddpm_sampling(
        self,
        opt,
        x1,
        mask=None,
        cond=None,
        seg=None,
        prompt=None,
        clip_prompt=None,
        clip_denoise=False,
        nfe=None,
        log_count=10,
        verbose=True,
        guidance_fn=None,
    ):

        # create discrete time steps that split [0, INTERVAL] into NFE sub-intervals.
        # e.g., if NFE=2 & INTERVAL=1000, then STEPS=[0, 500, 999] and 2 network
        # evaluations will be invoked, first from 999 to 500, then from 500 to 0.
        nfe = nfe or opt.interval-1
        assert 0 < nfe < opt.interval == len(self.diffusion.betas)
        steps = util.space_indices(opt.interval, nfe+1)

        # create log steps
        log_count = min(len(steps)-1, log_count)
        log_steps = [steps[i] for i in util.space_indices(len(steps)-1, log_count)]
        assert log_steps[0] == 0
        self.log.info(f"[DDPM Sampling] steps={opt.interval}, {nfe=}, {log_steps=}!")

        x1 = x1.to(opt.device)
        if cond is not None: cond = cond.to(opt.device)
        if seg is not None: seg = seg.to(opt.device)
        if prompt is not None: prompt = prompt.long().to(opt.device)
        if clip_prompt is not None: clip_prompt = clip_prompt.float().to(opt.device)
        if mask is not None:
            mask = mask.to(opt.device)
            x1 = (1. - mask) * x1 + mask * torch.randn_like(x1)

        with self.ema.average_parameters():
            self.net.eval()

            def pred_x0_fn(xt, step):
                step = torch.full((xt.shape[0],), step, device=opt.device, dtype=torch.long)
                cfg_scale = getattr(opt, 'cfg_scale', 1.0)
                has_prompt_cond = (prompt is not None) or (clip_prompt is not None)
                if has_prompt_cond and getattr(opt, 'use_prompt', False) and cfg_scale != 1.0:
                    null_prompt = torch.zeros_like(prompt) if prompt is not None else None
                    null_clip_prompt = torch.zeros_like(clip_prompt) if clip_prompt is not None else None
                    out_uncond = self.net(
                        xt, step, cond=cond, seg=seg, prompt=null_prompt, clip_prompt=null_clip_prompt
                    )
                    out_cond = self.net(
                        xt, step, cond=cond, seg=seg, prompt=prompt, clip_prompt=clip_prompt
                    )
                    out = out_uncond + cfg_scale * (out_cond - out_uncond)
                else:
                    out = self.net(xt, step, cond=cond, seg=seg, prompt=prompt, clip_prompt=clip_prompt)
                return self.compute_pred_x0(step, xt, out, clip_denoise=clip_denoise)

            xs, pred_x0 = self.diffusion.ddpm_sampling(
                steps,
                pred_x0_fn,
                x1,
                mask=mask,
                ot_ode=opt.ot_ode,
                log_steps=log_steps,
                verbose=verbose,
                guidance_fn=guidance_fn,
            )

        b, *xdim = x1.shape
        assert xs.shape == pred_x0.shape == (b, log_count, *xdim)

        return xs, pred_x0

    @torch.no_grad()
    def evaluation(self, opt, it, val_loader, corrupt_method):

        log = self.log
        log.info(f"========== Evaluation started: iter={it} ==========")

        img_clean, img_corrupt, mask, y, cond, seg, prompt, clip_prompt = self.sample_batch(opt, val_loader, corrupt_method)

        x1 = img_corrupt.to(opt.device)

        xs, pred_x0s = self.ddpm_sampling(
            opt, x1, mask=mask, cond=cond, seg=seg, prompt=prompt, clip_prompt=clip_prompt,
            clip_denoise=opt.clip_denoise, verbose=opt.global_rank==0
        )

        log.info("Collecting tensors ...")
        img_clean   = all_cat_cpu(opt, log, img_clean)
        img_corrupt = all_cat_cpu(opt, log, img_corrupt)
        y           = all_cat_cpu(opt, log, y)
        xs          = all_cat_cpu(opt, log, xs)
        pred_x0s    = all_cat_cpu(opt, log, pred_x0s)

        batch, len_t, *xdim = xs.shape
        assert img_clean.shape == img_corrupt.shape == (batch, *xdim)
        assert xs.shape == pred_x0s.shape
        assert y.shape == (batch,)
        log.info(f"Generated recon trajectories: size={xs.shape}")

        # ====== 保存到 PNG 而不是写 TensorBoard ======
        if (not hasattr(opt, "global_rank")) or opt.global_rank == 0:
            out_dir = Path(opt.log_dir) / opt.name / "images"
            out_dir.mkdir(parents=True, exist_ok=True)

            def save_png(tag: str, img: torch.Tensor, nrow=10):
                """
                img: [B,3,H,W] 或 [C,H,W]，范围 [-1,1]
                会保存为 {it:07d}_{tag}.png
                """
                # 归一化到 [0,1]，并做成网格
                grid = tu.make_grid((img.clamp(-1,1) + 1) / 2, nrow=nrow)
                fp = out_dir / f"{it:07d}_{tag.replace('/', '_')}.png"
                tu.save_image(grid, fp)   # grid是 [3,H,W]，直接可保存
                self.log.info(f"[save] {fp}")

            self.log.info("Saving images to PNG ...")
            b, len_t, *xdim = xs.shape

            img_recon = xs[:, 0, ...]  # 第一个可视化时间步的重建
            save_png("image_clean",   img_clean)
            save_png("image_corrupt", img_corrupt)
            save_png("image_recon",   img_recon)

            # 轨迹可视化：按“每个样本一行、时间步为列”来排
            # 将 (B, T, C, H, W) -> (B*T, C, H, W)，nrow=T，这样每行恰好一个样本的全时序
            save_png("traj_pred_clean", pred_x0s.reshape(-1, *xdim), nrow=len_t)
            save_png("traj_recon",      xs.reshape(-1, *xdim),      nrow=len_t)

        def log_image(tag, img, nrow=10):
            self.writer.add_image(it, tag, tu.make_grid((img+1)/2, nrow=nrow)) # [1,1] -> [0,1]

        def log_accuracy(tag, img):
            if self.accuracy is None or self.resnet is None:
                return
            pred = self.resnet(img.to(opt.device)) # input range [-1,1]
            accu = self.accuracy(pred, y.to(opt.device))
            self.writer.add_scalar(it, tag, accu)
            

        log.info("Logging images ...")
        img_recon = xs[:, 0, ...]
        log_image("image/clean",   img_clean)
        log_image("image/corrupt", img_corrupt)
        log_image("image/recon",   img_recon)
        log_image("debug/pred_clean_traj", pred_x0s.reshape(-1, *xdim), nrow=len_t)
        log_image("debug/recon_traj",      xs.reshape(-1, *xdim),      nrow=len_t)

        log.info("Logging accuracies ...")
        log_accuracy("accuracy/clean",   img_clean)
        log_accuracy("accuracy/corrupt", img_corrupt)
        log_accuracy("accuracy/recon",   img_recon)

        log.info(f"========== Evaluation finished: iter={it} ==========")
        torch.cuda.empty_cache()
