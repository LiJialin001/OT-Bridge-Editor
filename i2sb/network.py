# ---------------------------------------------------------------
# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# for I2SB. To view a copy of this license, see the LICENSE file.
# ---------------------------------------------------------------

import os
import pickle
import torch

from guided_diffusion.script_util import create_model
from guided_diffusion.unet_spade import UNetModelSPADE

from . import util
from .ckpt_util import (
    I2SB_IMG256_UNCOND_PKL,
    I2SB_IMG256_UNCOND_CKPT,
    I2SB_IMG256_COND_PKL,
    I2SB_IMG256_COND_CKPT,
)

from ipdb import set_trace as debug

# 在Image256Net类中添加seg参数支持


class PromptAttributeEncoder(torch.nn.Module):
    """Embed structured prompt attributes and project them to the UNet time embedding space."""

    def __init__(self, vocab_sizes, attr_embed_dim, out_dim):
        super().__init__()
        if not vocab_sizes:
            raise ValueError("prompt_vocab_sizes must be provided when use_prompt=True")
        if attr_embed_dim <= 0:
            raise ValueError("prompt_embed_dim must be positive")
        self.vocab_sizes = [int(v) for v in vocab_sizes]
        self.attr_embed_dim = int(attr_embed_dim)
        self.embeddings = torch.nn.ModuleList(
            [torch.nn.Embedding(size, self.attr_embed_dim) for size in self.vocab_sizes]
        )
        self.proj = torch.nn.Sequential(
            torch.nn.LayerNorm(self.attr_embed_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(self.attr_embed_dim, out_dim),
        )

    def forward(self, prompt):
        if prompt is None:
            return None
        if prompt.dim() == 1:
            prompt = prompt.unsqueeze(1)
        prompt = prompt.long()
        if prompt.shape[1] != len(self.embeddings):
            raise ValueError(
                f"Expected {len(self.embeddings)} prompt attributes, got {prompt.shape[1]}"
            )
        out = torch.zeros(
            prompt.shape[0], self.attr_embed_dim, device=prompt.device
        )
        for idx, embedding in enumerate(self.embeddings):
            ids = prompt[:, idx].clamp(0, self.vocab_sizes[idx] - 1)
            out = out + embedding(ids)
        return self.proj(out)


class ClipPromptEncoder(torch.nn.Module):
    """Project precomputed CLIP/BioMedCLIP text embeddings to the UNet time embedding space."""

    def __init__(self, clip_embed_dim, hidden_dim, out_dim):
        super().__init__()
        clip_embed_dim = int(clip_embed_dim)
        hidden_dim = int(hidden_dim)
        if clip_embed_dim <= 0:
            raise ValueError("clip_embed_dim must be positive for prompt_mode=clip/hybrid")
        if hidden_dim <= 0:
            raise ValueError("prompt_embed_dim must be positive")
        self.proj = torch.nn.Sequential(
            torch.nn.LayerNorm(clip_embed_dim),
            torch.nn.Linear(clip_embed_dim, hidden_dim),
            torch.nn.SiLU(),
            torch.nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, clip_prompt):
        if clip_prompt is None:
            return None
        if clip_prompt.dim() == 1:
            clip_prompt = clip_prompt.unsqueeze(0)
        return self.proj(clip_prompt.float())


class Image256Net(torch.nn.Module):
    def __init__(self, log, noise_levels, use_fp16=False, cond=False, 
                 use_seg=False, seg_channels=1, pretrained_adm=True, ckpt_dir="data/",
                 image_size=256, use_spade=False, spade_layers='all', spade_nhidden=128,
                 use_prompt=False, prompt_vocab_sizes=None, prompt_embed_dim=256,
                 prompt_mode="attrs", clip_embed_dim=0):
        super(Image256Net, self).__init__()
        
        self.cond = cond
        self.use_seg = use_seg
        self.seg_channels = seg_channels
        self.image_size = image_size
        self.use_spade = use_spade
        self.spade_layers = spade_layers
        self.spade_nhidden = spade_nhidden
        self.use_prompt = use_prompt
        self.prompt_mode = prompt_mode
        self.prompt_encoder = None
        self.clip_prompt_encoder = None
        self.prompt_fusion = None
        
        # 对512分辨率禁用预训练（没有官方512预训练模型）
        if image_size == 512:
            pretrained_adm = False
            log.info("[Net] Training 512x512 from scratch (no pretrained model available)")
        
        # 计算总输入通道数
        in_channels = 3  # 基础RGB图像
        if cond:
            in_channels += 3  # 退化图像
        # Note: 如果使用SPADE，分割图不通过concat输入，而是作为条件输入到SPADE层
        if use_seg and not use_spade:
            in_channels += seg_channels  # 分割图（仅在非SPADE模式下concat）
        
        # 根据是否使用SPADE选择不同的模型
        if use_spade:
            # 使用SPADE UNet
            ckpt_pkl = os.path.join(ckpt_dir, I2SB_IMG256_COND_PKL if cond else I2SB_IMG256_UNCOND_PKL)
            with open(ckpt_pkl, "rb") as f:
                kwargs = pickle.load(f)
            
            # 处理参数名称映射（pickle文件中可能使用不同的参数名）
            if 'num_channels' in kwargs:
                kwargs['model_channels'] = kwargs.pop('num_channels')
            
            # 处理learn_sigma到out_channels的映射
            if 'learn_sigma' in kwargs:
                learn_sigma = kwargs.pop('learn_sigma')
                kwargs['out_channels'] = 6 if learn_sigma else 3
            
            # 处理attention_resolutions（从字符串转换为tuple）
            if 'attention_resolutions' in kwargs and isinstance(kwargs['attention_resolutions'], str):
                attention_ds = []
                for res in kwargs['attention_resolutions'].split(","):
                    attention_ds.append(image_size // int(res))
                kwargs['attention_resolutions'] = tuple(attention_ds)
            
            # 处理channel_mult（从字符串转换为tuple）
            if 'channel_mult' in kwargs:
                if isinstance(kwargs['channel_mult'], str):
                    if kwargs['channel_mult'] == "":
                        # 使用默认值
                        if image_size == 512:
                            kwargs['channel_mult'] = (0.5, 1, 1, 2, 2, 4, 4)
                        elif image_size == 256:
                            kwargs['channel_mult'] = (1, 1, 2, 2, 4, 4)
                        elif image_size == 128:
                            kwargs['channel_mult'] = (1, 1, 2, 3, 4)
                        elif image_size == 64:
                            kwargs['channel_mult'] = (1, 2, 3, 4)
                    else:
                        kwargs['channel_mult'] = tuple(int(ch_mult) for ch_mult in kwargs['channel_mult'].split(","))
            
            # 处理class_cond到num_classes的映射
            if 'class_cond' in kwargs:
                class_cond = kwargs.pop('class_cond')
                if class_cond:
                    kwargs['num_classes'] = 1000  # ImageNet classes
            
            # 过滤掉不属于UNetModelSPADE的参数
            # UNetModelSPADE只接受特定参数，需要移除其他参数（如diffusion_steps等）
            valid_unet_params = {
                'image_size', 'in_channels', 'model_channels', 'out_channels',
                'num_res_blocks', 'attention_resolutions', 'dropout', 'channel_mult',
                'conv_resample', 'dims', 'num_classes', 'use_checkpoint', 'use_fp16',
                'num_heads', 'num_head_channels', 'num_heads_upsample',
                'use_scale_shift_norm', 'resblock_updown', 'use_new_attention_order',
                'label_nc', 'use_spade_at_layers', 'spade_nhidden'
            }
            
            # 移除不需要的参数
            kwargs_filtered = {k: v for k, v in kwargs.items() if k in valid_unet_params}
            
            kwargs_filtered["use_fp16"] = use_fp16
            kwargs_filtered["in_channels"] = in_channels  # 不包含分割图通道
            kwargs_filtered["image_size"] = image_size
            # SPADE specific parameters
            kwargs_filtered["label_nc"] = seg_channels
            kwargs_filtered["use_spade_at_layers"] = spade_layers
            kwargs_filtered["spade_nhidden"] = spade_nhidden
            
            self.diffusion_model = UNetModelSPADE(**kwargs_filtered)
            log.info(f"[Net] Initialized SPADE UNet with {in_channels=}, label_nc={seg_channels}, spade_layers={spade_layers}!")
            if use_prompt:
                time_embed_dim = int(kwargs_filtered["model_channels"]) * 4
                self._build_prompt_encoders(
                    prompt_vocab_sizes, int(prompt_embed_dim), time_embed_dim, int(clip_embed_dim), log
                )
        else:
            # 使用标准UNet
            ckpt_pkl = os.path.join(ckpt_dir, I2SB_IMG256_COND_PKL if cond else I2SB_IMG256_UNCOND_PKL)
            with open(ckpt_pkl, "rb") as f:
                kwargs = pickle.load(f)
            kwargs["use_fp16"] = use_fp16
            kwargs["in_channels"] = in_channels  # 修改输入通道数
            kwargs["image_size"] = image_size    # 设置图像尺寸（支持256/512等）
            
            self.diffusion_model = create_model(**kwargs)
            log.info(f"[Net] Initialized network with {in_channels=}, seg={use_seg}!")
            if use_prompt:
                time_embed_dim = int(kwargs["num_channels"]) * 4
                self._build_prompt_encoders(
                    prompt_vocab_sizes, int(prompt_embed_dim), time_embed_dim, int(clip_embed_dim), log
                )
        
        # 如果使用预训练模型，需要处理通道不匹配问题
        # Note: SPADE模式下不加载预训练权重到SPADE层，只加载基础UNet权重
        if pretrained_adm and (cond or (use_seg and not use_spade)):
            ckpt_pt = os.path.join(ckpt_dir, I2SB_IMG256_COND_CKPT if cond else I2SB_IMG256_UNCOND_CKPT)
            try:
                out = torch.load(ckpt_pt, map_location="cpu", weights_only=True)
            except TypeError:
                out = torch.load(ckpt_pt, map_location="cpu")
            
            # 处理第一层卷积的权重扩展
            if in_channels > 3 and not use_spade:
                self._extend_input_conv(out, in_channels)
            
            self.diffusion_model.load_state_dict(out, strict=False)
            log.info(f"[Net] Loaded pretrained adm {ckpt_pt=} with channel extension!")
        
        self.diffusion_model.eval()
        self.noise_levels = noise_levels

    def _build_prompt_encoders(self, prompt_vocab_sizes, prompt_embed_dim, time_embed_dim, clip_embed_dim, log):
        mode = getattr(self, "prompt_mode", "attrs")
        if mode not in ("attrs", "clip", "hybrid"):
            raise ValueError(f"Unsupported prompt_mode={mode}")
        if mode in ("attrs", "hybrid"):
            self.prompt_encoder = PromptAttributeEncoder(
                prompt_vocab_sizes, prompt_embed_dim, time_embed_dim
            )
            log.info(
                f"[Net] Enabled prompt attribute encoder with vocab_sizes={prompt_vocab_sizes}, "
                f"attr_embed_dim={prompt_embed_dim}, out_dim={time_embed_dim}!"
            )
        if mode in ("clip", "hybrid"):
            self.clip_prompt_encoder = ClipPromptEncoder(
                clip_embed_dim, prompt_embed_dim, time_embed_dim
            )
            log.info(
                f"[Net] Enabled CLIP prompt encoder with clip_embed_dim={clip_embed_dim}, "
                f"hidden_dim={prompt_embed_dim}, out_dim={time_embed_dim}!"
            )
        if mode == "hybrid":
            self.prompt_fusion = torch.nn.Sequential(
                torch.nn.LayerNorm(time_embed_dim),
                torch.nn.SiLU(),
                torch.nn.Linear(time_embed_dim, time_embed_dim),
            )
            log.info("[Net] Enabled hybrid prompt fusion (attrs + CLIP)!")
    
    def _extend_input_conv(self, state_dict, new_in_channels):
        """
        扩展输入卷积层的权重以接受更多通道
        新通道的权重初始化为0或复制原始权重
        """
        # 找到输入卷积层的键（通常是'input_blocks.0.0.weight'）
        input_conv_key = 'input_blocks.0.0.weight'
        if input_conv_key in state_dict:
            old_weight = state_dict[input_conv_key]  # [out_ch, 3, k, k]
            old_in_ch = old_weight.shape[1]
            
            # 创建新权重张量
            new_weight = torch.zeros(
                old_weight.shape[0], new_in_channels, 
                old_weight.shape[2], old_weight.shape[3]
            )
            
            # 复制原始权重
            new_weight[:, :old_in_ch, :, :] = old_weight
            
            # 新增通道初始化为小随机值或0
            # 方法1：全0（条件信息逐步学习）
            # new_weight[:, old_in_ch:, :, :] = 0
            
            # 方法2：小随机值
            # new_weight[:, old_in_ch:, :, :] = torch.randn_like(new_weight[:, old_in_ch:, :, :]) * 0.01
            
            # 方法3：复制RGB通道的平均值（适用于分割图）
            if new_in_channels > old_in_ch:
                avg_weight = old_weight.mean(dim=1, keepdim=True)
                for i in range(old_in_ch, new_in_channels):
                    new_weight[:, i:i+1, :, :] = avg_weight * 0.1
            
            state_dict[input_conv_key] = new_weight

    def _encode_prompt(self, prompt=None, clip_prompt=None):
        prompt_emb = None
        if self.prompt_encoder is not None:
            prompt_emb = self.prompt_encoder(prompt)
        if self.clip_prompt_encoder is not None:
            clip_emb = self.clip_prompt_encoder(clip_prompt)
            prompt_emb = clip_emb if prompt_emb is None else prompt_emb + clip_emb
        if prompt_emb is not None and self.prompt_fusion is not None:
            prompt_emb = self.prompt_fusion(prompt_emb)
        return prompt_emb

    def forward(self, x, steps, cond=None, seg=None, prompt=None, clip_prompt=None):
        t = self.noise_levels[steps].detach()
        assert t.dim()==1 and t.shape[0] == x.shape[0]
        prompt_emb = self._encode_prompt(prompt=prompt, clip_prompt=clip_prompt)
        
        if self.use_spade:
            # SPADE模式：分割图作为单独的条件输入，不concat到x
            inputs = [x]
            if self.cond and cond is not None:
                inputs.append(cond)
            x_input = torch.cat(inputs, dim=1) if len(inputs) > 1 else x
            
            # 将分割图传递给SPADE层
            return self.diffusion_model(x_input, t, segmap=seg, prompt_emb=prompt_emb)
        else:
            # 标准模式：拼接所有条件输入
            inputs = [x]
            if self.cond and cond is not None:
                inputs.append(cond)
            if self.use_seg and seg is not None:
                inputs.append(seg)
            
            x = torch.cat(inputs, dim=1) if len(inputs) > 1 else x
            
            return self.diffusion_model(x, t, prompt_emb=prompt_emb)
