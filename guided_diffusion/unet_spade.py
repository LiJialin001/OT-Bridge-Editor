# ---------------------------------------------------------------
# UNet with SPADE conditioning
# Modified from guided_diffusion/unet.py to support SPADE normalization
# ---------------------------------------------------------------

import math
import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F

from .fp16_util import convert_module_to_f16, convert_module_to_f32
from .nn import (
    checkpoint,
    conv_nd,
    linear,
    avg_pool_nd,
    zero_module,
    normalization,
    timestep_embedding,
)
from .unet import (
    AttentionBlock,
    Upsample,
    Downsample,
    ResBlock,
    TimestepEmbedSequential,
)
from .spade import SPADEResBlock, TimestepSPADESequential


class UNetModelSPADE(nn.Module):
    """
    UNet model with SPADE (Spatially-Adaptive Normalization) conditioning.
    
    This model uses SPADE normalization in ResBlocks to condition on segmentation maps.
    
    Args:
        label_nc: number of channels in the segmentation map (typically 1 for single-class)
        use_spade_at_layers: which layers to use SPADE ('all', 'decoder', or 'middle')
        spade_nhidden: hidden dimension for SPADE mlp
    """
    
    def __init__(
        self,
        image_size,
        in_channels,
        model_channels,
        out_channels,
        num_res_blocks,
        attention_resolutions,
        dropout=0,
        channel_mult=(1, 2, 4, 8),
        conv_resample=True,
        dims=2,
        num_classes=None,
        use_checkpoint=False,
        use_fp16=False,
        num_heads=1,
        num_head_channels=-1,
        num_heads_upsample=-1,
        use_scale_shift_norm=False,
        resblock_updown=False,
        use_new_attention_order=False,
        # SPADE specific parameters
        label_nc=1,
        use_spade_at_layers='all',  # 'all', 'decoder', 'middle', or 'encoder'
        spade_nhidden=128,
    ):
        super().__init__()

        if num_heads_upsample == -1:
            num_heads_upsample = num_heads

        self.image_size = image_size
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks
        self.attention_resolutions = attention_resolutions
        self.dropout = dropout
        self.channel_mult = channel_mult
        self.conv_resample = conv_resample
        self.num_classes = num_classes
        self.use_checkpoint = use_checkpoint
        self.dtype = th.float16 if use_fp16 else th.float32
        self.num_heads = num_heads
        self.num_head_channels = num_head_channels
        self.num_heads_upsample = num_heads_upsample
        
        # SPADE parameters
        self.label_nc = label_nc
        self.use_spade_at_layers = use_spade_at_layers
        self.spade_nhidden = spade_nhidden

        time_embed_dim = model_channels * 4
        self.time_embed = nn.Sequential(
            linear(model_channels, time_embed_dim),
            nn.SiLU(),
            linear(time_embed_dim, time_embed_dim),
        )

        if self.num_classes is not None:
            self.label_emb = nn.Embedding(num_classes, time_embed_dim)

        ch = input_ch = int(channel_mult[0] * model_channels)
        self.input_blocks = nn.ModuleList(
            [TimestepEmbedSequential(conv_nd(dims, in_channels, ch, 3, padding=1))]
        )
        self._feature_size = ch
        input_block_chans = [ch]
        ds = 1
        
        # Build encoder (input blocks)
        for level, mult in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                use_spade = self._should_use_spade('encoder', level)
                
                if use_spade:
                    layers = [
                        SPADEResBlock(
                            ch,
                            time_embed_dim,
                            dropout,
                            label_nc=label_nc,
                            out_channels=int(mult * model_channels),
                            dims=dims,
                            use_checkpoint=use_checkpoint,
                            nhidden=spade_nhidden,
                        )
                    ]
                else:
                    layers = [
                        ResBlock(
                            ch,
                            time_embed_dim,
                            dropout,
                            out_channels=int(mult * model_channels),
                            dims=dims,
                            use_checkpoint=use_checkpoint,
                            use_scale_shift_norm=use_scale_shift_norm,
                        )
                    ]
                
                ch = int(mult * model_channels)
                if ds in attention_resolutions:
                    layers.append(
                        AttentionBlock(
                            ch,
                            use_checkpoint=use_checkpoint,
                            num_heads=num_heads,
                            num_head_channels=num_head_channels,
                            use_new_attention_order=use_new_attention_order,
                        )
                    )
                
                if use_spade:
                    self.input_blocks.append(TimestepSPADESequential(*layers))
                else:
                    self.input_blocks.append(TimestepEmbedSequential(*layers))
                self._feature_size += ch
                input_block_chans.append(ch)
                
            if level != len(channel_mult) - 1:
                out_ch = ch
                use_spade = self._should_use_spade('encoder', level)
                
                if use_spade:
                    block = SPADEResBlock(
                        ch,
                        time_embed_dim,
                        dropout,
                        label_nc=label_nc,
                        out_channels=out_ch,
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        down=True,
                        nhidden=spade_nhidden,
                    ) if resblock_updown else Downsample(ch, conv_resample, dims=dims, out_channels=out_ch)
                    self.input_blocks.append(
                        TimestepSPADESequential(block) if resblock_updown else TimestepEmbedSequential(block)
                    )
                else:
                    self.input_blocks.append(
                        TimestepEmbedSequential(
                            ResBlock(
                                ch,
                                time_embed_dim,
                                dropout,
                                out_channels=out_ch,
                                dims=dims,
                                use_checkpoint=use_checkpoint,
                                use_scale_shift_norm=use_scale_shift_norm,
                                down=True,
                            )
                            if resblock_updown
                            else Downsample(ch, conv_resample, dims=dims, out_channels=out_ch)
                        )
                    )
                ch = out_ch
                input_block_chans.append(ch)
                ds *= 2
                self._feature_size += ch

        # Build middle block
        use_spade_middle = self._should_use_spade('middle', 0)
        
        if use_spade_middle:
            self.middle_block = TimestepSPADESequential(
                SPADEResBlock(
                    ch,
                    time_embed_dim,
                    dropout,
                    label_nc=label_nc,
                    dims=dims,
                    use_checkpoint=use_checkpoint,
                    nhidden=spade_nhidden,
                ),
                AttentionBlock(
                    ch,
                    use_checkpoint=use_checkpoint,
                    num_heads=num_heads,
                    num_head_channels=num_head_channels,
                    use_new_attention_order=use_new_attention_order,
                ),
                SPADEResBlock(
                    ch,
                    time_embed_dim,
                    dropout,
                    label_nc=label_nc,
                    dims=dims,
                    use_checkpoint=use_checkpoint,
                    nhidden=spade_nhidden,
                ),
            )
        else:
            self.middle_block = TimestepEmbedSequential(
                ResBlock(
                    ch,
                    time_embed_dim,
                    dropout,
                    dims=dims,
                    use_checkpoint=use_checkpoint,
                    use_scale_shift_norm=use_scale_shift_norm,
                ),
                AttentionBlock(
                    ch,
                    use_checkpoint=use_checkpoint,
                    num_heads=num_heads,
                    num_head_channels=num_head_channels,
                    use_new_attention_order=use_new_attention_order,
                ),
                ResBlock(
                    ch,
                    time_embed_dim,
                    dropout,
                    dims=dims,
                    use_checkpoint=use_checkpoint,
                    use_scale_shift_norm=use_scale_shift_norm,
                ),
            )
        self._feature_size += ch

        # Build decoder (output blocks)
        self.output_blocks = nn.ModuleList([])
        for level, mult in list(enumerate(channel_mult))[::-1]:
            for i in range(num_res_blocks + 1):
                ich = input_block_chans.pop()
                use_spade = self._should_use_spade('decoder', level)
                
                if use_spade:
                    layers = [
                        SPADEResBlock(
                            ch + ich,
                            time_embed_dim,
                            dropout,
                            label_nc=label_nc,
                            out_channels=int(model_channels * mult),
                            dims=dims,
                            use_checkpoint=use_checkpoint,
                            nhidden=spade_nhidden,
                        )
                    ]
                else:
                    layers = [
                        ResBlock(
                            ch + ich,
                            time_embed_dim,
                            dropout,
                            out_channels=int(model_channels * mult),
                            dims=dims,
                            use_checkpoint=use_checkpoint,
                            use_scale_shift_norm=use_scale_shift_norm,
                        )
                    ]
                
                ch = int(model_channels * mult)
                if ds in attention_resolutions:
                    layers.append(
                        AttentionBlock(
                            ch,
                            use_checkpoint=use_checkpoint,
                            num_heads=num_heads_upsample,
                            num_head_channels=num_head_channels,
                            use_new_attention_order=use_new_attention_order,
                        )
                    )
                if level and i == num_res_blocks:
                    out_ch = ch
                    if use_spade and resblock_updown:
                        layers.append(
                            SPADEResBlock(
                                ch,
                                time_embed_dim,
                                dropout,
                                label_nc=label_nc,
                                out_channels=out_ch,
                                dims=dims,
                                use_checkpoint=use_checkpoint,
                                up=True,
                                nhidden=spade_nhidden,
                            )
                        )
                    else:
                        layers.append(
                            ResBlock(
                                ch,
                                time_embed_dim,
                                dropout,
                                out_channels=out_ch,
                                dims=dims,
                                use_checkpoint=use_checkpoint,
                                use_scale_shift_norm=use_scale_shift_norm,
                                up=True,
                            )
                            if resblock_updown
                            else Upsample(ch, conv_resample, dims=dims, out_channels=out_ch)
                        )
                    ds //= 2
                
                if use_spade:
                    self.output_blocks.append(TimestepSPADESequential(*layers))
                else:
                    self.output_blocks.append(TimestepEmbedSequential(*layers))
                self._feature_size += ch

        self.out = nn.Sequential(
            normalization(ch),
            nn.SiLU(),
            zero_module(conv_nd(dims, input_ch, out_channels, 3, padding=1)),
        )

    def _should_use_spade(self, block_type, level):
        """Determine if SPADE should be used at this block."""
        if self.use_spade_at_layers == 'all':
            return True
        elif self.use_spade_at_layers == 'decoder':
            return block_type == 'decoder'
        elif self.use_spade_at_layers == 'encoder':
            return block_type == 'encoder'
        elif self.use_spade_at_layers == 'middle':
            return block_type == 'middle'
        elif self.use_spade_at_layers == 'none':
            return False
        else:
            return False

    def convert_to_fp16(self):
        """Convert the torso of the model to float16."""
        self.input_blocks.apply(convert_module_to_f16)
        self.middle_block.apply(convert_module_to_f16)
        self.output_blocks.apply(convert_module_to_f16)

    def convert_to_fp32(self):
        """Convert the torso of the model to float32."""
        self.input_blocks.apply(convert_module_to_f32)
        self.middle_block.apply(convert_module_to_f32)
        self.output_blocks.apply(convert_module_to_f32)

    def forward(self, x, timesteps, segmap=None, y=None, prompt_emb=None):
        """
        Apply the model to an input batch.

        Args:
            x: [N x C x H x W] Tensor of inputs.
            timesteps: 1-D batch of timesteps.
            segmap: [N x label_nc x H x W] Tensor of segmentation maps, or None.
                   If None, SPADE layers will use normal GroupNorm without modulation.
            y: [N] Tensor of labels, if class-conditional.
            prompt_emb: [N x time_embed_dim] Tensor for structured prompt conditioning.
        
        Returns:
            [N x C x H x W] Tensor of outputs.
        """
        assert (y is not None) == (
            self.num_classes is not None
        ), "must specify y if and only if the model is class-conditional"

        hs = []
        emb = self.time_embed(timestep_embedding(timesteps, self.model_channels))

        if self.num_classes is not None:
            assert y.shape == (x.shape[0],)
            emb = emb + self.label_emb(y)
        if prompt_emb is not None:
            assert prompt_emb.shape == emb.shape, f"{prompt_emb.shape=} must match {emb.shape=}"
            emb = emb + prompt_emb.to(device=emb.device, dtype=emb.dtype)

        h = x.type(self.dtype)
        
        # Encoder
        for module in self.input_blocks:
            if isinstance(module, TimestepSPADESequential):
                h = module(h, emb, segmap)
            else:
                h = module(h, emb)
            hs.append(h)
        
        # Middle
        if isinstance(self.middle_block, TimestepSPADESequential):
            h = self.middle_block(h, emb, segmap)
        else:
            h = self.middle_block(h, emb)
        
        # Decoder
        for module in self.output_blocks:
            h = th.cat([h, hs.pop()], dim=1)
            if isinstance(module, TimestepSPADESequential):
                h = module(h, emb, segmap)
            else:
                h = module(h, emb)
        
        h = h.type(x.dtype)
        return self.out(h)
