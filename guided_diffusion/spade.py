# ---------------------------------------------------------------
# SPADE (Spatially-Adaptive Normalization) implementation
# Based on "Semantic Image Synthesis with Spatially-Adaptive Normalization"
# https://arxiv.org/abs/1903.07291
# ---------------------------------------------------------------

import torch
import torch.nn as nn
import torch.nn.functional as F
from .nn import conv_nd, normalization


class SPADE(nn.Module):
    """
    SPADE (Spatially-Adaptive Normalization) module.
    
    Args:
        norm_nc: number of channels in the normalized feature map
        label_nc: number of channels in the segmentation map
        nhidden: number of hidden channels in the SPADE generator network
    """
    
    def __init__(self, norm_nc, label_nc, nhidden=128):
        super().__init__()
        
        self.param_free_norm = nn.GroupNorm(32, norm_nc, affine=False)
        
        # The dimension of the intermediate embedding space. Yes, hardcoded.
        nhidden = nhidden
        
        self.mlp_shared = nn.Sequential(
            nn.Conv2d(label_nc, nhidden, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.mlp_gamma = nn.Conv2d(nhidden, norm_nc, kernel_size=3, padding=1)
        self.mlp_beta = nn.Conv2d(nhidden, norm_nc, kernel_size=3, padding=1)

    def forward(self, x, segmap):
        """
        Forward pass of SPADE.
        
        Args:
            x: input feature map [N, C, H, W]
            segmap: segmentation map [N, label_nc, H', W'] or None
        
        Returns:
            normalized and modulated feature map
        """
        # Part 1. generate parameter-free normalized activations
        normalized = self.param_free_norm(x)

        # If no segmentation provided, return normalized features without modulation
        if segmap is None:
            return normalized

        # Part 2. produce scaling and bias conditioned on semantic map
        # Resize segmentation map to match feature map size
        segmap = F.interpolate(segmap, size=x.size()[2:], mode='nearest')
        
        actv = self.mlp_shared(segmap)
        gamma = self.mlp_gamma(actv)
        beta = self.mlp_beta(actv)

        # apply scale and bias
        out = normalized * (1 + gamma) + beta

        return out


class SPADEResBlock(nn.Module):
    """
    ResBlock with SPADE normalization.
    
    This replaces the standard GroupNorm in ResBlock with SPADE.
    """
    
    def __init__(
        self,
        channels,
        emb_channels,
        dropout,
        label_nc,
        out_channels=None,
        use_conv=False,
        dims=2,
        use_checkpoint=False,
        up=False,
        down=False,
        nhidden=128,
    ):
        super().__init__()
        from .unet import Upsample, Downsample
        from .nn import zero_module, linear
        
        self.channels = channels
        self.emb_channels = emb_channels
        self.dropout = dropout
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.use_checkpoint = use_checkpoint
        self.label_nc = label_nc

        # First SPADE + activation + conv
        self.spade1 = SPADE(channels, label_nc, nhidden=nhidden)
        self.conv1 = conv_nd(dims, channels, self.out_channels, 3, padding=1)
        self.act1 = nn.SiLU()

        self.updown = up or down

        if up:
            from .unet import Upsample
            self.h_upd = Upsample(channels, False, dims)
            self.x_upd = Upsample(channels, False, dims)
        elif down:
            from .unet import Downsample
            self.h_upd = Downsample(channels, False, dims)
            self.x_upd = Downsample(channels, False, dims)
        else:
            self.h_upd = self.x_upd = nn.Identity()

        # Time embedding
        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            linear(emb_channels, self.out_channels),
        )
        
        # Second SPADE + activation + dropout + conv
        self.spade2 = SPADE(self.out_channels, label_nc, nhidden=nhidden)
        self.act2 = nn.SiLU()
        self.dropout_layer = nn.Dropout(p=dropout)
        self.conv2 = zero_module(conv_nd(dims, self.out_channels, self.out_channels, 3, padding=1))

        # Skip connection
        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        elif use_conv:
            self.skip_connection = conv_nd(dims, channels, self.out_channels, 3, padding=1)
        else:
            self.skip_connection = conv_nd(dims, channels, self.out_channels, 1)

    def forward(self, x, emb, segmap):
        """
        Apply the SPADE ResBlock.
        
        Args:
            x: input feature map [N x C x H x W]
            emb: timestep embedding [N x emb_channels]
            segmap: segmentation map [N x label_nc x H' x W'] or None
                   (if None, SPADE degrades to normal GroupNorm)
        
        Returns:
            output feature map [N x out_channels x H x W]
        """
        if self.updown:
            # Apply SPADE normalization before upsampling/downsampling
            h = self.spade1(x, segmap)
            h = self.act1(h)
            h = self.h_upd(h)
            x_skip = self.x_upd(x)
            h = self.conv1(h)
        else:
            # Standard path
            h = self.spade1(x, segmap)
            h = self.act1(h)
            h = self.conv1(h)
            x_skip = x

        # Add timestep embedding
        emb_out = self.emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]
        h = h + emb_out
        
        # Second SPADE block
        h = self.spade2(h, segmap)
        h = self.act2(h)
        h = self.dropout_layer(h)
        h = self.conv2(h)

        return self.skip_connection(x_skip) + h


class TimestepSPADEBlock(nn.Module):
    """
    Any module where forward() takes timestep embeddings and segmentation map.
    """
    
    def forward(self, x, emb, segmap):
        """
        Apply the module to `x` given `emb` timestep embeddings and `segmap` segmentation.
        """
        raise NotImplementedError


class TimestepSPADESequential(nn.Sequential):
    """
    A sequential module that passes timestep embeddings and segmentation to children.
    This is similar to TimestepEmbedSequential but also passes segmentation maps.
    """

    def forward(self, x, emb, segmap):
        for layer in self:
            if isinstance(layer, SPADEResBlock):
                x = layer(x, emb, segmap)
            elif hasattr(layer, 'forward') and 'segmap' in layer.forward.__code__.co_varnames:
                x = layer(x, emb, segmap)
            else:
                # For layers that don't need segmap (like attention blocks)
                if hasattr(layer, 'forward') and 'emb' in layer.forward.__code__.co_varnames:
                    x = layer(x, emb)
                else:
                    x = layer(x)
        return x

