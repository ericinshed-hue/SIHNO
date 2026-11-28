"""
Interleaved Convolution-Attention block for 2D feature maps.

Each block fuses local (Conv3x3) and global (Eidetic Attention) processing
in a single layer, operating entirely in 2D without flattening the full
spatial resolution.  The attention path works on a compact pooled
representation (attn_size x attn_size) and is upsampled back, so it never
sees O(H*W) tokens.

Usage::

    blk = ConvAttentionBlock(dim=128, n_head=4, attn_size=8)
    out = blk(x)  # x: (B, 128, H, W) -> out: (B, 128, H, W)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.Transolver_plus import Physics_Attention_1D_Eidetic


class ConvAttentionBlock(nn.Module):
    """Interleaved Conv (local) + Eidetic Attention (global) on 2D maps.

    Forward:  out = GELU(x + conv_path(x) + attn_path(x))

    - conv_path: Conv3x3 -> BN -> GELU -> Conv3x3 -> BN   (spatial locality)
    - attn_path: pool(s,s) -> Eidetic Attention -> upsample (global context)
    """

    def __init__(self, dim, n_head=4, attn_size=8, slice_num=16, dropout=0.3):
        super().__init__()
        self.attn_size = attn_size

        self.conv_path = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1),
            nn.BatchNorm2d(dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, 1, 1),
            nn.BatchNorm2d(dim),
        )

        self.attn_norm = nn.LayerNorm(dim)
        self.attn = Physics_Attention_1D_Eidetic(
            dim,
            heads=n_head,
            dim_head=dim // n_head,
            dropout=dropout,
            slice_num=slice_num,
        )

        self.act = nn.GELU()

    def forward(self, x):
        B, C, H, W = x.shape

        local_feat = self.conv_path(x)

        x_small = F.adaptive_avg_pool2d(x, (self.attn_size, self.attn_size))
        x_seq = x_small.permute(0, 2, 3, 1).reshape(B, self.attn_size ** 2, C)
        g_seq = self.attn(self.attn_norm(x_seq))
        g_2d = g_seq.reshape(B, self.attn_size, self.attn_size, C).permute(0, 3, 1, 2)
        global_feat = F.interpolate(g_2d, size=(H, W), mode='bilinear',
                                    align_corners=False)

        return self.act(x + local_feat + global_feat)
