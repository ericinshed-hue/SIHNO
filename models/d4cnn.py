"""
Manual D4 group equivariant CNN layers.

The dihedral group D4 has 8 elements: 4 rotations (0/90/180/270 deg)
times 2 reflections (identity / horizontal flip).  A D4-equivariant
convolution shares weights across all 8 transforms of each base kernel,
giving built-in rotational+reflective symmetry.

This module replaces `escnn` for the limited D4-equivariant operations
used in this project (trivial-input -> regular-output convolution,
batch normalisation, and pointwise ReLU).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _d4_transform_kernel(kernel):
    """
    Generate all 8 D4-transformed copies of *kernel*.

    Args:
        kernel: tensor of shape (..., kH, kW)

    Returns:
        list of 8 tensors with the same shape, ordered as
        [e, r, r^2, r^3, s, sr, sr^2, sr^3]
        where r = 90-deg CCW rotation, s = horizontal flip.
    """
    transformed = []
    for k in range(4):
        transformed.append(torch.rot90(kernel, k, dims=[-2, -1]))
    flipped = torch.flip(kernel, dims=[-1])
    for k in range(4):
        transformed.append(torch.rot90(flipped, k, dims=[-2, -1]))
    return transformed


class D4Conv2d(nn.Module):
    """
    D4-equivariant 2-D convolution: trivial input -> regular output.

    Learns ``n_fields`` base kernels of shape (C_in, kH, kW).  Each base
    kernel is expanded into 8 output channels (one per D4 element) via
    ``_d4_transform_kernel``, yielding ``n_fields * 8`` output channels
    in total, with exact D4 weight sharing.
    """

    def __init__(self, in_channels, n_fields, kernel_size=3, padding=1, bias=True):
        super().__init__()
        self.in_channels = in_channels
        self.n_fields = n_fields
        self.out_channels = n_fields * 8
        self.padding = padding

        self.base_weight = nn.Parameter(
            torch.randn(n_fields, in_channels, kernel_size, kernel_size) * 0.02
        )
        if bias:
            self.bias = nn.Parameter(torch.zeros(self.out_channels))
        else:
            self.bias = None

    def forward(self, x):
        kernels = []
        for f in range(self.n_fields):
            kernels.extend(_d4_transform_kernel(self.base_weight[f]))
        weight = torch.stack(kernels, dim=0)  # (n_fields*8, C_in, kH, kW)
        return F.conv2d(x, weight, self.bias, padding=self.padding)


class D4BatchNorm(nn.Module):
    """
    Batch normalisation for D4 regular-representation features.

    Each regular field consists of 8 channels that are permuted by group
    actions.  We normalise the per-field norm (L2 across the 8 channels)
    so that the operation commutes with D4 permutations.
    """

    def __init__(self, n_fields, eps=1e-5, momentum=0.1):
        super().__init__()
        self.n_fields = n_fields
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(1, n_fields, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, n_fields, 1, 1))
        self.register_buffer('running_mean', torch.zeros(1, n_fields, 1, 1))
        self.register_buffer('running_var', torch.ones(1, n_fields, 1, 1))
        self.momentum = momentum

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.reshape(B, self.n_fields, 8, H, W)
        # Per-field squared norm, averaged over the 8 repr channels
        field_var = x.pow(2).mean(dim=2)  # (B, n_fields, H, W)

        if self.training:
            mean = field_var.mean(dim=(0, 2, 3), keepdim=True)  # (1, n_fields, 1, 1)
            var = field_var.var(dim=(0, 2, 3), keepdim=True)
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mean
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * var
        else:
            mean = self.running_mean
            var = self.running_var

        field_std = (field_var / (var + self.eps).sqrt()).unsqueeze(2)  # broadcast over 8
        x = x / (field_std + self.eps) * self.gamma.unsqueeze(2) + self.beta.unsqueeze(2)
        return x.reshape(B, C, H, W)


class D4InputProjection(nn.Module):
    """
    Drop-in replacement for the escnn-based input projection::

        gnn.SequentialModule(
            gnn.R2Conv(trivial, regular, 3, padding=1),
            gnn.InnerBatchNorm(regular),
            gnn.ReLU(regular, inplace=True),
        )

    Usage::

        proj = D4InputProjection(in_channels=1, n_hidden=256)
        out = proj(x)          # x: (B, 1, H, W) -> out: (B, 256, H, W)
    """

    def __init__(self, in_channels, n_hidden, kernel_size=3, padding=1):
        super().__init__()
        assert n_hidden % 8 == 0, (
            f"n_hidden ({n_hidden}) must be divisible by 8 for D4 equivariant conv"
        )
        self.n_fields = n_hidden // 8
        self.conv = D4Conv2d(in_channels, self.n_fields, kernel_size, padding)
        self.bn = D4BatchNorm(self.n_fields)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        """
        Args:
            x: (B, C_in, H, W)  plain tensor (no GeometricTensor wrapper needed)
        Returns:
            (B, n_hidden, H, W)
        """
        return self.relu(self.bn(self.conv(x)))
