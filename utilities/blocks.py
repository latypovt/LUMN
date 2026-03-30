import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

class ResBlock3d(nn.Module):
    def __init__(self, in_c, out_c, use_checkpoint=False):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.conv = nn.Sequential(
            nn.GroupNorm(8, in_c),
            nn.SiLU(),
            nn.Conv3d(in_c, out_c, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_c),
            nn.SiLU(),
            nn.Conv3d(out_c, out_c, kernel_size=3, padding=1)
        )
        self.shortcut = nn.Conv3d(in_c, out_c, 1) if in_c != out_c else nn.Identity()

    def forward(self, x):
        def _forward(x):
            return self.conv(x) + self.shortcut(x)
        if self.use_checkpoint and x.requires_grad:
            return checkpoint(_forward, x, use_reentrant=False)
        return _forward(x)

class DownsampleBlock3d(nn.Module):
    def __init__(self, in_c, out_c, use_checkpoint=False):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.conv = nn.Conv3d(in_c, out_c, kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        if self.use_checkpoint and x.requires_grad:
            return checkpoint(self.conv, x, use_reentrant=False)
        return self.conv(x)

class UpsampleBlock3d(nn.Module):
    def __init__(self, in_c, out_c, use_checkpoint=False):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.conv = nn.ConvTranspose3d(in_c, out_c, kernel_size=2, stride=2)

    def forward(self, x):
        if self.use_checkpoint and x.requires_grad:
            return checkpoint(self.conv, x, use_reentrant=False)
        return self.conv(x)