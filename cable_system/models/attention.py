"""Spatial attention block (CBAM-style).

Pools across channels (avg + max), concatenates, and projects through a
7x7 conv to produce a [B, 1, H, W] spatial gate. Used to suppress
illumination glares and focus computation on high-frequency defect regions.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class SpatialAttention(nn.Module):
    def __init__(self, kernel: int = 7) -> None:
        super().__init__()
        assert kernel % 2 == 1
        self.conv = nn.Conv2d(2, 1, kernel, padding=kernel // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(dim=1, keepdim=True)
        mx = x.amax(dim=1, keepdim=True)
        y = torch.cat([avg, mx], dim=1)
        gate = self.sigmoid(self.conv(y))
        return x * gate
