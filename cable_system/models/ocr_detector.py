"""CRAFT-lite text region detector for cable print marks.

Outputs two heatmaps:
- region_score: per-character likelihood
- affinity_score: between adjacent character likelihood

The downstream grouping algorithm (in cable_system.analysis.geometry) uses
both maps to assemble word boxes that are robust to inter-character spacing
drift -- the very failure mode the thesis cites for high-speed inkjet.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _DownBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class CRAFTLite(nn.Module):
    def __init__(self, base: int = 16) -> None:
        super().__init__()
        self.in_conv = nn.Conv2d(1, base, 3, padding=1)
        self.d1 = _DownBlock(base, base * 2)
        self.d2 = _DownBlock(base * 2, base * 4)
        self.d3 = _DownBlock(base * 4, base * 8)
        self.bot = _DownBlock(base * 8, base * 8)
        self.u1 = _DownBlock(base * 8 + base * 4, base * 4)
        self.u2 = _DownBlock(base * 4 + base * 2, base * 2)
        self.u3 = _DownBlock(base * 2 + base, base)
        self.head = nn.Conv2d(base, 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = self.in_conv(x)
        d1 = self.d1(F.avg_pool2d(x0, 2))
        d2 = self.d2(F.avg_pool2d(d1, 2))
        d3 = self.d3(F.avg_pool2d(d2, 2))
        b = self.bot(d3)
        u1 = self.u1(torch.cat([F.interpolate(b, scale_factor=2), d2], dim=1))
        u2 = self.u2(torch.cat([F.interpolate(u1, scale_factor=2), d1], dim=1))
        u3 = self.u3(torch.cat([F.interpolate(u2, scale_factor=2), x0], dim=1))
        return torch.sigmoid(self.head(u3))  # [B, 2, H, W]
