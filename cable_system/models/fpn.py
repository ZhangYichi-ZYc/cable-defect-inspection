"""Top-down feature pyramid for multi-scale defect detection."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FPN(nn.Module):
    def __init__(self, in_channels: tuple[int, ...], out_channels: int = 64) -> None:
        super().__init__()
        self.lateral = nn.ModuleList(
            [nn.Conv2d(c, out_channels, 1, bias=False) for c in in_channels]
        )
        self.smooth = nn.ModuleList(
            [nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
             for _ in in_channels]
        )
        self.out_channels = out_channels

    def forward(self, feats: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        # feats are ordered low-res first? we expect low-stride -> high-stride: c2,c3,c4,c5
        last = self.lateral[-1](feats[-1])
        outs = [self.smooth[-1](last)]
        for i in range(len(feats) - 2, -1, -1):
            lat = self.lateral[i](feats[i])
            up = F.interpolate(last, size=lat.shape[-2:], mode="nearest")
            last = lat + up
            outs.insert(0, self.smooth[i](last))
        return tuple(outs)
