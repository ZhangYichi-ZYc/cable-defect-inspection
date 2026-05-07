"""Lightweight Ghost-bottleneck-style backbone shared by the multi-task network.

Cheap operations (depthwise conv + identity-mapping ghost feature) keep
FLOPs low for CPU inference while still producing useful multi-scale features.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class GhostModule(nn.Module):
    """Han et al., GhostNet 2020. Half output via cheap depthwise from primary."""

    def __init__(self, c_in: int, c_out: int, kernel: int = 3, stride: int = 1) -> None:
        super().__init__()
        c_primary = c_out // 2
        c_cheap = c_out - c_primary
        self.primary = nn.Sequential(
            nn.Conv2d(c_in, c_primary, 1, stride=stride, bias=False),
            nn.BatchNorm2d(c_primary),
            nn.ReLU(inplace=True),
        )
        self.cheap = nn.Sequential(
            nn.Conv2d(
                c_primary, c_cheap, kernel, padding=kernel // 2,
                groups=c_primary, bias=False,
            ),
            nn.BatchNorm2d(c_cheap),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.primary(x)
        c = self.cheap(p)
        return torch.cat([p, c], dim=1)


class GhostBottleneck(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1) -> None:
        super().__init__()
        c_mid = c_out
        self.conv = nn.Sequential(
            GhostModule(c_in, c_mid),
            (
                nn.Sequential(
                    nn.Conv2d(c_mid, c_mid, 3, stride=stride, padding=1,
                              groups=c_mid, bias=False),
                    nn.BatchNorm2d(c_mid),
                )
                if stride > 1
                else nn.Identity()
            ),
            GhostModule(c_mid, c_out),
        )
        if stride > 1 or c_in != c_out:
            self.shortcut = nn.Sequential(
                nn.Conv2d(c_in, c_in, 3, stride=stride, padding=1,
                          groups=c_in, bias=False),
                nn.BatchNorm2d(c_in),
                nn.Conv2d(c_in, c_out, 1, bias=False),
                nn.BatchNorm2d(c_out),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x) + self.shortcut(x)


class SharedBackbone(nn.Module):
    """4-stage backbone returning {C2, C3, C4, C5} feature maps."""

    def __init__(self, in_ch: int = 1, base: int = 16) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, base, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base),
            nn.ReLU(inplace=True),
        )
        self.stage2 = nn.Sequential(
            GhostBottleneck(base, base * 2, stride=2),
            GhostBottleneck(base * 2, base * 2),
        )
        self.stage3 = nn.Sequential(
            GhostBottleneck(base * 2, base * 4, stride=2),
            GhostBottleneck(base * 4, base * 4),
        )
        self.stage4 = nn.Sequential(
            GhostBottleneck(base * 4, base * 8, stride=2),
            GhostBottleneck(base * 8, base * 8),
        )
        self.stage5 = nn.Sequential(
            GhostBottleneck(base * 8, base * 16, stride=2),
        )
        self.out_channels = (base * 2, base * 4, base * 8, base * 16)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.stem(x)        # 1/2
        c2 = self.stage2(x)     # 1/4
        c3 = self.stage3(c2)    # 1/8
        c4 = self.stage4(c3)    # 1/16
        c5 = self.stage5(c4)    # 1/32
        return c2, c3, c4, c5
