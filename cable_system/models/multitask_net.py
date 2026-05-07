"""Multi-task network for surface defects: classification + segmentation.

Shared backbone -> FPN -> spatial attention -> two heads:
- Classification: GAP + FC over fused multi-scale features.
- Segmentation: U-Net-style decoder upsampling to input resolution.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from cable_system.config import CFG
from cable_system.models.attention import SpatialAttention
from cable_system.models.backbone import SharedBackbone
from cable_system.models.fpn import FPN


class _ConvBNAct(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int = 3) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c_in, c_out, k, padding=k // 2, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class MultiTaskNet(nn.Module):
    def __init__(
        self,
        n_classes: int = 5,
        backbone_base: int = 12,
        fpn_ch: int = 32,
    ) -> None:
        super().__init__()
        self.backbone = SharedBackbone(in_ch=1, base=backbone_base)
        self.fpn = FPN(self.backbone.out_channels, out_channels=fpn_ch)
        self.attn = nn.ModuleList([SpatialAttention() for _ in range(4)])

        self.cls_head = nn.Sequential(
            _ConvBNAct(fpn_ch * 4, fpn_ch * 2, k=1),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(fpn_ch * 2, n_classes),
        )

        # Segmentation decoder: upsample P2 (1/4) twice -> input res, with
        # injected lateral features from earlier stages.
        self.seg_dec = nn.Sequential(
            _ConvBNAct(fpn_ch, fpn_ch),
            _ConvBNAct(fpn_ch, fpn_ch),
        )
        self.seg_head = nn.Conv2d(fpn_ch, 1, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        H, W = x.shape[-2:]
        feats = self.backbone(x)                       # c2..c5
        ps = self.fpn(feats)                           # p2..p5
        ps = tuple(self.attn[i](p) for i, p in enumerate(ps))

        # Classification: concat globally-pooled features at multiple scales
        gap = [F.adaptive_avg_pool2d(p, 1) for p in ps]
        gap = torch.cat(gap, dim=1)                    # [B, 4*fpn_ch, 1, 1]
        # Also broadcast back to a small spatial size for the head
        gap = gap.expand(-1, -1, 4, 4)
        cls_logits = self.cls_head(gap)

        # Segmentation: take P2, upsample twice, refine, project to mask
        m = self.seg_dec(ps[0])
        m = F.interpolate(m, size=(H, W), mode="bilinear", align_corners=False)
        seg_logits = self.seg_head(m)                  # [B, 1, H, W]
        return cls_logits, seg_logits


def build_default_multitask() -> MultiTaskNet:
    n = len(CFG.model.multitask_classes)
    return MultiTaskNet(n_classes=n)
