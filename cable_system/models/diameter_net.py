"""DiameterNet: 1D-CNN + Bi-LSTM + DSNT for sub-pixel edge regression.

Operates on a single radial intensity profile (one row of the line-scan
image, or the median of a window of rows). Outputs the sub-pixel
positions of the left and right edges; diameter = right - left.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from cable_system.models.dsnt import soft_argmax_1d


class DiameterNet(nn.Module):
    def __init__(self, hidden: int = 64) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(1, 16, 7, padding=3),
            nn.ReLU(inplace=True),
            nn.Conv1d(16, 32, 5, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 32, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.lstm = nn.LSTM(
            input_size=32,
            hidden_size=hidden,
            num_layers=1,
            bidirectional=True,
            batch_first=True,
        )
        # 2 channels: heatmap for left edge, heatmap for right edge
        self.head = nn.Conv1d(hidden * 2, 2, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [B, 1, W] intensity profile in [0, 1].
        Returns:
            left_coord: [B] sub-pixel left edge x
            right_coord: [B] sub-pixel right edge x
            heatmaps: [B, 2, W] raw logits for visualization / regularization.
        """
        feat = self.cnn(x)                        # [B, 32, W]
        seq = feat.transpose(1, 2)                # [B, W, 32]
        seq, _ = self.lstm(seq)                   # [B, W, 2H]
        seq = seq.transpose(1, 2)                 # [B, 2H, W]
        h = self.head(seq)                        # [B, 2, W]
        left = soft_argmax_1d(h[:, 0])
        right = soft_argmax_1d(h[:, 1])
        return left, right, h

    @torch.inference_mode()
    def predict_diameter_um(
        self, profile: torch.Tensor, pixel_pitch_um: float
    ) -> tuple[float, float, float]:
        """Convenience: profile [W] or [1, W] -> (diameter_um, left_px, right_px)."""
        if profile.dim() == 1:
            profile = profile.unsqueeze(0).unsqueeze(0)
        elif profile.dim() == 2:
            profile = profile.unsqueeze(1)
        left, right, _ = self.forward(profile)
        d_px = (right - left).item()
        return d_px * pixel_pitch_um, left.item(), right.item()
