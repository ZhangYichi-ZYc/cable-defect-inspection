"""CRNN + CTC text recognizer.

CNN feature extractor -> column-wise feature vectors -> Bi-LSTM ->
softmax over the charset (plus blank). CTC loss handles the unknown
alignment between input columns and ground-truth chars.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from cable_system.config import CFG


def build_charmaps(charset: str) -> tuple[dict, dict]:
    # CTC blank reserved at index 0
    char_to_id = {c: i + 1 for i, c in enumerate(charset)}
    id_to_char = {v: k for k, v in char_to_id.items()}
    return char_to_id, id_to_char


class CRNN(nn.Module):
    def __init__(self, n_classes: int, hidden: int = 64) -> None:
        super().__init__()
        # input: [B, 1, 32, W]
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1), nn.BatchNorm2d(24), nn.ReLU(True),
            nn.MaxPool2d(2),  # 16
            nn.Conv2d(24, 48, 3, padding=1), nn.BatchNorm2d(48), nn.ReLU(True),
            nn.MaxPool2d(2),  # 8
            nn.Conv2d(48, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(True),
            nn.MaxPool2d((2, 1)),  # 4
            nn.Conv2d(96, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.MaxPool2d((2, 1)),  # 2
            nn.Conv2d(128, 192, (2, 3), padding=(0, 1)), nn.ReLU(True),  # 1
        )
        self.rnn = nn.LSTM(
            input_size=192,
            hidden_size=hidden,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden * 2, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.cnn(x)              # [B, 256, 1, W']
        feat = feat.squeeze(2).transpose(1, 2)  # [B, W', 256]
        seq, _ = self.rnn(feat)         # [B, W', 2H]
        return self.fc(seq).log_softmax(dim=-1)  # [B, T, C]

    @torch.inference_mode()
    def greedy_decode(self, log_probs: torch.Tensor, id_to_char: dict) -> list[str]:
        ids = log_probs.argmax(dim=-1).cpu().numpy()
        out: list[str] = []
        for row in ids:
            prev = -1
            chars = []
            for v in row:
                if v != prev and v != 0:
                    chars.append(id_to_char.get(int(v), ""))
                prev = int(v)
            out.append("".join(chars))
        return out


def build_default_crnn() -> tuple[CRNN, dict, dict]:
    charset = CFG.model.ocr_charset
    c2i, i2c = build_charmaps(charset)
    n_classes = len(charset) + 1   # +1 for blank
    return CRNN(n_classes=n_classes), c2i, i2c
