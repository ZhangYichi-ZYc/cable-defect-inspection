"""Geometric rule engine for OCR layout anomalies.

We don't trust OCR text alone for layout faults. Adjacent character bounding
boxes are tracked across recent samples; deviations beyond Z-score 3 in
spacing or vertical alignment trigger 'gap anomaly' / 'misaligned' alarms.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class LayoutVerdict:
    spacing_z: float
    align_z: float
    gap_anomaly: bool
    misaligned: bool


class LayoutRuleEngine:
    def __init__(self, window: int = 30, z_threshold: float = 3.0) -> None:
        self.window = window
        self.z_threshold = z_threshold
        self._spacings: deque[float] = deque(maxlen=window)
        self._mid_y: deque[float] = deque(maxlen=window)

    def evaluate(
        self, char_boxes: list[tuple[int, int, int, int]]
    ) -> Optional[LayoutVerdict]:
        if len(char_boxes) < 2:
            return None
        # Sort by x0 ascending
        boxes = sorted(char_boxes, key=lambda b: b[0])
        spacings: list[float] = []
        mid_ys: list[float] = []
        for a, b in zip(boxes[:-1], boxes[1:]):
            spacings.append(float(b[0] - a[2]))
            mid_ys.append((a[1] + a[3] + b[1] + b[3]) / 4.0)

        cur_spacing = float(np.mean(spacings))
        cur_mid_y = float(np.mean(mid_ys))

        z_s = self._z(cur_spacing, self._spacings)
        z_a = self._z(cur_mid_y, self._mid_y)

        self._spacings.append(cur_spacing)
        self._mid_y.append(cur_mid_y)

        gap_anomaly = z_s > self.z_threshold
        misaligned = z_a > self.z_threshold
        return LayoutVerdict(
            spacing_z=z_s,
            align_z=z_a,
            gap_anomaly=gap_anomaly,
            misaligned=misaligned,
        )

    @staticmethod
    def _z(value: float, hist: deque) -> float:
        if len(hist) < 8:
            return 0.0
        arr = np.asarray(hist, dtype=np.float64)
        mu = arr.mean()
        sd = arr.std() + 1e-6
        return abs(value - mu) / sd
