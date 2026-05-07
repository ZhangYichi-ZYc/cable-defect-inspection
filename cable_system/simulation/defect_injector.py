"""Inject surface defects onto generated cable frames.

Defect classes (per thesis): color shift, roughness, crack, bump.
Spatial scale ranges from 50 um (~2 px at 25 um/px) to several mm.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from cable_system.config import CFG


DEFECT_CLASSES = ("color", "rough", "crack", "bump")


@dataclass
class DefectAnnotation:
    cls: str
    bbox: tuple[int, int, int, int]   # x0, y0, x1, y1 (px)
    severity: float                   # in (0, 1]
    long_um: float                    # longest physical dimension in micrometers


class DefectInjector:
    def __init__(self, rng: Optional[np.random.Generator] = None) -> None:
        self.rng = rng or np.random.default_rng(123)
        self.cfg = CFG.simulation
        self.phys = CFG.physical

    def maybe_inject(
        self,
        frame_u8: np.ndarray,
        cable_center: float,
        cable_radius_px: float,
    ) -> tuple[np.ndarray, list[DefectAnnotation]]:
        """Possibly inject 0..k defects. Returns modified frame + annotations."""
        if self.rng.random() > self.cfg.defect_per_frame_prob:
            return frame_u8, []

        n_defects = int(self.rng.integers(1, 3))
        anns: list[DefectAnnotation] = []
        out = frame_u8.copy()
        H, W = out.shape
        for _ in range(n_defects):
            cls = DEFECT_CLASSES[int(self.rng.integers(0, len(DEFECT_CLASSES)))]
            ann, out = self._inject_one(out, cls, cable_center, cable_radius_px, H, W)
            if ann is not None:
                anns.append(ann)
        return out, anns

    def _inject_one(
        self,
        img: np.ndarray,
        cls: str,
        cx: float,
        radius_px: float,
        H: int,
        W: int,
    ) -> tuple[Optional[DefectAnnotation], np.ndarray]:
        # Pick a random position inside the cable surface band.
        # Place defect within radius * [-0.85, 0.85] from center (avoid edge AA).
        rel = self.rng.uniform(-0.85, 0.85)
        x = int(np.clip(cx + rel * radius_px, 1, W - 2))
        y = int(self.rng.integers(2, H - 2))

        # Defect size: 50 um (2 px) up to ~5 mm (200 px). Bias toward small.
        sz_px_long = int(np.clip(self.rng.lognormal(mean=1.5, sigma=0.9), 2, 80))
        sz_px_short = int(np.clip(self.rng.lognormal(mean=1.0, sigma=0.7), 2, 40))
        long_um = sz_px_long * self.phys.pixel_pitch_um

        x0 = max(0, x - sz_px_long // 2)
        x1 = min(W, x + sz_px_long // 2 + 1)
        y0 = max(0, y - sz_px_short // 2)
        y1 = min(H, y + sz_px_short // 2 + 1)

        roi = img[y0:y1, x0:x1].astype(np.float32)
        severity = float(self.rng.uniform(0.3, 0.95))

        if cls == "color":
            # uniform intensity offset (could be brighter or darker)
            offset = self.rng.choice([-1, 1]) * severity * 60.0
            roi = np.clip(roi + offset, 0, 255)
        elif cls == "rough":
            # high-frequency noise overlay
            noise = self.rng.normal(0, 25 * severity, roi.shape)
            roi = np.clip(roi + noise, 0, 255)
        elif cls == "crack":
            # narrow dark line, oriented near-vertical
            line = np.zeros_like(roi)
            cx_l = roi.shape[1] // 2
            for r in range(roi.shape[0]):
                col = int(cx_l + self.rng.integers(-1, 2))
                col = max(0, min(roi.shape[1] - 1, col))
                line[r, max(0, col - 1):min(roi.shape[1], col + 2)] = 1
            roi = np.clip(roi - line * 90 * severity, 0, 255)
        elif cls == "bump":
            # local bright peak with gaussian profile
            yy, xx = np.mgrid[0:roi.shape[0], 0:roi.shape[1]].astype(np.float32)
            cy_l, cx_l = roi.shape[0] / 2, roi.shape[1] / 2
            sigma = max(roi.shape[0], roi.shape[1]) / 3.0
            g = np.exp(-((xx - cx_l) ** 2 + (yy - cy_l) ** 2) / (2 * sigma ** 2))
            roi = np.clip(roi + g * 70 * severity, 0, 255)

        img[y0:y1, x0:x1] = roi.astype(np.uint8)
        ann = DefectAnnotation(
            cls=cls,
            bbox=(x0, y0, x1, y1),
            severity=severity,
            long_um=long_um,
        )
        return ann, img
