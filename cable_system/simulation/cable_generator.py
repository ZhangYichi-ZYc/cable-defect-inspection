"""Synthesize line-scan style cable images.

Models a side-lit cylindrical cable scanned by a high-line-rate camera.
For each scan line we produce a 1D intensity profile across the FOV;
stacking N lines yields a frame.

Intensity along the diameter axis follows Lambert-style cosine falloff
clipped to the cable cross-section, which gives a strong dark-to-light
edge transition usable for sub-pixel diameter regression.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from cable_system.config import CFG


@dataclass
class CableScanGT:
    """Ground truth attached to one frame."""
    diameter_um: float          # outer diameter in micrometers, before defect-injector
    center_px: float            # cable center column (sub-pixel)
    bamboo_active: bool         # whether the bamboo modulation is currently in effect
    abs_meter: float            # absolute meter mark of this frame's leading edge


class CableGenerator:
    """Stateful generator: walks along the cable producing successive frames."""

    def __init__(
        self,
        rng: Optional[np.random.Generator] = None,
        nominal_diameter_mm: Optional[float] = None,
    ) -> None:
        self.rng = rng or np.random.default_rng(42)
        self.cfg_phys = CFG.physical
        self.cfg_sim = CFG.simulation
        self.nominal_d_mm = nominal_diameter_mm or self.cfg_sim.nominal_diameter_mm
        self._abs_meter = 0.0
        self._bamboo_phase = 0.0

    @property
    def abs_meter(self) -> float:
        return self._abs_meter

    def _radius_at(self, abs_m: float) -> tuple[float, bool]:
        """Return radius (px) at a given absolute meter location."""
        # Base radius converted to pixels.
        d_um = self.nominal_d_mm * 1000.0
        # Slow-drift gaussian noise (process variation)
        d_um += self.rng.normal(0.0, self.cfg_sim.diameter_jitter_um * 0.3)
        # Bamboo: occasionally enter a bamboo-defect region for ~2 m
        bamboo = self._is_bamboo(abs_m)
        if bamboo:
            omega = 2 * np.pi / self.cfg_sim.bamboo_period_m
            d_um += self.cfg_sim.bamboo_amp_um * np.sin(omega * abs_m + self._bamboo_phase)
        # Per-line micro jitter
        d_um += self.rng.normal(0.0, self.cfg_sim.diameter_jitter_um)
        radius_px = (d_um / 2.0) / self.cfg_phys.pixel_pitch_um
        return radius_px, bamboo

    def _is_bamboo(self, abs_m: float) -> bool:
        # 2 m bamboo region every ~12 m, deterministic based on integer band
        band = int(abs_m // 2.0)
        return band % 6 == 1  # 2-meter on, 10-meter off cycle

    def next_frame(self) -> tuple[np.ndarray, CableScanGT]:
        """Produce one frame: shape (rows_per_frame, image_width_px) uint8."""
        rows = self.cfg_sim.rows_per_frame
        W = self.cfg_phys.image_width_px
        center = W / 2.0 + self.rng.normal(0.0, 0.5)  # tiny lateral wobble
        x = np.arange(W, dtype=np.float32)

        frame = np.empty((rows, W), dtype=np.float32)
        radii = np.empty(rows, dtype=np.float32)
        bamboo_flags = np.empty(rows, dtype=bool)

        # advance one frame in physical space
        m_per_row = self.cfg_phys.pixel_pitch_um / 1000.0 / 1000.0  # 25 um -> meters
        start_m = self._abs_meter
        for r in range(rows):
            abs_m = start_m + r * m_per_row
            radius_px, bamboo = self._radius_at(abs_m)
            radii[r] = radius_px
            bamboo_flags[r] = bamboo
            row = self._render_row(x, center, radius_px)
            frame[r] = row
        self._abs_meter += rows * m_per_row

        # per-frame additive sensor noise + low-freq illumination shading
        shading = 0.05 * np.sin(2 * np.pi * x / W)
        frame += shading[None, :]
        frame += self.rng.normal(0.0, 0.015, size=frame.shape).astype(np.float32)
        frame = np.clip(frame, 0.0, 1.0)
        img_u8 = (frame * 255.0).astype(np.uint8)

        # GT uses median radius across the frame (pre-defect-injector)
        d_um_med = float(np.median(radii) * 2.0 * self.cfg_phys.pixel_pitch_um)
        gt = CableScanGT(
            diameter_um=d_um_med,
            center_px=center,
            bamboo_active=bool(bamboo_flags.mean() > 0.5),
            abs_meter=start_m,
        )
        return img_u8, gt

    @staticmethod
    def _render_row(x: np.ndarray, center: float, radius_px: float) -> np.ndarray:
        """Render one scan-line. Cable = bright cylinder on dark background."""
        # signed distance from center axis, normalized to radius
        dx = (x - center) / max(radius_px, 1.0)
        inside = np.abs(dx) <= 1.0
        # Lambertian intensity: I = I0 * sqrt(1 - dx^2) inside the cable
        I = np.zeros_like(x)
        I[inside] = 0.85 * np.sqrt(np.clip(1.0 - dx[inside] ** 2, 0.0, 1.0)) + 0.10
        I[~inside] = 0.05  # dark background
        # soft anti-alias near both edges over ~1 px to mimic optical PSF
        edge_aa = np.exp(-((np.abs(dx) - 1.0) * radius_px) ** 2 / 0.5)
        outside_band = (~inside) & (np.abs(dx) < 1.0 + 1.5 / max(radius_px, 1.0))
        I[outside_band] = np.maximum(I[outside_band], 0.10 * edge_aa[outside_band])
        return I.astype(np.float32)
