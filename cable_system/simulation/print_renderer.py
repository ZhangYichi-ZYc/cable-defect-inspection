"""Render print marks (meter labels, model & batch IDs) onto cable frames.

Marks like '1500m TYPE-A B231012' are stamped onto the cable surface
at fixed meter intervals. We optionally corrupt them to simulate
real-world ink-jet failures: blur, missing chars, misalignment, gap drift.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

from cable_system.config import CFG


@dataclass
class PrintAnnotation:
    text: str                     # ground truth text rendered (post-corruption)
    bbox: tuple[int, int, int, int]
    abs_meter_at_mark: float
    corruption: str               # 'none' | 'blur' | 'missing' | 'misaligned' | 'gap'


class PrintRenderer:
    def __init__(self, rng: Optional[np.random.Generator] = None) -> None:
        self.rng = rng or np.random.default_rng(7)
        self.cfg = CFG.simulation
        self.phys = CFG.physical
        self._font = self._load_font()
        self._next_mark_meter = 0.0
        self._serial = 231_012

    def _load_font(self) -> ImageFont.FreeTypeFont:
        # PIL ships a default bitmap font; for the simulation that's enough.
        for path in (
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
        ):
            try:
                return ImageFont.truetype(path, 22)
            except OSError:
                continue
        return ImageFont.load_default()

    def maybe_render(
        self,
        frame_u8: np.ndarray,
        abs_meter_start: float,
        m_per_row: float,
    ) -> tuple[np.ndarray, list[PrintAnnotation]]:
        H, W = frame_u8.shape
        m_per_frame = H * m_per_row
        # Decide if a mark falls within this frame.
        if abs_meter_start + m_per_frame < self._next_mark_meter:
            return frame_u8, []
        # Place mark at the row that corresponds to the meter trigger
        target_m = max(self._next_mark_meter, abs_meter_start)
        row = int((target_m - abs_meter_start) / m_per_row)
        row = max(8, min(H - 32, row))
        self._next_mark_meter = target_m + self.cfg.print_period_m

        meter_int = int(round(target_m))
        text_clean = f"{meter_int}M TYPE-A B{self._serial}"
        text, corruption = self._maybe_corrupt(text_clean)

        # Render text to a small RGB image, then composite as dark text on cable.
        img = Image.fromarray(frame_u8, mode="L").convert("RGB")
        draw = ImageDraw.Draw(img)
        try:
            tw, th = draw.textbbox((0, 0), text, font=self._font)[2:]
        except AttributeError:
            tw, th = draw.textsize(text, font=self._font)

        x0 = max(8, W // 2 - tw // 2)
        y0 = row
        if corruption == "misaligned":
            y0 += int(self.rng.integers(-6, 7))
            x0 += int(self.rng.integers(-15, 16))

        # Dark print on bright cable -- legibility comes from contrast
        draw.text((x0, y0), text, fill=(35, 35, 35), font=self._font)

        if corruption == "blur":
            img = img.filter(ImageFilter.GaussianBlur(radius=1.4))
        out = np.array(img.convert("L"), dtype=np.uint8)

        bbox = (x0, y0, min(W, x0 + tw), min(H, y0 + th))
        ann = PrintAnnotation(
            text=text,
            bbox=bbox,
            abs_meter_at_mark=target_m,
            corruption=corruption,
        )
        return out, [ann]

    def _maybe_corrupt(self, text: str) -> tuple[str, str]:
        if self.rng.random() > self.cfg.print_corruption_prob:
            return text, "none"
        kind = self.rng.choice(["blur", "missing", "misaligned", "gap"])
        if kind == "missing":
            # drop one random char (not space)
            idxs = [i for i, c in enumerate(text) if c != " "]
            if idxs:
                drop = int(self.rng.choice(idxs))
                text = text[:drop] + text[drop + 1:]
        elif kind == "gap":
            # insert wide whitespace at random position
            pos = int(self.rng.integers(2, max(3, len(text) - 2)))
            text = text[:pos] + "   " + text[pos:]
        return text, str(kind)
