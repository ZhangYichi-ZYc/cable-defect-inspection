"""FFT analyzer for periodic 'bamboo-like' diameter defects.

A rolling buffer of recent sub-pixel diameter readings is transformed
to the spatial frequency domain via numpy.fft. The bamboo defect
manifests as a narrowband peak in the low-frequency region; we flag
it when its SNR exceeds threshold.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from cable_system.config import CFG


@dataclass
class FFTReport:
    spectrum: np.ndarray              # magnitude spectrum
    freqs_per_m: np.ndarray           # spatial freq axis (1/m)
    peak_freq_per_m: float
    peak_period_m: float
    peak_amp_um: float
    snr_db: float
    bamboo_alarm: bool
    n_samples: int


class FFTAnalyzer:
    """Stream diameter samples and report frequency anomalies.

    Each sample is one frame's median diameter, taken at known meter spacing.
    """

    def __init__(
        self,
        window: int = 2048,
        step_meter: Optional[float] = None,
        snr_threshold_db: float = 12.0,
        min_period_m: float = 0.05,
        max_period_m: float = 2.0,
    ) -> None:
        self.window = window
        # spacing between samples in meters; default = rows_per_frame * 25um
        if step_meter is None:
            step_meter = (
                CFG.simulation.rows_per_frame * CFG.physical.pixel_pitch_um / 1_000_000.0
            )
        self.step_meter = step_meter
        self.fs = 1.0 / step_meter             # samples per meter
        self.snr_threshold_db = snr_threshold_db
        self.min_period_m = min_period_m
        self.max_period_m = max_period_m
        self._buf: deque[float] = deque(maxlen=window)

    def push(self, diameter_um: float) -> None:
        self._buf.append(float(diameter_um))

    def report(self) -> Optional[FFTReport]:
        n = len(self._buf)
        if n < 64:
            return None
        x = np.asarray(self._buf, dtype=np.float64)
        # de-trend: subtract running mean -- keeps narrowband peaks intact
        x = x - x.mean()
        # Hann window to reduce sidelobe leakage
        w = np.hanning(n)
        xw = x * w
        spec = np.abs(np.fft.rfft(xw)) * 2.0 / w.sum()  # amplitude
        freqs = np.fft.rfftfreq(n, d=self.step_meter)   # cycles per meter

        # Limit search to band corresponding to plausible bamboo periods.
        f_lo = 1.0 / self.max_period_m
        f_hi = 1.0 / self.min_period_m
        band = (freqs >= f_lo) & (freqs <= f_hi)
        if not band.any():
            return None

        spec_band = spec[band]
        freqs_band = freqs[band]
        peak_idx = int(np.argmax(spec_band))
        peak_amp = float(spec_band[peak_idx])
        peak_f = float(freqs_band[peak_idx])
        peak_T = 1.0 / peak_f if peak_f > 0 else float("inf")

        # SNR: peak vs median of remainder of full spectrum (excluding DC).
        rest = np.delete(spec, 0)  # drop DC
        # Exclude an exclusion zone of +/-3 bins around the peak in the full spectrum
        full_peak_idx = int(np.argmin(np.abs(freqs - peak_f)))
        lo = max(1, full_peak_idx - 3)
        hi = min(len(spec), full_peak_idx + 4)
        mask = np.ones_like(spec, dtype=bool)
        mask[lo:hi] = False
        mask[0] = False
        noise = spec[mask]
        noise_floor = float(np.median(noise))
        if noise_floor < 1e-9:
            # Pure DC / constant signal: no narrowband peak above noise.
            snr_db = 0.0
        else:
            snr_db = 20.0 * np.log10(max(peak_amp, 1e-9) / noise_floor)

        return FFTReport(
            spectrum=spec.astype(np.float32),
            freqs_per_m=freqs.astype(np.float32),
            peak_freq_per_m=peak_f,
            peak_period_m=peak_T,
            peak_amp_um=peak_amp,
            snr_db=snr_db,
            bamboo_alarm=bool(snr_db >= self.snr_threshold_db and peak_amp > 5.0),
            n_samples=n,
        )
