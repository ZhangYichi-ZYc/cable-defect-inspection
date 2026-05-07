"""Tests for the FFT bamboo-defect analyzer."""
from __future__ import annotations

import numpy as np
import pytest

from cable_system.analysis.fft_analyzer import FFTAnalyzer


def _feed_signal(analyzer: FFTAnalyzer, signal: np.ndarray) -> None:
    for v in signal:
        analyzer.push(float(v))


def test_returns_none_with_too_few_samples():
    a = FFTAnalyzer(window=2048)
    assert a.report() is None
    a.push(25_000.0)
    a.push(25_000.0)
    assert a.report() is None  # still <64 samples


def test_pure_periodic_signal_detected_at_correct_frequency():
    """Inject a sinusoid at a known spatial frequency and ensure the
    analyzer locks onto it. Bamboo amp 30 um at period 0.3 m.
    """
    rng = np.random.default_rng(0)
    period_m = 0.3
    amp_um = 30.0
    base = 25_000.0

    a = FFTAnalyzer(window=1024, step_meter=0.0064)  # ~256 lines * 25um
    n = 1024
    t = np.arange(n) * a.step_meter
    sig = base + amp_um * np.sin(2 * np.pi * t / period_m)
    sig += rng.normal(0, 1.5, n)  # mild noise
    _feed_signal(a, sig)

    rep = a.report()
    assert rep is not None
    # within one bin of the truth
    bin_res = 1.0 / (n * a.step_meter)
    assert abs(rep.peak_freq_per_m - 1.0 / period_m) < 1.5 * bin_res
    assert rep.bamboo_alarm is True
    # amplitude estimate within 25% (windowing reduces amplitude slightly)
    assert 0.7 * amp_um < rep.peak_amp_um < 1.3 * amp_um


def test_pure_white_noise_does_not_alarm():
    rng = np.random.default_rng(1)
    a = FFTAnalyzer(window=2048, snr_threshold_db=12.0)
    sig = 25_000.0 + rng.normal(0, 5.0, 2048)
    _feed_signal(a, sig)
    rep = a.report()
    assert rep is not None
    assert rep.bamboo_alarm is False, f"false alarm at SNR={rep.snr_db:.1f}dB"


def test_dc_component_excluded():
    """A constant signal must not produce a bamboo alarm even with high amplitude."""
    a = FFTAnalyzer(window=512)
    _feed_signal(a, np.full(512, 25_000.0))
    rep = a.report()
    assert rep is not None
    assert rep.bamboo_alarm is False


def test_recovers_after_bamboo_region_passes():
    """If bamboo passes and the buffer fills with clean readings, alarm should clear."""
    rng = np.random.default_rng(2)
    a = FFTAnalyzer(window=512, snr_threshold_db=12.0)
    # Phase 1: clean
    _feed_signal(a, 25_000.0 + rng.normal(0, 2.0, 600))
    rep1 = a.report()
    assert rep1 is not None and not rep1.bamboo_alarm
    # Phase 2: bamboo
    period_m = 0.25
    t = np.arange(512) * a.step_meter
    bamboo_sig = 25_000.0 + 80 * np.sin(2 * np.pi * t / period_m)
    _feed_signal(a, bamboo_sig)
    rep2 = a.report()
    assert rep2 is not None and rep2.bamboo_alarm
    # Phase 3: clean again, fully flushes the buffer
    _feed_signal(a, 25_000.0 + rng.normal(0, 2.0, 800))
    rep3 = a.report()
    assert rep3 is not None and not rep3.bamboo_alarm
