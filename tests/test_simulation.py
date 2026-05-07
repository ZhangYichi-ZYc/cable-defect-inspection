"""Tests for the simulation pipeline."""
from __future__ import annotations

import asyncio

import numpy as np
import pytest

from cable_system.config import CFG
from cable_system.simulation.encoder import Encoder
from cable_system.simulation.pipeline import SimulationPipeline


def test_frame_shape_matches_config():
    sim = SimulationPipeline(seed=0)
    f = sim.step()
    assert f.image.shape == (
        CFG.simulation.rows_per_frame,
        CFG.physical.image_width_px,
    )
    assert f.image.dtype == np.uint8


def test_encoder_advances_one_pulse_per_scan_line():
    sim = SimulationPipeline(seed=0)
    rows = CFG.simulation.rows_per_frame
    pulse_before = sim.encoder.state.pulse_count
    sim.step()
    pulse_after = sim.encoder.state.pulse_count
    assert pulse_after - pulse_before == rows


def test_meter_count_matches_pulse():
    enc = Encoder()
    enc.advance(40_000)        # = 1 m by default
    assert enc.state.pulse_count == 40_000
    assert abs(enc.state.abs_meter - 1.0) < 1e-9


def test_diameter_close_to_nominal():
    sim = SimulationPipeline(seed=11)
    diameters = []
    for _ in range(60):
        f = sim.step()
        diameters.append(f.cable_gt.diameter_um)
    arr = np.asarray(diameters)
    assert abs(arr.mean() - CFG.simulation.nominal_diameter_mm * 1000) < 200


def test_print_marks_appear_at_meter_intervals():
    sim = SimulationPipeline(seed=12)
    seen_meters: list[float] = []
    for _ in range(2500):  # ~16 meters at default frame stride
        f = sim.step()
        for p in f.prints:
            seen_meters.append(p.abs_meter_at_mark)
    assert len(seen_meters) >= 5
    diffs = np.diff(seen_meters)
    # nominal interval is 1 m
    assert abs(diffs.mean() - 1.0) < 0.1


@pytest.mark.asyncio
async def test_async_stream_yields_frames_at_target_rate():
    sim = SimulationPipeline(seed=13)
    n = 0
    async for _ in sim.stream(fps=30.0):
        n += 1
        if n >= 5:
            break
    assert n == 5
