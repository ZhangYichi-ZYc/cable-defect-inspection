"""Tests for traceability DB and meter-window queries."""
from __future__ import annotations

from cable_system.config import CFG
from cable_system.traceability.db import TraceDB
from cable_system.traceability.pulse_mapper import meter_to_pulse, pulse_to_meter
from cable_system.traceability.trace_engine import FrameRecordIn, TraceEngine


def _fresh_engine(tmp_path) -> TraceEngine:
    db = TraceDB(url=f"sqlite:///{tmp_path}/test.db")
    return TraceEngine(db=db)


def test_pulse_meter_roundtrip():
    p = meter_to_pulse(2.5)
    assert pulse_to_meter(p) == 2.5
    assert p == int(2.5 * CFG.trace.pulses_per_meter)


def test_write_and_query_window(tmp_path):
    eng = _fresh_engine(tmp_path)
    for i in range(20):
        eng.write(FrameRecordIn(
            pulse=i * 256,
            abs_meter=i * 256 / CFG.trace.pulses_per_meter,
            diameter_um=25_000 + (i - 10),
            fft_snr_db=0.0,
            bamboo_alarm=(i % 5 == 0),
            defects=[{
                "cls": "rough",
                "x0": 10, "y0": 10, "x1": 20, "y1": 20,
                "severity": 0.5, "long_um": 60.0, "conf": 0.9,
            }] if i % 3 == 0 else [],
            print_text=f"{i:04d}M TYPE-A" if i % 4 == 0 else None,
        ))

    res = eng.get_meter_window(0.0, 0.05)
    assert res["n"] >= 5
    # Frames are sorted by abs_meter
    meters = [f["abs_meter"] for f in res["frames"]]
    assert meters == sorted(meters)


def test_stats_aggregates_correctly(tmp_path):
    eng = _fresh_engine(tmp_path)
    eng.write(FrameRecordIn(
        pulse=0,
        abs_meter=0.0,
        diameter_um=25_000,
        bamboo_alarm=True,
        defects=[{"cls": "color", "x0": 0, "y0": 0, "x1": 1, "y1": 1, "long_um": 70}],
        print_text="0M TYPE-A",
        print_layout_anomaly=True,
    ))
    s = eng.stats()
    assert s["frames"] == 1
    assert s["defects"] == 1
    assert s["bamboo_alarms"] == 1
    assert s["prints"] == 1
    assert s["layout_anomalies"] == 1


def test_window_excludes_out_of_range_meters(tmp_path):
    eng = _fresh_engine(tmp_path)
    for i, m in enumerate([0.1, 0.5, 1.0, 1.5, 2.0]):
        eng.write(FrameRecordIn(
            pulse=int(m * CFG.trace.pulses_per_meter),
            abs_meter=m,
            diameter_um=25_000.0,
        ))
    res = eng.get_meter_window(0.4, 1.6)
    assert res["n"] == 3
    meters = [f["abs_meter"] for f in res["frames"]]
    assert all(0.4 <= m <= 1.6 for m in meters)
