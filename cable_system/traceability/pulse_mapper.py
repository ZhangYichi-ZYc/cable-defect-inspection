"""Convert encoder pulse count <-> absolute meter mark."""
from __future__ import annotations

from cable_system.config import CFG


def pulse_to_meter(pulse: int) -> float:
    return pulse / CFG.trace.pulses_per_meter


def meter_to_pulse(meter: float) -> int:
    return int(round(meter * CFG.trace.pulses_per_meter))
