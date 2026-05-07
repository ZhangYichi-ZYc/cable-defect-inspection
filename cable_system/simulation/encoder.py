"""Differential rotary encoder simulator.

Hardware-level synchronization in the thesis: each encoder pulse
corresponds to a fixed physical advancement (25 um == one scan line).
For traceability the pulse count is the absolute primary key.
"""
from __future__ import annotations

from dataclasses import dataclass

from cable_system.config import CFG


@dataclass
class EncoderState:
    pulse_count: int
    abs_meter: float


class Encoder:
    def __init__(self) -> None:
        self.cfg = CFG.trace
        self.phys = CFG.physical
        self._pulse = 0

    @property
    def state(self) -> EncoderState:
        return EncoderState(
            pulse_count=self._pulse,
            abs_meter=self._pulse / self.cfg.pulses_per_meter,
        )

    def advance(self, n_lines: int) -> EncoderState:
        """Advance by n scan lines (each 25 um => 1 pulse)."""
        self._pulse += n_lines
        return self.state

    def meter_for_pulse(self, pulse: int) -> float:
        return pulse / self.cfg.pulses_per_meter
