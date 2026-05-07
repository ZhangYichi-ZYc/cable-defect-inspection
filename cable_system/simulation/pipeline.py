"""End-to-end simulation pipeline.

Yields synchronized (frame, encoder, ground_truth) tuples at sim_fps.
Real hardware runs at 200 kHz line rate; for visualization we
downsample to a few hundred frames/s and let the orchestrator and UI
keep up.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import AsyncIterator, Optional

import numpy as np

from cable_system.config import CFG
from cable_system.simulation.cable_generator import CableGenerator, CableScanGT
from cable_system.simulation.defect_injector import DefectInjector, DefectAnnotation
from cable_system.simulation.print_renderer import PrintRenderer, PrintAnnotation
from cable_system.simulation.encoder import Encoder, EncoderState


@dataclass
class SimFrame:
    image: np.ndarray
    cable_gt: CableScanGT
    encoder: EncoderState
    defects: list[DefectAnnotation] = field(default_factory=list)
    prints: list[PrintAnnotation] = field(default_factory=list)


class SimulationPipeline:
    def __init__(self, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)
        self.gen = CableGenerator(rng=self.rng)
        self.defects = DefectInjector(rng=self.rng)
        self.printer = PrintRenderer(rng=self.rng)
        self.encoder = Encoder()
        self.cfg_phys = CFG.physical
        self.cfg_sim = CFG.simulation

    def step(self) -> SimFrame:
        img, gt = self.gen.next_frame()
        # Inject surface defects first (so prints overlay them, like reality).
        radius_px = (gt.diameter_um / 2.0) / self.cfg_phys.pixel_pitch_um
        img2, def_anns = self.defects.maybe_inject(img, gt.center_px, radius_px)
        # Render meter mark / print
        m_per_row = self.cfg_phys.pixel_pitch_um / 1_000_000.0
        img3, print_anns = self.printer.maybe_render(img2, gt.abs_meter, m_per_row)
        # Advance encoder by rows_per_frame pulses (each line = one pulse)
        enc = self.encoder.advance(self.cfg_sim.rows_per_frame)
        return SimFrame(
            image=img3,
            cable_gt=gt,
            encoder=enc,
            defects=def_anns,
            prints=print_anns,
        )

    async def stream(self, fps: Optional[float] = None) -> AsyncIterator[SimFrame]:
        target_fps = fps or self.cfg_sim.sim_fps
        period = 1.0 / target_fps
        loop = asyncio.get_event_loop()
        next_tick = loop.time()
        while True:
            frame = self.step()
            yield frame
            next_tick += period
            now = loop.time()
            sleep = max(0.0, next_tick - now)
            if sleep > 0:
                await asyncio.sleep(sleep)
            else:
                # Falling behind target fps; reset cadence and still yield
                # the event loop so other tasks (websocket I/O, REST handlers)
                # can run.
                next_tick = now
                await asyncio.sleep(0)
