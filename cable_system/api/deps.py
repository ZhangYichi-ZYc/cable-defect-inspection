"""Application-level shared state.

A single Orchestrator runs in a background asyncio task; the FastAPI
routes broadcast its results to all connected WebSocket clients and
also accept REST queries against the traceability DB.
"""
from __future__ import annotations

import asyncio
import collections
import time
from typing import Optional

from cable_system.pipeline.orchestrator import FrameResult, Orchestrator
from cable_system.simulation.pipeline import SimulationPipeline
from cable_system.traceability.trace_engine import TraceEngine


class AppState:
    def __init__(self) -> None:
        self.orchestrator: Optional[Orchestrator] = None
        self.simulation: Optional[SimulationPipeline] = None
        self.task: Optional[asyncio.Task] = None
        self.clients: set[asyncio.Queue] = set()
        self.last_results: collections.deque[FrameResult] = collections.deque(maxlen=120)
        self.last_inference_ms: collections.deque[float] = collections.deque(maxlen=200)
        self.last_pulse_times: collections.deque[float] = collections.deque(maxlen=60)
        self._running = False
        self.trace = TraceEngine()

    def is_running(self) -> bool:
        return self._running

    async def start(self) -> None:
        if self._running:
            return
        if self.orchestrator is None:
            self.orchestrator = Orchestrator()
        if self.simulation is None:
            self.simulation = SimulationPipeline(seed=int(time.time()) % 65521)
        self._running = True
        self.task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        self._running = False
        if self.task:
            self.task.cancel()
            try:
                await self.task
            except (asyncio.CancelledError, Exception):
                pass
        self.task = None

    async def _run(self) -> None:
        assert self.orchestrator and self.simulation
        try:
            async for res in self.orchestrator.stream(self.simulation, push_to_db=True):
                if not self._running:
                    break
                self.last_results.append(res)
                self.last_inference_ms.append(res.inference_ms)
                self.last_pulse_times.append(time.time())
                # broadcast
                stale = []
                for q in list(self.clients):
                    try:
                        if q.qsize() > 32:
                            # client too slow; drop oldest
                            try:
                                q.get_nowait()
                            except Exception:
                                pass
                        q.put_nowait(res)
                    except asyncio.QueueFull:
                        stale.append(q)
                for s in stale:
                    self.clients.discard(s)
        except asyncio.CancelledError:
            return

    def add_client(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=64)
        self.clients.add(q)
        return q

    def remove_client(self, q: asyncio.Queue) -> None:
        self.clients.discard(q)

    def fps(self) -> float:
        n = len(self.last_pulse_times)
        if n < 2:
            return 0.0
        span = self.last_pulse_times[-1] - self.last_pulse_times[0]
        return (n - 1) / span if span > 0 else 0.0

    def stats(self) -> dict:
        base = self.trace.stats()
        if self.last_inference_ms:
            ms = list(self.last_inference_ms)
            base["inference_ms_avg"] = sum(ms) / len(ms)
            ms_sorted = sorted(ms)
            base["inference_ms_p95"] = ms_sorted[int(0.95 * (len(ms_sorted) - 1))]
        else:
            base["inference_ms_avg"] = 0.0
            base["inference_ms_p95"] = 0.0
        base["fps"] = self.fps()
        return base


_STATE = AppState()


def get_state() -> AppState:
    return _STATE
