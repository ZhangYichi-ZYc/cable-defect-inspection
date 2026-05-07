"""Seed the traceability DB with N seconds of simulation+detection.

Useful for showing the dashboard data without keeping the simulation
running, or for offline benchmarking.
"""
from __future__ import annotations

import argparse
import asyncio
import time

from cable_system.pipeline.orchestrator import Orchestrator
from cable_system.simulation.pipeline import SimulationPipeline
from cable_system.traceability.db import get_db


async def _run(seconds: float) -> None:
    sim = SimulationPipeline(seed=int(time.time()) % 65521)
    orch = Orchestrator()
    deadline = time.time() + seconds
    n = 0
    async for r in orch.stream(sim, push_to_db=True):
        n += 1
        if time.time() >= deadline:
            break
    print(f"seeded {n} frames covering ~{r.abs_meter:.2f} m")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--reset", action="store_true", help="wipe DB before seeding")
    args = ap.parse_args()
    if args.reset:
        get_db().reset()
        print("DB reset.")
    asyncio.run(_run(args.seconds))


if __name__ == "__main__":
    main()
