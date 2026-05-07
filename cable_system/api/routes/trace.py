"""REST routes for traceability queries and run-control."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from cable_system.api.deps import get_state

router = APIRouter()


@router.get("/api/trace")
def get_trace(start: float = Query(..., ge=0.0), end: float = Query(..., gt=0.0)) -> dict:
    if end <= start:
        raise HTTPException(status_code=400, detail="end must be > start")
    state = get_state()
    return state.trace.get_meter_window(start, end)


@router.get("/api/stats")
def get_stats() -> dict:
    return get_state().stats()


@router.post("/api/run/start")
async def run_start() -> dict:
    state = get_state()
    await state.start()
    return {"running": state.is_running()}


@router.post("/api/run/stop")
async def run_stop() -> dict:
    state = get_state()
    await state.stop()
    return {"running": state.is_running()}


@router.get("/api/run/status")
def run_status() -> dict:
    return {"running": get_state().is_running(), "fps": get_state().fps()}
