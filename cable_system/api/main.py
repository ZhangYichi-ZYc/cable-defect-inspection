"""FastAPI application entrypoint."""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from cable_system.api.deps import get_state
from cable_system.api.routes import live, trace
from cable_system.config import CFG


@asynccontextmanager
async def lifespan(app: FastAPI):
    # auto-start the simulation+detection loop so the dashboard has data
    await get_state().start()
    yield
    await get_state().stop()


app = FastAPI(title="Cable Inspection Demo", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(CFG.api.cors_origins) + ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(live.router)
app.include_router(trace.router)


@app.get("/")
def root() -> dict:
    return {
        "service": "cable-inspection-demo",
        "running": get_state().is_running(),
        "endpoints": [
            "GET /api/stats",
            "GET /api/trace?start=0&end=1",
            "POST /api/run/start",
            "POST /api/run/stop",
            "WS  /ws/live",
        ],
    }
