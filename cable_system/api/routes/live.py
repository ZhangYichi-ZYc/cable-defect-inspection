"""WebSocket route: streams orchestrator results to connected clients."""
from __future__ import annotations

import asyncio
from dataclasses import asdict

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from cable_system.api.deps import get_state

router = APIRouter()


@router.websocket("/ws/live")
async def ws_live(ws: WebSocket) -> None:
    await ws.accept()
    state = get_state()
    if not state.is_running():
        await state.start()
    q = state.add_client()
    try:
        # send a snapshot of recent frames first
        recent = list(state.last_results)[-30:]
        for r in recent:
            await ws.send_json({"type": "frame", "data": asdict(r)})
        while True:
            res = await q.get()
            await ws.send_json({"type": "frame", "data": asdict(res)})
    except WebSocketDisconnect:
        pass
    except asyncio.CancelledError:
        pass
    finally:
        state.remove_client(q)
