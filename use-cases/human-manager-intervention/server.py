"""FastAPI + full-duplex WebSocket server for Human Manager Intervention."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from hub import InterventionHub, VALID_TRACKS

STATIC_DIR = Path(__file__).resolve().parent / "static"


class ManagerActionRequest(BaseModel):
    manager_name: str = "Manager"


def create_app(hub: InterventionHub, *, lifespan: Any = None) -> FastAPI:
    """Create the FastAPI app for live transcript monitoring and full-duplex manager barge-in."""
    app = FastAPI(title="Human Manager Intervention", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "active_calls": hub.active_call_count()}

    @app.get("/api/calls")
    async def list_calls() -> dict[str, Any]:
        return {"calls": hub.list_calls()}

    @app.get("/api/calls/{call_id}")
    async def get_call(call_id: str) -> dict[str, Any]:
        detail = hub.get_call(call_id)
        if detail is None:
            raise HTTPException(status_code=404, detail="Call not found")
        return detail

    @app.post("/api/calls/{call_id}/barge")
    async def barge_call(
        call_id: str,
        body: ManagerActionRequest | None = None,
    ) -> dict[str, Any]:
        manager = body.manager_name if body else "Manager"
        ok, code = await hub.start_barge(call_id, manager_name=manager)
        if not ok:
            status = 404 if code == "CALL_NOT_LIVE" else 502
            raise HTTPException(status_code=status, detail=code or "BARGE_FAILED")
        return {"ok": True, "call": hub.get_call(call_id)}

    @app.post("/api/calls/{call_id}/spy")
    async def spy_call(
        call_id: str,
        body: ManagerActionRequest | None = None,
    ) -> dict[str, Any]:
        manager = body.manager_name if body else None
        ok, code = await hub.return_to_spy(call_id, manager_name=manager)
        if not ok:
            status = 404 if code == "CALL_NOT_LIVE" else 502
            raise HTTPException(status_code=status, detail=code or "SPY_FAILED")
        return {"ok": True, "call": hub.get_call(call_id)}

    @app.websocket("/ws/manager")
    async def manager_events(ws: WebSocket) -> None:
        await ws.accept()
        queue = hub.subscribe_events()
        try:
            await ws.send_json(hub.snapshot())

            async def _sender() -> None:
                while True:
                    event = await queue.get()
                    await ws.send_json(event)

            async def _receiver() -> None:
                while True:
                    msg = await ws.receive()
                    if msg.get("type") == "websocket.disconnect":
                        return

            sender = asyncio.create_task(_sender())
            receiver = asyncio.create_task(_receiver())
            done, pending = await asyncio.wait(
                [sender, receiver], return_when=asyncio.FIRST_COMPLETED
            )
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            for task in done:
                if not task.cancelled():
                    exc = task.exception()
                    if exc is not None and not isinstance(
                        exc, (WebSocketDisconnect, asyncio.CancelledError)
                    ):
                        raise exc
        except (WebSocketDisconnect, asyncio.CancelledError):
            return
        finally:
            hub.unsubscribe_events(queue)

    @app.websocket("/ws/audio/{call_id}")
    async def manager_audio(
        ws: WebSocket,
        call_id: str,
        track: str = Query(default="mix"),
    ) -> None:
        """Full-duplex 24 kHz mono s16le PCM WebSocket (downlink call audio + uplink manager mic)."""
        if track not in VALID_TRACKS:
            await ws.close(code=1008, reason="Invalid track")
            return
        if hub.get_call(call_id) is None:
            await ws.close(code=1008, reason="Unknown call")
            return

        await ws.accept()
        queue = hub.subscribe_audio(call_id, track=track)
        try:
            async def _downlink() -> None:
                while True:
                    pcm = await queue.get()
                    if pcm is None:
                        await ws.close(code=1000, reason="Call ended")
                        return
                    await ws.send_bytes(pcm)

            async def _uplink() -> None:
                while True:
                    msg = await ws.receive()
                    if msg.get("type") == "websocket.disconnect":
                        return
                    data = msg.get("bytes")
                    if data:
                        await hub.inject_manager_audio(call_id, data)

            downlink = asyncio.create_task(_downlink())
            uplink = asyncio.create_task(_uplink())
            done, pending = await asyncio.wait(
                [downlink, uplink], return_when=asyncio.FIRST_COMPLETED
            )
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            for task in done:
                if not task.cancelled():
                    exc = task.exception()
                    if exc is not None and not isinstance(
                        exc, (WebSocketDisconnect, asyncio.CancelledError)
                    ):
                        raise exc
        except (WebSocketDisconnect, asyncio.CancelledError):
            return
        finally:
            hub.unsubscribe_audio(call_id, track, queue)

    return app
