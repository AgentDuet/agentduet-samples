"""FastAPI and WebSocket backend for the live supervisor monitoring dashboard."""

from __future__ import annotations

import asyncio
import ipaddress
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from hub import SupervisorHub, VALID_TRACKS

STATIC_DIR = Path(__file__).resolve().parent / "static"


def require_local_host(host: str) -> None:
    """This unauthenticated example must only listen on a loopback interface."""
    try:
        local = ipaddress.ip_address(host).is_loopback
    except ValueError:
        local = host == "localhost"
    if not local:
        raise ValueError("Supervisor dashboard must bind to loopback; use an authenticated proxy for remote access")


def _same_origin(ws: WebSocket) -> bool:
    origin = ws.headers.get("origin")
    scheme = "https" if ws.url.scheme == "wss" else "http"
    return origin is None or origin == f"{scheme}://{ws.headers.get('host')}"


def create_app(hub: SupervisorHub, *, lifespan: Any = None) -> FastAPI:
    """Create the FastAPI application streaming live transcripts and silent PCM audio."""
    app = FastAPI(title="Supervisor Monitoring", lifespan=lifespan)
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

    @app.websocket("/ws/supervisor")
    async def supervisor_events(ws: WebSocket) -> None:
        if not _same_origin(ws):
            await ws.close(code=1008, reason="Cross-origin access denied")
            return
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
                    if exc is not None and not isinstance(exc, (WebSocketDisconnect, asyncio.CancelledError)):
                        raise exc
        except (WebSocketDisconnect, asyncio.CancelledError):
            return
        finally:
            hub.unsubscribe_events(queue)

    @app.websocket("/ws/audio/{call_id}")
    async def supervisor_audio(
        ws: WebSocket,
        call_id: str,
        track: str = Query(default="mix"),
    ) -> None:
        if not _same_origin(ws):
            await ws.close(code=1008, reason="Cross-origin access denied")
            return
        if track not in VALID_TRACKS:
            await ws.close(code=1008, reason="Invalid track")
            return
        call = hub.get_call(call_id)
        if call is None:
            await ws.close(code=1008, reason="Unknown call")
            return
        if call["status"] != "live":
            await ws.close(code=1000, reason="Call already ended")
            return

        await ws.accept()
        queue = hub.subscribe_audio(call_id, track=track)
        try:
            async def _audio_sender() -> None:
                while True:
                    pcm = await queue.get()
                    if pcm is None:
                        await ws.close(code=1000, reason="Call ended")
                        return
                    await ws.send_bytes(pcm)

            async def _audio_receiver() -> None:
                while True:
                    msg = await ws.receive()
                    if msg.get("type") == "websocket.disconnect":
                        return

            sender = asyncio.create_task(_audio_sender())
            receiver = asyncio.create_task(_audio_receiver())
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
            hub.unsubscribe_audio(call_id, track, queue)

    return app
