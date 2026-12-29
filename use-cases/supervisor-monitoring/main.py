"""Live transcript and supervisor monitoring — AgentDuet + Gemini Live S2S + FastAPI.

Starts the AgentDuet ``SessionManager`` alongside the FastAPI/WebSocket
supervisor dashboard so supervisors can watch isolated caller/callee live
transcripts and silently listen to 24 kHz mono PCM call audio in the browser.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
import uvicorn

from agentduet import (
    CallAudioConfig,
    IncomingCallNotification,
    SessionManager,
    SessionManagerConfig,
    new_session_id,
)

from hub import SAMPLE_RATE, SupervisorHub
from monitor import MODEL, monitor_call
from server import create_app, require_local_host

HERE = Path(__file__).resolve().parent
load_dotenv(HERE / ".env")
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)
logger = logging.getLogger("supervisor_monitoring")

SUPERVISOR_HOST = os.getenv("SUPERVISOR_HOST", "127.0.0.1")
SUPERVISOR_PORT = int(os.getenv("SUPERVISOR_PORT", "8080"))


def build_runtime_app(hub: SupervisorHub | None = None):
    """Build the FastAPI app with AgentDuet SessionManager managed in its lifespan."""
    runtime_hub = hub or SupervisorHub()

    @asynccontextmanager
    async def lifespan(_app):
        api_key = os.getenv("AGENTDUET_API_KEY")
        connector_uuid = os.getenv("AGENTDUET_CONNECTOR_UUID")
        if not api_key or not connector_uuid:
            raise RuntimeError("Set AGENTDUET_API_KEY and AGENTDUET_CONNECTOR_UUID")
        if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
            raise RuntimeError("Set GEMINI_API_KEY or GOOGLE_API_KEY")

        config = SessionManagerConfig.create(
            api_key=api_key,
            connector_uuid=connector_uuid,
            call_audio=CallAudioConfig(sample_rate=SAMPLE_RATE, buffer_size=1024 * 1024),
        )
        call_tasks: set[asyncio.Task[None]] = set()

        async with SessionManager(config) as sm:
            logger.info(
                "Supervisor monitor online (model=%s, dashboard=http://%s:%d)",
                MODEL,
                SUPERVISOR_HOST,
                SUPERVISOR_PORT,
            )

            @sm.on_incoming_call
            async def on_call(noti: IncomingCallNotification) -> None:
                session = await sm.open_session(
                    noti.session_id or new_session_id(),
                    noti.subscriber_id,
                )
                call = await session.process_call(noti)

                async def _run() -> None:
                    try:
                        await monitor_call(call, runtime_hub)
                    except Exception:
                        logger.exception("Supervisor monitor failed for call %s", call.id)

                task = asyncio.create_task(_run())
                call_tasks.add(task)
                task.add_done_callback(call_tasks.discard)

            runner = asyncio.create_task(sm.run_forever())
            try:
                yield
            finally:
                runner.cancel()
                for task in list(call_tasks):
                    task.cancel()
                await asyncio.gather(runner, *call_tasks, return_exceptions=True)

    return create_app(runtime_hub, lifespan=lifespan)


def main() -> None:
    try:
        require_local_host(SUPERVISOR_HOST)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if not os.getenv("AGENTDUET_API_KEY") or not os.getenv("AGENTDUET_CONNECTOR_UUID"):
        raise SystemExit("Set AGENTDUET_API_KEY and AGENTDUET_CONNECTOR_UUID")
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        raise SystemExit("Set GEMINI_API_KEY or GOOGLE_API_KEY")

    app = build_runtime_app()
    uvicorn.run(app, host=SUPERVISOR_HOST, port=SUPERVISOR_PORT, log_level="info")


if __name__ == "__main__":
    main()
