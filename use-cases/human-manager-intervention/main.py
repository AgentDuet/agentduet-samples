"""Human Manager Intervention — AgentDuet + Gemini Live S2S + FastAPI.

Bridges incoming calls in silent spy mode with isolated caller/callee live
transcription and escalation detection. When a live call escalates or requires
senior guidance, a manager clicks "Join conversation" in the dashboard to invoke
``call.barge()`` and speak openly with both participants at the same time via
full-duplex 24 kHz Web Audio PCM.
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

from hub import InterventionHub, SAMPLE_RATE
from monitor import MODEL, monitor_call
from server import create_app

HERE = Path(__file__).resolve().parent
load_dotenv(HERE / ".env")
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)
logger = logging.getLogger("human_manager_intervention")

MANAGER_HOST = os.getenv("MANAGER_HOST", "127.0.0.1")
MANAGER_PORT = int(os.getenv("MANAGER_PORT", "8080"))


def build_runtime_app(hub: InterventionHub | None = None):
    access_token = os.getenv("MANAGER_ACCESS_TOKEN")
    if not access_token:
        raise RuntimeError("Set MANAGER_ACCESS_TOKEN for the manager dashboard")
    runtime_hub = hub or InterventionHub()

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
                "Manager intervention console online (model=%s, dashboard=http://%s:%d)",
                MODEL,
                MANAGER_HOST,
                MANAGER_PORT,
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
                        logger.exception("Manager monitor failed for call %s", call.id)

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
                await runtime_hub.flush_writes()

    return create_app(runtime_hub, access_token=access_token, lifespan=lifespan)


def main() -> None:
    if not os.getenv("AGENTDUET_API_KEY") or not os.getenv("AGENTDUET_CONNECTOR_UUID"):
        raise SystemExit("Set AGENTDUET_API_KEY and AGENTDUET_CONNECTOR_UUID")
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        raise SystemExit("Set GEMINI_API_KEY or GOOGLE_API_KEY")

    app = build_runtime_app()
    uvicorn.run(app, host=MANAGER_HOST, port=MANAGER_PORT, log_level="info")


if __name__ == "__main__":
    main()
