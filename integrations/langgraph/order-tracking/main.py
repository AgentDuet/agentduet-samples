"""
ParcelPilot order tracking — AgentDuet + Gemini Live + LangGraph.

Inbound voice agent for order tracking and gated modifications against a
local mock order database. Phone only — no WhatsApp/SMS setup required.
"""

from __future__ import annotations

import asyncio
import sys
import logging
import os
from pathlib import Path
from typing import Any


# Gemini runtime is shared within integrations; keep it when copying this sample.
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "integrations"))
from gemini_runtime import GeminiBridge, connect_live, managed_call

from dotenv import load_dotenv
from google.genai import types
from google.genai.live import AsyncSession

from agentduet import (
    BufferFullError,
    Call,
    CallAudioConfig,
    CallClosedError,
    IncomingCallNotification,
    SessionManager,
    SessionManagerConfig,
    new_session_id,
)

from graph import OrderSession
from prompts import AGENT_NAME, BRAND_NAME, CALL_START_KICKOFF, SYSTEM_PROMPT
import orders

HERE = Path(__file__).resolve().parent
load_dotenv(HERE / ".env")
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

SAMPLE_RATE = 24000
MODEL = os.getenv("GEMINI_LIVE_MODEL", "models/gemini-3.1-flash-live-preview")


class GeminiOrderBridge(GeminiBridge):
    def __init__(
        self,
        call: Call,
        live: AsyncSession,
        order_session: OrderSession,
    ):
        super().__init__()
        self._call = call
        self._live = live
        self._orders = order_session
        self._terminated = False
        self._hang_up_requested = False
        self._tasks: list[asyncio.Task] = []


    async def run(self) -> None:
        self._call.on_hangup(self._on_hangup)
        await self._live.send_realtime_input(text=CALL_START_KICKOFF)
        to_model = asyncio.create_task(self._to_model())
        from_model = asyncio.create_task(self._from_model())
        self._tasks = [to_model, from_model]
        await self._run_tasks([to_model, from_model])

    async def _to_model(self) -> None:
        try:
            async for chunk in self._call.caller.audio_stream():
                if self._terminated:
                    break
                await self._live.send_realtime_input(
                    audio=types.Blob(
                        data=chunk,
                        mime_type=f"audio/pcm;rate={SAMPLE_RATE}",
                    )
                )
        except Exception:
            if not self._terminated:
                raise

    async def _from_model(self) -> None:
        try:
            while not self._terminated:
                async for response in self._live.receive():
                    self._observe_response(response)
                    if self._terminated:
                        return
                    sc = response.server_content
                    if sc and sc.interrupted:
                        await self._call.clear_send_audio_buffer()
                        break
                    if sc and sc.model_turn:
                        for part in sc.model_turn.parts or []:
                            if part.inline_data and part.inline_data.data:
                                try:
                                    await self._send_audio(part.inline_data.data)
                                except BufferFullError:
                                    logger.warning("Buffer full - drop audio")
                                except CallClosedError:
                                    return
                    if response.tool_call:
                        responses = []
                        for fc in response.tool_call.function_calls:
                            args = dict(fc.args or {})
                            result = await self._orders.ainvoke_tool(fc.name, args)
                            if result.get("hang_up"):
                                self._hang_up_requested = True
                            responses.append(
                                types.FunctionResponse(
                                    id=fc.id,
                                    name=fc.name,
                                    response=result,
                                )
                            )
                        await self._live.send_tool_response(
                            function_responses=responses
                        )
                        if self._hang_up_requested:
                            self._request_end_call(disconnect=False)
        except CallClosedError:
            await self._on_hangup(None)
        except Exception:
            if not self._terminated:
                raise


async def handle_call(call: Call) -> None:
    async with managed_call(call):
        orders.reload_orders()
        order_session = OrderSession(thread_id=call.id)

        config = types.LiveConnectConfig(
            response_modalities=[types.Modality.AUDIO],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Zephyr")
                )
            ),
            tools=[types.Tool(function_declarations=order_session.gemini_declarations())],
            system_instruction=SYSTEM_PROMPT,
        )

        async with connect_live(model=MODEL, config=config) as live:
            answered = await call.answer()
            if not answered:
                logger.error(
                    "answer failed: %s (%s)",
                    answered.error_message,
                    answered.error_code,
                )
                return
            await GeminiOrderBridge(call, live, order_session).run()

        logger.info("Call %s graph snapshot=%s", call.id, order_session.snapshot())


async def main() -> None:
    api_key = os.environ.get("AGENTDUET_API_KEY")
    connector = os.environ.get("AGENTDUET_CONNECTOR_UUID")
    if not api_key or not connector:
        raise SystemExit(
            "Set AGENTDUET_API_KEY and AGENTDUET_CONNECTOR_UUID in .env"
        )
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        raise SystemExit("Set GEMINI_API_KEY (or GOOGLE_API_KEY) in .env")

    config = SessionManagerConfig.create(
        api_key=api_key,
        connector_uuid=connector,
        call_audio=CallAudioConfig(sample_rate=SAMPLE_RATE, buffer_size=1024 * 1024),
    )
    async with SessionManager(config) as sm:
        logger.info("%s order-tracking agent (%s) online", AGENT_NAME, BRAND_NAME)

        @sm.on_incoming_call
        async def on_call(noti: IncomingCallNotification) -> None:
            session = await sm.open_session(new_session_id(), noti.subscriber)
            call = await session.process_call(noti)
            try:
                await handle_call(call)
            except Exception:
                logger.exception("Call %s failed", call.id)

        await sm.run_forever()


if __name__ == "__main__":
    asyncio.run(main())
