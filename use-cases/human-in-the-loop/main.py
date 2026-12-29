"""Human in the loop — seamless AI-to-human warm handoff with whispered context.

Telephony flow:
1. The AI assistant answers the incoming call via ``call.answer()`` and helps the
   caller over Gemini Live S2S (collecting name, reference, and issue details).
2. When the issue requires human judgment, empathy, or specialized expertise (or
   the caller requests a human), Gemini invokes ``handoff_to_human`` with the
   collected conversation context.
3. The bridge rings the live human agent via ``call.connect()`` from ``LIVE``:
   - If the human agent does not answer (``CALL_UNANSWERED``), the caller stays
     connected and the AI apologizes, logs the attempt, and continues assisting.
   - If the human agent answers, the bridge enters ``call.whisper()`` so ONLY the
     human agent hears a concise private summary of the caller's request — ensuring
     the caller never has to repeat themselves.
4. Once the whispered briefing finishes playing, the bridge calls ``call.close()``
   (NEVER ``disconnect()``), releasing the AI while leaving the caller and live
   human agent connected seamlessly.
"""

from __future__ import annotations

import asyncio
from enum import Enum
import inspect
import logging
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google.genai import errors as genai_errors
from google.genai import types
from google.genai.live import AsyncSession
from websockets import ConnectionClosed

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

from gemini_runtime import GeminiBridge, connect_live, finish_call, managed_call
from handoff_store import (
    DEFAULT_HANDOFFS_PATH,
    HandoffStore,
    mask_phone,
    normalize_handoff_args,
)

HERE = Path(__file__).resolve().parent
load_dotenv(HERE / ".env")
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)
logger = logging.getLogger("human_in_the_loop")

SAMPLE_RATE = 24000
MODEL = os.getenv("GEMINI_LIVE_MODEL", "models/gemini-3.1-flash-live-preview")
VOICE_NAME = os.getenv("GEMINI_VOICE", "Zephyr")
COMPANY_NAME = os.getenv("COMPANY_NAME", "Northstar Support")
RING_TIME_SECONDS = int(os.getenv("RING_TIME_SECONDS", "30"))
BRIEFING_DRAIN_TIMEOUT = float(os.getenv("BRIEFING_DRAIN_TIMEOUT", "12"))


class HandoffPhase(str, Enum):
    AI_ACTIVE = "ai_active"
    CONNECTING = "connecting"
    WHISPER_BRIEFING = "whisper_briefing"
    RELEASED = "released"


SYSTEM_INSTRUCTION = f"""You are a helpful, empathetic voice support assistant for {COMPANY_NAME}.

Greet the caller warmly and ask how you can help today.
Handle straightforward questions directly and concisely.

HANDOFF RULES:
When a caller encounters an issue that requires human judgment, empathy, account exceptions,
complex disputes, billing waivers, sensitive complaints, or explicitly asks for a live person:
1. Briefly confirm the key context you already heard (caller's name, account/order reference if given,
   and what they need) without forcing them to repeat details they already shared.
2. Tell the caller smoothly: "I'm bringing a live specialist onto the line right now and I'll pass along everything we discussed so you won't need to repeat yourself."
3. Immediately call the `handoff_to_human` tool with a clear summary and concise `whisper_briefing`.
4. Follow the `handoff_to_human` tool response carefully:
   - If `"mode": "whisper"`, you are speaking PRIVATELY to the live human agent (the caller cannot hear you).
     Deliver a crisp 1–2 sentence context handoff (caller name, reference, issue, and what was already tried),
     then stop speaking immediately so the system hands the call over cleanly.
   - If `"ok": false` (human unavailable), you are back with the caller. Apologize warmly, let them know
     a specialist is temporarily unavailable, and continue helping or take a callback request.
5. Keep responses natural and brief — this is a live phone call.
"""


HANDOFF_TO_HUMAN_TOOL = types.FunctionDeclaration(
    name="handoff_to_human",
    description=(
        "Warm-transfer the active call to a live human agent with a private whispered "
        "context briefing so the caller does not have to repeat themselves."
    ),
    parameters={
        "type": "object",
        "properties": {
            "caller_name": {"type": "string", "description": "Caller name if provided."},
            "account_ref": {
                "type": "string",
                "description": "Account, ticket, or order reference if provided.",
            },
            "reason": {
                "type": "string",
                "description": "Why human judgment, empathy, or expertise is needed.",
            },
            "urgency": {
                "type": "string",
                "enum": ["normal", "high", "urgent"],
                "description": "Urgency level for the receiving human agent.",
            },
            "issue_summary": {
                "type": "string",
                "description": "Concise factual summary of the caller's request.",
            },
            "attempted_steps": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Steps already checked or discussed with the caller.",
            },
            "whisper_briefing": {
                "type": "string",
                "description": (
                    "Short 1-2 sentence spoken briefing to whisper privately to the "
                    "human agent upon answer."
                ),
            },
        },
        "required": ["reason", "urgency", "issue_summary", "whisper_briefing"],
    },
)

END_CALL_TOOL = types.FunctionDeclaration(
    name="end_call",
    description="End the phone call after resolving the caller's request without a human handoff.",
    parameters={"type": "object", "properties": {}, "required": []},
)


class GeminiHumanInTheLoopBridge(GeminiBridge):
    """Full-duplex AI assistant with seamless warm handoff and private agent briefing."""

    def __init__(
        self,
        call: Call,
        live: AsyncSession,
        *,
        store: HandoffStore | None = None,
        ring_time_seconds: int = RING_TIME_SECONDS,
        drain_timeout: float = BRIEFING_DRAIN_TIMEOUT,
    ) -> None:
        super().__init__()
        self._call = call
        self._live = live
        self._store = store or HandoffStore(path=DEFAULT_HANDOFFS_PATH)
        self._ring_time_seconds = ring_time_seconds
        self._drain_timeout = drain_timeout
        self._phase = HandoffPhase.AI_ACTIVE
        self._phase_lock = asyncio.Lock()
        self._tool_task: asyncio.Task[None] | None = None
        self._tool_error: BaseException | None = None
        self.handed_off = False

    @property
    def phase(self) -> HandoffPhase:
        return self._phase

    async def _send_audio(self, data: bytes) -> None:
        if self._phase not in {HandoffPhase.AI_ACTIVE, HandoffPhase.CONNECTING, HandoffPhase.WHISPER_BRIEFING}:
            return
        await super()._send_audio(data)

    async def run(self) -> None:
        self._call.on_hangup(self._on_hangup)
        await self._live.send_realtime_input(
            text=(
                f"The call is connected. Greet the caller warmly as {COMPANY_NAME} "
                "and ask how you can help."
            )
        )
        to_model = asyncio.create_task(self._to_model())
        from_model = asyncio.create_task(self._from_model())
        try:
            await self._run_tasks([to_model, from_model])
        finally:
            if self._tool_task and not self._tool_task.done():
                self._tool_task.cancel()
                await asyncio.gather(self._tool_task, return_exceptions=True)
        if self._tool_error is not None:
            raise self._tool_error

    def _tool_finished(self, task: asyncio.Task[None]) -> None:
        if not task.cancelled() and (error := task.exception()) is not None:
            self._tool_error = error
            self._terminated = True
            self._hangup.set()

    async def _to_model(self) -> None:
        try:
            async for chunk in self._call.caller.audio_stream():
                if self._terminated:
                    break
                # Pause feeding caller audio while briefing the human agent privately.
                if self._phase in {HandoffPhase.CONNECTING, HandoffPhase.WHISPER_BRIEFING, HandoffPhase.RELEASED}:
                    continue
                await self._live.send_realtime_input(
                    audio=types.Blob(
                        data=chunk,
                        mime_type=f"audio/pcm;rate={SAMPLE_RATE}",
                    )
                )
        except ConnectionClosed:
            if not self._terminated:
                raise
        except CallClosedError:
            await self._on_hangup(None)
        except Exception:
            if not self._terminated:
                raise

    async def _from_model(self) -> None:
        try:
            while not self._terminated:
                received_any = False
                async for response in self._live.receive():
                    received_any = True
                    if self._terminated:
                        break
                    self._observe_response(response)

                    if response.tool_call:
                        # Connecting the human can take the full ring timeout. Keep
                        # receiving Live messages while that telephony command runs.
                        previous = self._tool_task
                        function_calls = response.tool_call.function_calls

                        async def handle_tools(
                            previous: asyncio.Task[None] | None = previous,
                            function_calls: list[Any] = function_calls,
                        ) -> None:
                            if previous is not None:
                                await previous
                            await self._handle_tool_calls(function_calls)

                        self._tool_task = asyncio.create_task(handle_tools())
                        self._tool_task.add_done_callback(self._tool_finished)

                    sc = response.server_content
                    if sc is None:
                        continue

                    if sc.interrupted:
                        if self._phase == HandoffPhase.AI_ACTIVE:
                            await self._call.clear_send_audio_buffer()
                            continue
                        if self._phase == HandoffPhase.WHISPER_BRIEFING:
                            await self._release_to_humans(drain=False)
                            return

                    if sc.model_turn:
                        for part in sc.model_turn.parts or []:
                            if part.inline_data and part.inline_data.data:
                                if self._phase not in {
                                    HandoffPhase.AI_ACTIVE,
                                    HandoffPhase.CONNECTING,
                                    HandoffPhase.WHISPER_BRIEFING,
                                }:
                                    continue
                                try:
                                    await self._send_audio(part.inline_data.data)
                                except BufferFullError:
                                    logger.warning("Audio buffer full; dropping chunk")
                                except CallClosedError:
                                    raise

                    if sc.turn_complete and self._phase == HandoffPhase.WHISPER_BRIEFING:
                        await self._release_to_humans(drain=True)
                        return
                if not received_any and not self._terminated:
                    raise RuntimeError("Gemini Live receive ended without a response")
        except genai_errors.APIError:
            if not self._terminated:
                raise
        except ConnectionClosed:
            if not self._terminated:
                raise
        except CallClosedError:
            await self._on_hangup(None)
        except Exception:
            if not self._terminated:
                raise

    async def _handle_tool_calls(self, function_calls: list[Any]) -> None:
        responses: list[types.FunctionResponse] = []
        should_end = False
        release_immediately = False

        for fc in function_calls:
            args = dict(fc.args or {})
            if fc.name == "handoff_to_human":
                result, should_release = await self._execute_handoff(args)
                release_immediately = release_immediately or should_release
            elif fc.name == "end_call":
                should_end = True
                result = {"ok": True}
            else:
                result = {"ok": False, "error": f"Unknown tool: {fc.name}"}

            responses.append(
                types.FunctionResponse(
                    id=fc.id,
                    name=fc.name,
                    response=result,
                )
            )

        if responses and not self._terminated:
            await self._live.send_tool_response(function_responses=responses)

        if release_immediately:
            await self._release_to_humans(drain=False)
        elif should_end and self._phase == HandoffPhase.AI_ACTIVE:
            # Resolved without human handoff: disconnect cleanly after goodbye.
            self._request_end_call(disconnect=True)

    async def _execute_handoff(self, args: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        normalized = normalize_handoff_args(args)
        caller_val = self._call.caller.value if self._call.caller else None
        agent_val = getattr(self._call, "subscriber_id", None) or (
            self._call.callee.value if self._call.callee else None
        )

        async with self._phase_lock:
            if self._phase != HandoffPhase.AI_ACTIVE:
                return {"ok": False, "error": "Handoff already in progress or completed"}, False
            self._phase = HandoffPhase.CONNECTING
            await self._wait_for_playback_drain()
            logger.info(
                "Bridging call %s to live human agent (caller=%s, reason=%s)",
                self._call.id,
                mask_phone(caller_val),
                normalized["reason"],
            )

            connect_res = await self._call.connect(ring_time_seconds=self._ring_time_seconds)
            if not connect_res:
                code = getattr(connect_res, "error_code", None) or "CONNECT_FAILED"
                status = "human_unavailable" if code in {"CALL_UNANSWERED", "TIMEOUT"} else "connect_failed"
                self._store.record(
                    call_id=self._call.id,
                    caller=caller_val,
                    human_agent=agent_val,
                    normalized=normalized,
                    status=status,
                    whisper_delivered=False,
                    error_code=code,
                )
                logger.warning("Human handoff connect failed for call %s (%s)", self._call.id, code)
                self._phase = HandoffPhase.AI_ACTIVE
                return (
                    {
                        "ok": False,
                        "mode": "ai_active",
                        "error_code": code,
                        "instruction": (
                            "No live specialist answered right now. Apologize warmly to the caller, "
                            "reassure them you still have all their details, and offer to continue "
                            "helping or arrange a priority callback."
                        ),
                    },
                    False,
                )

            self.handed_off = True
            whisper_res = await self._call.whisper()
            if not whisper_res:
                code = getattr(whisper_res, "error_code", None) or "WHISPER_FAILED"
                logger.error(
                    "Connected human agent on call %s but whisper briefing failed (%s); releasing AI",
                    self._call.id,
                    code,
                )
                self._store.record(
                    call_id=self._call.id,
                    caller=caller_val,
                    human_agent=agent_val,
                    normalized=normalized,
                    status="handed_off",
                    whisper_delivered=False,
                    error_code=code,
                )
                self._phase = HandoffPhase.RELEASED
                return (
                    {
                        "ok": True,
                        "mode": "released",
                        "whisper_delivered": False,
                        "instruction": "The human agent is connected. Stay silent while the AI exits.",
                    },
                    True,
                )

            self._phase = HandoffPhase.WHISPER_BRIEFING
            self._store.record(
                call_id=self._call.id,
                caller=caller_val,
                human_agent=agent_val,
                normalized=normalized,
                status="handed_off",
                whisper_delivered=True,
            )
            logger.info(
                "Whispering private context briefing to human agent on call %s",
                self._call.id,
            )
            return (
                {
                    "ok": True,
                    "mode": "whisper",
                    "instruction": (
                        "You are now in private whisper mode heard ONLY by the live human agent. "
                        "Speak this concise handoff briefing now and stop immediately afterward: "
                        f"{normalized['whisper_briefing']}"
                    ),
                },
                False,
            )

    async def _wait_for_playback_drain(self) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._drain_timeout
        while loop.time() < deadline and not self._terminated:
            remaining = max(0.05, deadline - loop.time())
            try:
                size = self._call.get_send_audio_buffer_size()
                if inspect.isawaitable(size):
                    size = await asyncio.wait_for(size, timeout=remaining)
            except CallClosedError:
                self._terminated = True
                return
            except asyncio.TimeoutError:
                return
            if size == 0 and loop.time() >= self._playback_until:
                return
            await asyncio.sleep(0.05)

    async def _release_to_humans(self, *, drain: bool) -> None:
        """Close ONLY the AI leg via call.close(), leaving caller and human connected."""
        async with self._phase_lock:
            self._phase = HandoffPhase.RELEASED
            if drain:
                await self._wait_for_playback_drain()
            if self._terminated:
                return
            logger.info("Releasing AI from call %s; caller and human agent remain connected", self._call.id)
            try:
                res = await asyncio.wait_for(self._call.close(), timeout=15)
                if res is not None and not res:
                    logger.error(
                        "AI release close() failed for call %s (%s)",
                        self._call.id,
                        getattr(res, "error_code", "UNKNOWN"),
                    )
            except CallClosedError:
                pass
            except asyncio.TimeoutError:
                logger.error("AI release close() timed out for call %s", self._call.id)
            finally:
                self._terminated = True
                self._hangup.set()


def build_live_config(caller_phone: str) -> types.LiveConnectConfig:
    return types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=VOICE_NAME)
            )
        ),
        tools=[types.Tool(function_declarations=[HANDOFF_TO_HUMAN_TOOL, END_CALL_TOOL])],
        system_instruction=(
            SYSTEM_INSTRUCTION
            + f"\nCaller's masked line reference: {mask_phone(caller_phone)}."
        ),
    )


async def handle_call(call: Call, *, store: HandoffStore | None = None) -> None:
    """Answer with Gemini Live S2S and hand off smoothly to a live human agent when needed."""
    # disconnect=False ensures call.close() releases ONLY the AI after call.connect() succeeds.
    bridge: GeminiHumanInTheLoopBridge | None = None
    async with managed_call(call, disconnect=False):
        try:
            caller_phone = call.caller.value if call.caller else "unknown"
            async with connect_live(model=MODEL, config=build_live_config(caller_phone)) as live:
                answered = await call.answer()
                if not answered:
                    logger.error(
                        "Answer failed for call %s: %s (%s)",
                        call.id,
                        getattr(answered, "error_message", "UNKNOWN"),
                        getattr(answered, "error_code", "UNKNOWN"),
                    )
                    raise RuntimeError("Failed to answer incoming call")
                bridge = GeminiHumanInTheLoopBridge(call, live, store=store)
                await bridge.run()
        except CallClosedError:
            # Telephony commands can fail this way when the caller hangs up.
            pass
        except BaseException:
            if bridge is None or not bridge.handed_off:
                try:
                    await finish_call(call, disconnect=True)
                except Exception as exc:
                    logger.error("Failed to disconnect caller after AI error (%s)", type(exc).__name__)
            raise


async def main() -> None:
    if not os.getenv("AGENTDUET_API_KEY") or not os.getenv("AGENTDUET_CONNECTOR_UUID"):
        raise SystemExit("Set AGENTDUET_API_KEY and AGENTDUET_CONNECTOR_UUID")
    if not (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
        raise SystemExit("Set GEMINI_API_KEY or GOOGLE_API_KEY")

    config = SessionManagerConfig.create(
        api_key=os.environ["AGENTDUET_API_KEY"],
        connector_uuid=os.environ["AGENTDUET_CONNECTOR_UUID"],
        call_audio=CallAudioConfig(sample_rate=SAMPLE_RATE, buffer_size=1024 * 1024),
    )
    async with SessionManager(config) as sm:
        logger.info("Human-in-the-loop agent (%s) online (model=%s)", COMPANY_NAME, MODEL)

        @sm.on_incoming_call
        async def on_call(noti: IncomingCallNotification) -> None:
            session = await sm.open_session(
                noti.session_id or new_session_id(),
                noti.subscriber_id,
            )
            call = await session.process_call(noti)
            try:
                await handle_call(call)
            except Exception:
                logger.exception("Human-in-the-loop handler failed for call %s", call.id)

        await sm.run_forever()


if __name__ == "__main__":
    asyncio.run(main())
