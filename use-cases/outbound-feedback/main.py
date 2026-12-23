"""
Feedback Collection with Outbound Calls — AgentDuet + Gemini Live.

An automated, ultra-low-latency voice feedback agent calls passengers after
a bus trip from New York City to Washington, D.C.:
1. Comfort rating (1-5)
2. Punctuality (Did the bus depart and arrive on time?)
3. Driver & Cleanliness satisfaction
4. Closing: "Thank you for your feedback. Have a safe day!"
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from pathlib import Path
from typing import Any, Optional

from gemini_runtime import GeminiBridge, connect_live, managed_call

from dotenv import load_dotenv
from google.genai import errors as genai_errors
from google.genai import types
from google.genai.live import AsyncSession

from agentduet import (
    BufferFullError,
    Call,
    CallAudioConfig,
    CallClosedError,
    SessionManager,
    SessionManagerConfig,
)

from agentduet import Address, new_session_id

from prompts import (
    DESTINATION_CITY,
    END_CALL_TOOL,
    ORIGIN_CITY,
    RECORD_FEEDBACK_TOOL,
    SYSTEM_INSTRUCTION,
)
from tools import (
    TripFeedbackRecord,
    handle_record_feedback_tool,
    log_outbound_disposition,
    save_feedback_record,
)

HERE = Path(__file__).resolve().parent
load_dotenv(HERE / ".env")
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("outbound_feedback")

SAMPLE_RATE = 24000  # Matches Gemini output; do not relabel PCM at another rate.
MODEL = os.getenv("GEMINI_MODEL", "models/gemini-3.1-flash-live-preview")
VOICE_NAME = os.getenv("GEMINI_VOICE", "Zephyr")


class GeminiLiveFeedbackBridge(GeminiBridge):
    """Ultra-responsive full-duplex conversational audio bridge for Gemini Live."""

    def __init__(
        self,
        call: Call,
        live: AsyncSession,
        trip_id: str,
        passenger_phone: str,
    ) -> None:
        super().__init__()
        self._call = call
        self._live = live
        self._trip_id = trip_id
        self._passenger_phone = passenger_phone
        self._terminated = False
        self._end_call = False
        self._tasks: list[asyncio.Task] = []
        self._start_time = asyncio.get_running_loop().time()
        self._feedback_saved = False
        self.record: Optional[TripFeedbackRecord] = None
        self._tool_results: dict[str, dict[str, Any]] = {}

    async def run(self) -> TripFeedbackRecord:
        primary_error: BaseException | None = None
        try:
            self._call.on_hangup(self._on_hangup)

            passenger_party = self._call.callee or self._call.caller

            # Send initial realtime greeting trigger
            await self._live.send_realtime_input(
                text=(
                    f"The phone call is connected. Greet the passenger naturally: "
                    f"'Hi there! I'm calling from TransitExpress's virtual support team about your bus ride from {ORIGIN_CITY} to {DESTINATION_CITY}. "
                    f"Do you mind if I ask you a couple of quick questions?'"
                )
            )

            to_model = asyncio.create_task(self._to_model(passenger_party))
            from_model = asyncio.create_task(self._from_model())
            self._tasks = [to_model, from_model]

            await self._run_tasks([to_model, from_model])
        except BaseException as exc:
            primary_error = exc
            raise
        finally:
            # Save an incomplete/failed outcome once, including setup and stream failures.
            if self.record is None:
                failed = primary_error is not None and not isinstance(primary_error, asyncio.CancelledError)
                self.record = TripFeedbackRecord(
                    trip_id=self._trip_id,
                    passenger_phone=self._passenger_phone,
                    origin=ORIGIN_CITY,
                    destination=DESTINATION_CITY,
                    call_status="FAILED" if failed else "INCOMPLETE",
                    disposition=("BRIDGE_ERROR" if failed else
                                 "AGENT_ENDED" if self._closing.is_set() else "CALL_ENDED"),
                    call_duration_seconds=round(asyncio.get_running_loop().time() - self._start_time, 2),
                )
                try:
                    save_feedback_record(self.record)
                except OSError:
                    if primary_error is None:
                        raise
                    logger.error("Failed to persist fallback feedback record after error")
        return self.record

    async def _to_model(self, party: Any) -> None:
        """Stream passenger microphone audio to Gemini Live."""
        try:
            async for chunk in party.audio_stream():
                if self._terminated:
                    break
                await self._live.send_realtime_input(
                    audio=types.Blob(
                        data=chunk,
                        mime_type=f"audio/pcm;rate={SAMPLE_RATE}",
                    )
                )
        except CallClosedError:
            await self._on_hangup(None)
        except Exception:
            if not self._terminated:
                raise

    async def _from_model(self) -> None:
        """Receive synthesized audio and tool calls from Gemini Live."""
        try:
            while not self._terminated:
                async for response in self._live.receive():
                    self._observe_response(response)
                    sc = response.server_content
                    if sc and sc.interrupted:
                        logger.debug("Passenger spoke; clearing audio buffer immediately")
                        await self._call.clear_send_audio_buffer()
                        break

                    if sc and sc.model_turn:
                        for part in sc.model_turn.parts or []:
                            if part.inline_data and part.inline_data.data:
                                try:
                                    await self._send_audio(part.inline_data.data)
                                except BufferFullError:
                                    logger.warning("Buffer full - dropping chunk")
                                except CallClosedError:
                                    return

                    # Handle Tool Calls
                    if response.tool_call:
                        responses = []
                        for fc in response.tool_call.function_calls:
                            args = dict(fc.args or {})
                            if fc.name == "record_feedback":
                                logger.info("⚡ [TOOL CALL] record_feedback(%s)", args)
                                duration = (
                                    asyncio.get_running_loop().time() - self._start_time
                                )
                                if fc.id and fc.id in self._tool_results:
                                    tool_result = self._tool_results[fc.id]
                                else:
                                    tool_result, record = handle_record_feedback_tool(
                                        trip_id=self._trip_id,
                                        passenger_phone=self._passenger_phone,
                                        args=args,
                                        duration_seconds=duration,
                                    )
                                    if record is not None:
                                        self.record = record
                                        if fc.id:
                                            self._tool_results[fc.id] = tool_result
                                        self._feedback_saved = True
                                responses.append(
                                    types.FunctionResponse(
                                        id=fc.id,
                                        name=fc.name,
                                        response=tool_result,
                                    )
                                )

                            elif fc.name == "end_call":
                                logger.info("⚡ [TOOL CALL] end_call triggered by agent.")
                                self._end_call = True
                                responses.append(
                                    types.FunctionResponse(
                                        id=fc.id,
                                        name=fc.name,
                                        response={"ok": True},
                                    )
                                )

                        if responses:
                            await self._live.send_tool_response(
                                function_responses=responses
                            )

                        if self._end_call:
                            self._request_end_call(disconnect=True)
        except CallClosedError:
            await self._on_hangup(None)
        except genai_errors.APIError as e:
            if not self._terminated:
                raise
        except Exception:
            if not self._terminated:
                raise


async def conduct_outbound_feedback(
    call: Call,
    trip_id: str,
    passenger_phone: str,
) -> None:
    """Connect to Gemini Live and conduct interactive passenger feedback survey."""
    async with managed_call(call, disconnect=True):
        config = types.LiveConnectConfig(
            response_modalities=[types.Modality.AUDIO],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=VOICE_NAME)
                )
            ),
            system_instruction=SYSTEM_INSTRUCTION,
            tools=[
                types.Tool(
                    function_declarations=[RECORD_FEEDBACK_TOOL, END_CALL_TOOL]
                )
            ],
        )

        async with connect_live(model=MODEL, config=config) as live:
            logger.info(
                "Connected to Gemini Live session. Running feedback survey for Trip %s (%s -> %s)...",
                trip_id,
                ORIGIN_CITY,
                DESTINATION_CITY,
            )
            bridge = GeminiLiveFeedbackBridge(
                call=call,
                live=live,
                trip_id=trip_id,
                passenger_phone=passenger_phone,
            )
            await bridge.run()


async def dial_passenger_for_feedback(
    sm: SessionManager,
    subscriber: str,
    passenger_phone: str,
    trip_id: str = "NYC-DC-EXP",
) -> TripFeedbackRecord:
    """Place an outbound feedback call and handle both answered and unanswered outcomes cleanly."""
    masked_phone = f"***-{passenger_phone[-4:]}" if len(passenger_phone) >= 4 else "****"
    logger.info(
        "Preparing outbound feedback call for Trip %s (%s -> %s) to passenger %s (originating: %s)...",
        trip_id,
        ORIGIN_CITY,
        DESTINATION_CITY,
        masked_phone,
        subscriber,
    )

    session = await sm.open_session(new_session_id(), subscriber)
    call = await session.make_call(Address.telco(passenger_phone))
    async with managed_call(call, disconnect=True):
        config = types.LiveConnectConfig(
            response_modalities=[types.Modality.AUDIO],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=VOICE_NAME)
                )
            ),
            system_instruction=SYSTEM_INSTRUCTION,
            tools=[
                types.Tool(
                    function_declarations=[RECORD_FEEDBACK_TOOL, END_CALL_TOOL]
                )
            ],
        )

        async with connect_live(model=MODEL, config=config) as live:
            logger.info("⚡ Pre-connected Gemini Live session. Initiating call dial...")
            dial_result = await call.dial(ring_time_seconds=25)

            if dial_result:
                logger.info("✅ Passenger answered call %s. Instantly starting voice bridge...", call.id)
                bridge = GeminiLiveFeedbackBridge(
                    call=call,
                    live=live,
                    trip_id=trip_id,
                    passenger_phone=passenger_phone,
                )
                return await bridge.run()
            else:
                disposition = dial_result.error_code or "UNKNOWN_DIAL_FAILURE"
                logger.warning(
                    "Outbound call for Trip %s did not connect (Outcome: %s).",
                    trip_id,
                    disposition,
                )
                if disposition == "CALLER_ID_NOT_ALLOWED":
                    logger.error("AGENTDUET_SUBSCRIBER must be authorized for this account/connector; fix configuration before retrying.")
                record = log_outbound_disposition(
                    trip_id=trip_id,
                    passenger_phone=passenger_phone,
                    disposition_code=disposition,
                )
                return record


async def main() -> None:
    api_key = os.getenv("AGENTDUET_API_KEY")
    connector_uuid = os.getenv("AGENTDUET_CONNECTOR_UUID")
    subscriber = os.getenv("AGENTDUET_SUBSCRIBER")
    destination = os.getenv("DESTINATION_NUMBER")

    if not api_key or not connector_uuid:
        logger.error("AGENTDUET_API_KEY and AGENTDUET_CONNECTOR_UUID must be set.")
        return

    if not subscriber or not destination:
        logger.error("Set AGENTDUET_SUBSCRIBER (originating line) and DESTINATION_NUMBER (passenger).")
        return

    if not os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
        logger.error("GEMINI_API_KEY must be set to run Gemini Live.")
        return

    config = SessionManagerConfig.create(
        api_key=api_key,
        connector_uuid=connector_uuid,
        call_audio=CallAudioConfig(
            sample_rate=SAMPLE_RATE,
            buffer_size=1024 * 1024,
        ),
    )

    async with SessionManager(config) as sm:
        logger.info("TransitExpress outbound feedback agent online.")
        record = await dial_passenger_for_feedback(
            sm=sm,
            subscriber=subscriber,
            passenger_phone=destination,
            trip_id="NYC-DC-EXP",
        )
        logger.info("Outbound job finished: status=%s, disposition=%s", record.call_status, record.disposition)
        if record.call_status in {"FAILED", "REJECTED"}:
            raise SystemExit(1)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as exc:
        logger.error("Outbound job failed (%s); check the connection and call configuration", type(exc).__name__)
        raise SystemExit(1) from None
    except KeyboardInterrupt:
        logger.info("Outbound feedback agent shutting down.")
