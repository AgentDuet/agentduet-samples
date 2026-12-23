"""
Outbound Remittance Notification Agent — Omni Bank + AgentDuet + Gemini Live.

An automated outbound voice compliance agent acting on behalf of Omni Bank to notify
remote employees and contractors of incoming foreign remittances ($4,250.00 USD),
prompting them to log in to portal.omnibank.com, declare regulatory Purpose Codes
(e.g. P0802 Software Consultancy), upload supporting invoices, and cleanly disconnect.

Latency Optimizations:
- Pre-connects to Gemini Live during outbound dialing to eliminate connection latency on answer
- Non-blocking binary audio streaming with instant interruption flushing
- Short, punchy conversational turns
- Waits for the closing turn and audio playback, with bounded shutdown timeouts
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
    BANK_NAME,
    CONFIRM_NOTIFICATION_TOOL,
    END_CALL_TOOL,
    PORTAL_URL,
    REMITTANCE_AMOUNT,
    REMITTANCE_REF,
    SENDER_NAME,
    build_system_instruction,
)
from tools import (
    RemittanceNotificationRecord,
    handle_confirm_notification_tool,
    log_outbound_disposition,
    save_remittance_record,
)

HERE = Path(__file__).resolve().parent
load_dotenv(HERE / ".env")
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("remittance_notification")

SAMPLE_RATE = 24000  # Matches Gemini output; do not relabel PCM at another rate.
MODEL = os.getenv("GEMINI_MODEL", "models/gemini-3.1-flash-live-preview")
VOICE_NAME = os.getenv("GEMINI_VOICE", "Zephyr")


class GeminiLiveRemittanceBridge(GeminiBridge):
    """Ultra-responsive conversational audio bridge for Omni Bank Remittance Notifications."""

    def __init__(
        self,
        call: Call,
        live: AsyncSession,
        remittance_id: str,
        recipient_phone: str,
        amount_display: str,
        sender_name: str,
    ) -> None:
        super().__init__()
        self._call = call
        self._live = live
        self._remittance_id = remittance_id
        self._recipient_phone = recipient_phone
        self._amount_display = amount_display
        self._sender_name = sender_name
        self._terminated = False
        self._end_call = False
        self._tasks: list[asyncio.Task] = []
        self._start_time = asyncio.get_running_loop().time()
        self._record_saved = False
        self.record: Optional[RemittanceNotificationRecord] = None
        self._tool_results: dict[str, dict[str, Any]] = {}

    async def run(self) -> RemittanceNotificationRecord:
        primary_error: BaseException | None = None
        try:
            self._call.on_hangup(self._on_hangup)

            recipient_party = self._call.callee or self._call.caller

            # Trigger immediate opening notice
            await self._live.send_realtime_input(
                text=(
                    f"The phone call is connected. Greet the recipient warmly: "
                    f"'Hi there! I'm calling from {BANK_NAME}'s remittance processing team regarding your incoming foreign remittance of {self._amount_display} from {self._sender_name}. "
                    f"Do you have a quick moment?'"
                )
            )

            to_model = asyncio.create_task(self._to_model(recipient_party))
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
                self.record = RemittanceNotificationRecord(
                    remittance_id=self._remittance_id,
                    recipient_phone=self._recipient_phone,
                    amount_display=self._amount_display,
                    sender_name=self._sender_name,
                    call_status="FAILED" if failed else "INCOMPLETE",
                    disposition=("BRIDGE_ERROR" if failed else
                                 "AGENT_ENDED" if self._closing.is_set() else "CALL_ENDED"),
                    call_duration_seconds=round(asyncio.get_running_loop().time() - self._start_time, 2),
                )
                try:
                    save_remittance_record(self.record)
                except OSError:
                    if primary_error is None:
                        raise
                    logger.error("Failed to persist fallback remittance record after error")

        return self.record

    async def _to_model(self, party: Any) -> None:
        """Stream recipient microphone audio directly to Gemini Live."""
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
        """Receive synthesized audio and handle tool calls from Gemini Live."""
        try:
            while not self._terminated:
                async for response in self._live.receive():
                    self._observe_response(response)
                    sc = response.server_content
                    if sc and sc.interrupted:
                        logger.debug("Recipient spoke; clearing audio buffer immediately")
                        await self._call.clear_send_audio_buffer()
                        break

                    if sc and sc.model_turn:
                        for part in sc.model_turn.parts or []:
                            if part.inline_data and part.inline_data.data:
                                try:
                                    await self._send_audio(part.inline_data.data)
                                except BufferFullError:
                                    logger.warning("Buffer full - dropping audio chunk")
                                except CallClosedError:
                                    return

                    # Handle Tool Calls
                    if response.tool_call:
                        responses = []
                        for fc in response.tool_call.function_calls:
                            args = dict(fc.args or {})

                            if fc.name == "confirm_notification_delivered":
                                logger.info("⚡ [TOOL CALL] confirm_notification_delivered(%s)", args)
                                duration = (
                                    asyncio.get_running_loop().time() - self._start_time
                                )
                                if fc.id and fc.id in self._tool_results:
                                    tool_result = self._tool_results[fc.id]
                                else:
                                    tool_result, record = handle_confirm_notification_tool(
                                        remittance_id=self._remittance_id,
                                        recipient_phone=self._recipient_phone,
                                        amount_display=self._amount_display,
                                        sender_name=self._sender_name,
                                        args=args,
                                        duration_seconds=duration,
                                    )
                                    if record is not None:
                                        self.record = record
                                        if fc.id:
                                            self._tool_results[fc.id] = tool_result
                                        self._record_saved = True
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


async def dial_recipient_remittance_notice(
    sm: SessionManager,
    subscriber: str,
    recipient_phone: str,
    remittance_id: str = REMITTANCE_REF,
    amount_display: str = REMITTANCE_AMOUNT,
    sender_name: str = SENDER_NAME,
) -> RemittanceNotificationRecord:
    """Place an outbound remittance call with pre-connected Gemini Live session for instant pickup."""
    logger.info(
        "Preparing remittance notification call (%s - %s) to recipient %s (originating: %s)...",
        remittance_id,
        amount_display,
        recipient_phone,
        subscriber,
    )

    session = await sm.open_session(new_session_id(), subscriber)
    call = await session.make_call(Address.telco(recipient_phone))
    async with managed_call(call, disconnect=True):

        config = types.LiveConnectConfig(
            response_modalities=[types.Modality.AUDIO],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=VOICE_NAME)
                )
            ),
            system_instruction=build_system_instruction(
                remittance_id=remittance_id,
                amount_display=amount_display,
                sender_name=sender_name,
            ),
            tools=[
                types.Tool(
                    function_declarations=[
                        CONFIRM_NOTIFICATION_TOOL,
                        END_CALL_TOOL,
                    ]
                )
            ],
        )

        # Connect to Gemini Live before dialing so a failed handshake never rings the recipient
        async with connect_live(model=MODEL, config=config) as live:
            logger.info("⚡ Pre-connected Gemini Live session. Initiating call dial...")
            dial_result = await call.dial(ring_time_seconds=25)

            if dial_result:
                logger.info("✅ Recipient answered call %s. Instantly starting voice bridge...", call.id)
                bridge = GeminiLiveRemittanceBridge(
                    call=call,
                    live=live,
                    remittance_id=remittance_id,
                    recipient_phone=recipient_phone,
                    amount_display=amount_display,
                    sender_name=sender_name,
                )
                return await bridge.run()
            else:
                disposition = dial_result.error_code or "UNKNOWN_DIAL_FAILURE"
                logger.warning(
                    "Outbound call for Remittance %s did not connect (Outcome: %s).",
                    remittance_id,
                    disposition,
                )
                if disposition == "CALLER_ID_NOT_ALLOWED":
                    logger.error("AGENTDUET_SUBSCRIBER must be authorized for this account/connector; fix configuration before retrying.")
                record = log_outbound_disposition(
                    remittance_id=remittance_id,
                    recipient_phone=recipient_phone,
                    amount_display=amount_display,
                    sender_name=sender_name,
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
        logger.error("Set AGENTDUET_SUBSCRIBER (originating line) and DESTINATION_NUMBER (recipient).")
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
        logger.info("Omni Bank Foreign Remittance Outbound Compliance Agent online.")
        record = await dial_recipient_remittance_notice(
            sm=sm,
            subscriber=subscriber,
            recipient_phone=destination,
            remittance_id="REM-98214-USD",
            amount_display="$4,250.00 USD",
            sender_name="Acme Global Corp",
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
        logger.info("Remittance notification agent shutting down.")
