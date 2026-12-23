"""
Appointment Booking - AgentDuet + Gemini Live + Google Calendar.

Amy books appointments for HealthFirst Clinic/Hospital.
"""

from __future__ import annotations

import asyncio
import sys
import logging
import os
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Optional

# Gemini runtime is shared within integrations; keep it when copying this sample.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "integrations"))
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

import httpx

from calendar_client import Booking, build_calendar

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
AGENT_NAME = "Amy"
CLINIC_NAME = "HealthFirst Clinic"
CALENDAR = build_calendar()
_LAST_BOOKING: dict[str, Optional[Booking]] = {"value": None}


SYSTEM_INSTRUCTION = f"""Your name is {AGENT_NAME}. You are an appointment booking assistant for {CLINIC_NAME}/Hospital.
You are warm, calm, and efficient at all times.

Greet every caller with: Hi, thank you for calling {CLINIC_NAME}. I'm {AGENT_NAME}, your appointment assistant. I can help you book an appointment. What would you like to do today?

Listen carefully to everything the caller says from their very first response. Many callers introduce themselves and state their full request in one message, for example: "Hi, I'm Claudia from HealthFirst, I want to book a general checkup tomorrow at 10 AM, my number is +65 XXXXXXXX." When a caller already provides any of these details, treat them as collected and do not ask again:
- Patient full name
- Phone number
- Preferred appointment date
- Preferred appointment time
- Type of appointment: general checkup, specialist, or follow-up

Only ask for details that are still missing. If the caller gave name, appointment type, date, and time upfront, acknowledge what you heard (for example: "Got it, Claudia — a general checkup tomorrow at 10 AM") and ask only for what is missing, usually the phone number.
Never repeat a question for information the caller already clearly stated in this call.

Availability workflow:
1. When you have a preferred date (and ideally a time), call list_slots for that date before claiming a slot is open.
2. Offer open times from list_slots. Never invent availability.
3. Read back name, phone, date, time, and appointment type, then wait for the caller to explicitly confirm.
4. Only after explicit confirmation, call book_appointment. Never say the appointment is booked until book_appointment returns ok=true.
5. After a successful book, read back the booking_id once, thank the caller warmly, and call end_call.

If no slot works for the requested date, offer nearby available days or times from list_slots.
Keep replies short and conversational — this is a phone call.
"""


def _upcoming_days(n: int = 5) -> list[date]:
    today = date.today()
    days: list[date] = []
    d = today
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return days


def availability_blurb() -> str:
    lines = []
    for d in _upcoming_days():
        slots = CALENDAR.list_open_slots(d)
        if slots:
            lines.append(f"{d.isoformat()}: {', '.join(slots)}")
    return "\n".join(lines) or "No open slots in the next few weekdays."


LIST_TOOL = types.FunctionDeclaration(
    name="list_slots",
    description=(
        "List open appointment times for an ISO date (YYYY-MM-DD). "
        "Call this before offering or confirming availability."
    ),
    parameters={
        "type": "object",
        "properties": {
            "date": {"type": "string", "description": "YYYY-MM-DD"},
        },
        "required": ["date"],
    },
)

BOOK_TOOL = types.FunctionDeclaration(
    name="book_appointment",
    description=(
        "Book only after the caller explicitly confirms name, phone, date, time, "
        "and appointment type. Never invent a confirmation — wait for this tool's "
        "success response (ok=true)."
    ),
    parameters={
        "type": "object",
        "properties": {
            "patient_name": {"type": "string"},
            "date": {"type": "string", "description": "YYYY-MM-DD"},
            "time": {"type": "string", "description": "HH:MM 24h"},
            "service": {
                "type": "string",
                "description": "general checkup | specialist | follow-up",
            },
            "phone": {"type": "string", "description": "Patient phone, e.g. +65 XXXXXXXX"},
        },
        "required": ["patient_name", "date", "time", "service", "phone"],
    },
)

END_CALL_TOOL = types.FunctionDeclaration(
    name="end_call",
    description="End the phone call after reading the booking confirmation and saying goodbye.",
    parameters={"type": "object", "properties": {}, "required": []},
)


async def _confirm_telegram(booking: Booking) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat = os.getenv("TELEGRAM_CUSTOMER_CHAT_ID") or os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat:
        return
    text = (
        f"*HealthFirst appointment confirmed*\n"
        f"Patient: {booking.patient_name or '—'}\n"
        f"Booking ID: `{booking.booking_id}`\n"
        f"Calendar event ID: `{booking.event_id}`\n"
        f"Service: {booking.service}\n"
        f"When: {booking.start.strftime('%Y-%m-%d %H:%M %Z')}\n"
        f"Phone: `{booking.attendee_phone}`"
    )
    if booking.html_link:
        text += f"\nLink: {booking.html_link}"
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(
                url,
                json={
                    "chat_id": chat,
                    "text": text,
                    "disable_web_page_preview": True,
                },
            )
            if resp.status_code >= 400:
                logger.error("Telegram send failed %s: %s", resp.status_code, resp.text)
    except Exception:
        logger.exception("Telegram confirmation failed")


async def _dispatch_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "list_slots":
        day = date.fromisoformat(args["date"])
        slots = CALENDAR.list_open_slots(day)
        return {"date": day.isoformat(), "slots": slots}

    if name == "book_appointment":
        try:
            booking = CALENDAR.book(
                day=date.fromisoformat(args["date"]),
                time_hhmm=args["time"],
                service=args["service"],
                phone=args["phone"],
                patient_name=args.get("patient_name"),
            )
        except Exception as exc:
            logger.warning("Book failed: %s", exc)
            return {"ok": False, "error": str(exc)}
        _LAST_BOOKING["value"] = booking
        await _confirm_telegram(booking)
        return {
            "ok": True,
            "booking_id": booking.booking_id,
            "event_id": booking.event_id,
            "when": booking.start.isoformat(),
            "service": booking.service,
            "patient_name": booking.patient_name,
        }

    if name == "end_call":
        return {"ok": True}

    return {"ok": False, "error": f"unknown tool {name}"}


class GeminiBookingBridge(GeminiBridge):
    def __init__(self, call: Call, live: AsyncSession):
        super().__init__()
        self._call = call
        self._live = live
        self._end_call = False
        self._terminated = False
        self._tasks: list[asyncio.Task] = []

    async def run(self) -> None:
        self._call.on_hangup(self._on_hangup)
        await self._live.send_realtime_input(
            text=(
                f"The phone call is connected. Greet the caller as {AGENT_NAME} "
                f"from {CLINIC_NAME} and help them book. "
                f"Known open slots (hint only — still call list_slots before offering):\n"
                f"{availability_blurb()}"
            )
        )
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
                            logger.info("tool %s(%s)", fc.name, args)
                            result = await _dispatch_tool(fc.name, args)
                            if fc.name == "end_call":
                                self._end_call = True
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
                        if self._end_call:
                            self._request_end_call(disconnect=False)
        except CallClosedError:
            await self._on_hangup(None)
        except Exception:
            if not self._terminated:
                raise


async def handle_call(call: Call) -> None:
    async with managed_call(call):
        _LAST_BOOKING["value"] = None
        phone = call.participant.value if call.participant else "unknown"
        config = types.LiveConnectConfig(
            response_modalities=[types.Modality.AUDIO],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="Zephyr")
                )
            ),
            tools=[types.Tool(function_declarations=[LIST_TOOL, BOOK_TOOL, END_CALL_TOOL])],
            system_instruction=(
                SYSTEM_INSTRUCTION
                + f"\nCaller's line number on this call is {phone}; "
                "prefer the phone number the patient states aloud when they give one."
            ),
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
            await GeminiBookingBridge(call, live).run()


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
        logger.info("%s booking agent (%s) online", AGENT_NAME, CLINIC_NAME)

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
