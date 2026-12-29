"""Isolated dual-track Gemini Live S2S monitor with on-demand manager barge-in."""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

from google.genai import errors as genai_errors
from google.genai import types
from google.genai.live import AsyncSession
from websockets import ConnectionClosed

from agentduet import Call, CallClosedError, CallParty

from gemini_runtime import GeminiBridge, connect_live, managed_call
from hub import InterventionHub, SAMPLE_RATE, mask_phone

logger = logging.getLogger("human_manager_intervention.monitor")

MODEL = os.getenv("GEMINI_LIVE_MODEL", "models/gemini-3.1-flash-live-preview")
RING_TIME_SECONDS = int(os.getenv("RING_TIME_SECONDS", "30"))


def build_transcription_config(speaker: str) -> types.LiveConnectConfig:
    return types.LiveConnectConfig(
        # Native-audio Live models reject TEXT here; input transcription is
        # independent of the generated AUDIO response, which we discard.
        response_modalities=[types.Modality.AUDIO],
        input_audio_transcription=types.AudioTranscriptionConfig(),
        system_instruction=(
            f"You are a passive transcription sink receiving only the {speaker}'s "
            "isolated phone audio track. Never speak or reply."
        ),
    )


class IsolatedTrackTranscriber:
    """Streams one party's isolated 24 kHz PCM to Gemini Live and the intervention hub."""

    def __init__(
        self,
        *,
        call_id: str,
        party: CallParty,
        speaker: str,
        live: AsyncSession,
        hub: InterventionHub,
        terminated: asyncio.Event,
    ) -> None:
        self._call_id = call_id
        self._party = party
        self._speaker = speaker
        self._live = live
        self._hub = hub
        self._terminated = terminated

    async def stream_to_model(self) -> None:
        try:
            async for chunk in self._party.audio_stream():
                if self._terminated.is_set():
                    break
                self._hub.push_audio(self._call_id, self._speaker, chunk)
                await self._live.send_realtime_input(
                    audio=types.Blob(
                        data=chunk,
                        mime_type=f"audio/pcm;rate={SAMPLE_RATE}",
                    )
                )
        except CallClosedError:
            self._terminated.set()
            raise
        except ConnectionClosed:
            if not self._terminated.is_set():
                raise
        except Exception:
            if not self._terminated.is_set():
                raise

    async def receive_transcripts(self) -> None:
        """Read input_transcription only; Gemini never injects audio into the call."""
        try:
            while not self._terminated.is_set():
                received_any = False
                async for response in self._live.receive():
                    received_any = True
                    if self._terminated.is_set():
                        break
                    sc = response.server_content
                    if sc is None:
                        continue
                    transcription = getattr(sc, "input_transcription", None)
                    if transcription is not None:
                        text = getattr(transcription, "text", None) or ""
                        finished = bool(getattr(transcription, "finished", False))
                        if text or finished:
                            self._hub.emit_transcript_fragment(
                                self._call_id,
                                self._speaker,
                                text,
                                finished=finished,
                            )
                    if getattr(sc, "turn_complete", False):
                        self._hub.finalize_transcript(self._call_id, self._speaker)
                if not received_any and not self._terminated.is_set():
                    raise RuntimeError("Gemini Live receive ended without a response")
        except genai_errors.APIError:
            if not self._terminated.is_set():
                raise
        except ConnectionClosed:
            if not self._terminated.is_set():
                raise
        except CallClosedError:
            self._terminated.set()
            raise
        except Exception:
            if not self._terminated.is_set():
                raise


class ManagerInterventionBridge(GeminiBridge):
    """Supervises isolated dual-track transcription while the hub manages live barge-in."""

    def __init__(
        self,
        *,
        call: Call,
        caller_live: AsyncSession,
        callee_live: AsyncSession,
        hub: InterventionHub,
    ) -> None:
        super().__init__()
        self._call = call
        self._caller_live = caller_live
        self._callee_live = callee_live
        self._hub = hub

    async def run(self) -> None:
        self._call.on_hangup(self._on_hangup)
        tasks: list[asyncio.Task[Any]] = []
        if self._call.caller is not None:
            caller_tx = IsolatedTrackTranscriber(
                call_id=self._call.id,
                party=self._call.caller,
                speaker="caller",
                live=self._caller_live,
                hub=self._hub,
                terminated=self._hangup,
            )
            tasks.append(asyncio.create_task(caller_tx.stream_to_model()))
            tasks.append(asyncio.create_task(caller_tx.receive_transcripts()))

        if self._call.callee is not None:
            callee_tx = IsolatedTrackTranscriber(
                call_id=self._call.id,
                party=self._call.callee,
                speaker="callee",
                live=self._callee_live,
                hub=self._hub,
                terminated=self._hangup,
            )
            tasks.append(asyncio.create_task(callee_tx.stream_to_model()))
            tasks.append(asyncio.create_task(callee_tx.receive_transcripts()))

        if not tasks:
            return
        await self._run_tasks(tasks)


async def monitor_call(
    call: Call,
    hub: InterventionHub,
    *,
    model: str = MODEL,
    ring_time_seconds: int = RING_TIME_SECONDS,
) -> None:
    """Connect the call, enter silent SPY mode, and enable on-demand manager BARGE."""
    # disconnect=False ensures releasing the monitor never drops the live human call.
    async with managed_call(call, disconnect=False):
        connect_res = await call.connect(ring_time_seconds=ring_time_seconds)
        if not connect_res:
            if connect_res.error_code == "CALL_UNANSWERED":
                logger.info("Call %s unanswered by destination", call.id)
            else:
                logger.error(
                    "Connect failed for call %s: %s (%s)",
                    call.id,
                    connect_res.error_message,
                    connect_res.error_code,
                )
            return

        spy_res = await call.spy()
        if not spy_res:
            logger.error(
                "Spy mode failed for call %s: %s (%s)",
                call.id,
                spy_res.error_message,
                spy_res.error_code,
            )
            return

        caller_val = call.caller.value if call.caller else None
        callee_val = call.callee.value if call.callee else getattr(call, "subscriber_id", None)
        hub.start_call(
            call.id,
            caller=caller_val,
            callee=callee_val,
            controller=call,
        )
        logger.info(
            "Manager intervention monitor active in SPY mode: call=%s caller=%s callee=%s",
            call.id,
            mask_phone(caller_val),
            mask_phone(callee_val),
        )
        try:
            async with (
                connect_live(model=model, config=build_transcription_config("caller")) as caller_live,
                connect_live(model=model, config=build_transcription_config("callee")) as callee_live,
            ):
                bridge = ManagerInterventionBridge(
                    call=call,
                    caller_live=caller_live,
                    callee_live=callee_live,
                    hub=hub,
                )
                await bridge.run()
        finally:
            hub.end_call(call.id)
            await hub.flush_writes()
