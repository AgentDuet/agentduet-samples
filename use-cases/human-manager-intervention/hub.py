"""State hub, barge/spy controller, and full-duplex 24 kHz PCM router for manager intervention."""

from __future__ import annotations

import array
import asyncio
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
import sys
import time
from typing import Any, Protocol

from agentduet import BufferFullError, CallClosedError

from escalation import EscalationSignal, detect_escalation

logger = logging.getLogger("human_manager_intervention.hub")

SAMPLE_RATE = 24000
SAMPLE_WIDTH = 2
MIX_FRAME_MS = 40
MIX_FRAME_BYTES = (SAMPLE_RATE * MIX_FRAME_MS // 1000) * SAMPLE_WIDTH  # 1920 bytes
JITTER_WINDOW_SECONDS = 0.2
VALID_TRACKS = frozenset({"mix", "caller", "callee"})
DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_INTERVENTIONS_PATH = DATA_DIR / "interventions.jsonl"
DEFAULT_TRANSCRIPTS_DIR = DATA_DIR / "transcripts"
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _append_line(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)


def mask_phone(value: str | None) -> str:
    """Mask phone numbers so dashboards and audit logs never store raw PII."""
    if not value:
        return "unknown"
    text = str(value).strip()
    if len(text) <= 4:
        return "****"
    return f"***-{text[-4:]}"


def mix_pcm_s16le(track_a: bytes, track_b: bytes) -> bytes:
    """Mix two 24 kHz mono signed 16-bit little-endian PCM tracks with int16 clamping."""
    len_a = len(track_a) - (len(track_a) % SAMPLE_WIDTH)
    len_b = len(track_b) - (len(track_b) % SAMPLE_WIDTH)
    if len_a == 0 and len_b == 0:
        return b""
    if len_a == 0:
        return track_b[:len_b]
    if len_b == 0:
        return track_a[:len_a]

    max_len = max(len_a, len_b)
    buf_a = track_a[:len_a] + (b"\x00" * (max_len - len_a))
    buf_b = track_b[:len_b] + (b"\x00" * (max_len - len_b))

    samples_a = array.array("h")
    samples_b = array.array("h")
    samples_a.frombytes(buf_a)
    samples_b.frombytes(buf_b)
    if sys.byteorder != "little":
        samples_a.byteswap()
        samples_b.byteswap()

    mixed = array.array(
        "h",
        (
            32767 if (s := a + b) > 32767 else (-32768 if s < -32768 else s)
            for a, b in zip(samples_a, samples_b, strict=True)
        ),
    )
    if sys.byteorder != "little":
        mixed.byteswap()
    return mixed.tobytes()


class CallControlTarget(Protocol):
    async def barge(self) -> Any: ...
    async def spy(self) -> Any: ...
    async def send_audio(self, data: bytes) -> None: ...
    async def clear_send_audio_buffer(self) -> Any: ...


@dataclass
class TranscriptEntry:
    turn_id: str
    call_id: str
    speaker: str  # "caller" | "callee"
    text: str
    timestamp: str
    final: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ManagedCallState:
    call_id: str
    caller: str
    callee: str
    started_at: str
    status: str = "live"  # "live" | "ended"
    mode: str = "spy"  # "spy" | "barge"
    ended_at: str | None = None
    active_manager: str | None = None
    barge_started_monotonic: float | None = None
    escalation: EscalationSignal | None = None
    sample_rate: int = SAMPLE_RATE
    transcripts: list[TranscriptEntry] = field(default_factory=list)
    _caller_buf: bytearray = field(default_factory=bytearray, repr=False)
    _callee_buf: bytearray = field(default_factory=bytearray, repr=False)
    _caller_partial: bytes = field(default=b"", repr=False)
    _callee_partial: bytes = field(default=b"", repr=False)
    _caller_late: int = field(default=0, repr=False)
    _callee_late: int = field(default=0, repr=False)
    _caller_seen: float | None = field(default=None, repr=False)
    _callee_seen: float | None = field(default=None, repr=False)
    _pending: dict[str, TranscriptEntry] = field(default_factory=dict, repr=False)
    _turn_seq: int = field(default=0, repr=False)
    _mode_lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)

    def summary(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "caller": self.caller,
            "callee": self.callee,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "status": self.status,
            "mode": self.mode,
            "active_manager": self.active_manager,
            "escalation": self.escalation.to_dict() if self.escalation else None,
            "sample_rate": self.sample_rate,
            "transcript_count": len(self.transcripts),
        }

    def detail(self) -> dict[str, Any]:
        payload = self.summary()
        payload["transcripts"] = [t.to_dict() for t in self.transcripts]
        payload["pending"] = [t.to_dict() for t in self._pending.values()]
        return payload


def _push_drop_oldest(queue: asyncio.Queue[Any], item: Any) -> None:
    if queue.full():
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:
            pass
    try:
        queue.put_nowait(item)
    except asyncio.QueueFull:
        pass


class InterventionHub:
    """Coordinates live monitoring, escalation alerts, and manager barge-in audio."""

    def __init__(
        self,
        *,
        max_calls: int = 50,
        interventions_path: Path | None = DEFAULT_INTERVENTIONS_PATH,
        transcripts_dir: Path | None = DEFAULT_TRANSCRIPTS_DIR,
        event_queue_size: int = 256,
        audio_queue_size: int = 64,
    ) -> None:
        self._max_calls = max_calls
        self._interventions_path = interventions_path
        self._transcripts_dir = transcripts_dir
        self._event_queue_size = event_queue_size
        self._audio_queue_size = audio_queue_size
        self._calls: OrderedDict[str, ManagedCallState] = OrderedDict()
        self._controllers: dict[str, CallControlTarget] = {}
        self._event_subs: set[asyncio.Queue[dict[str, Any]]] = set()
        self._audio_subs: dict[tuple[str, str], set[asyncio.Queue[bytes | None]]] = {}
        self._mixer_tasks: dict[str, asyncio.Task[None]] = {}
        self._writer: ThreadPoolExecutor | None = None
        self.gated_outbound_chunks = 0
        self.injected_outbound_chunks = 0

    def start_call(
        self,
        call_id: str,
        *,
        caller: str | None,
        callee: str | None,
        controller: CallControlTarget,
    ) -> ManagedCallState:
        state = ManagedCallState(
            call_id=call_id,
            caller=mask_phone(caller),
            callee=mask_phone(callee),
            started_at=datetime.now(timezone.utc).isoformat(),
            status="live",
            mode="spy",
        )
        self._calls[call_id] = state
        self._calls.move_to_end(call_id, last=False)
        self._controllers[call_id] = controller
        self._evict_old_calls()
        self._broadcast({"type": "call_started", "call": state.summary()})
        return state

    def end_call(self, call_id: str) -> ManagedCallState | None:
        state = self._calls.get(call_id)
        if state is None:
            return None
        for speaker in list(state._pending.keys()):
            self.finalize_transcript(call_id, speaker)
        if state.mode == "barge":
            self._log_intervention(
                call_id=call_id,
                caller=state.caller,
                callee=state.callee,
                manager=state.active_manager or "Manager",
                action="barge_ended_on_hangup",
                duration_seconds=self._barge_elapsed(state),
            )
        state.mode = "spy"
        state.active_manager = None
        state.barge_started_monotonic = None
        state.status = "ended"
        state.ended_at = datetime.now(timezone.utc).isoformat()
        self._controllers.pop(call_id, None)
        self._stop_mixer(call_id)
        for track in VALID_TRACKS:
            for q in list(self._audio_subs.get((call_id, track), ())):
                _push_drop_oldest(q, None)
        self._broadcast({"type": "call_ended", "call": state.summary()})
        return state

    async def start_barge(self, call_id: str, *, manager_name: str = "Manager") -> tuple[bool, str | None]:
        """Switch the live call to call.barge() so the manager speaks openly to both parties."""
        state = self._calls.get(call_id)
        controller = self._controllers.get(call_id)
        if state is None or controller is None or state.status != "live":
            return False, "CALL_NOT_LIVE"

        clean_manager = manager_name.strip()[:64] or "Manager"
        async with state._mode_lock:
            if state.status != "live":
                return False, "CALL_NOT_LIVE"
            if state.mode == "barge":
                return True, None
            try:
                res = await controller.barge()
            except CallClosedError:
                return False, "CALL_CLOSED"
            if state.status != "live":
                return False, "CALL_CLOSED"
            if not res:
                code = getattr(res, "error_code", None) or "BARGE_FAILED"
                logger.error("call.barge() failed for %s (%s)", call_id, code)
                return False, code

            state.mode = "barge"
            state.active_manager = clean_manager
            state.barge_started_monotonic = asyncio.get_running_loop().time()
            self._log_intervention(
                call_id=call_id,
                caller=state.caller,
                callee=state.callee,
                manager=clean_manager,
                action="barge_started",
                escalation_category=state.escalation.category if state.escalation else None,
            )
            await self.flush_writes()
            self._broadcast({"type": "mode_changed", "call": state.summary()})
            logger.info("Manager %s joined call %s in BARGE mode (both parties hear manager)", clean_manager, call_id)
            return True, None

    async def return_to_spy(self, call_id: str, *, manager_name: str | None = None) -> tuple[bool, str | None]:
        """Close outbound gate, clear queued audio, and return the call to silent call.spy()."""
        state = self._calls.get(call_id)
        controller = self._controllers.get(call_id)
        if state is None or controller is None or state.status != "live":
            return False, "CALL_NOT_LIVE"

        async with state._mode_lock:
            if state.mode == "spy":
                return True, None
            previous_manager = manager_name or state.active_manager or "Manager"
            elapsed = self._barge_elapsed(state)
            # Close the outbound audio gate immediately before issuing spy().
            state.mode = "spy"
            state.active_manager = None
            state.barge_started_monotonic = None
            try:
                await controller.clear_send_audio_buffer()
                res = await controller.spy()
            except CallClosedError:
                return False, "CALL_CLOSED"
            if not res:
                code = getattr(res, "error_code", None) or "SPY_FAILED"
                logger.warning("call.spy() failed returning from barge on %s (%s)", call_id, code)
                return False, code

            self._log_intervention(
                call_id=call_id,
                caller=state.caller,
                callee=state.callee,
                manager=previous_manager,
                action="barge_ended",
                duration_seconds=elapsed,
            )
            await self.flush_writes()
            self._broadcast({"type": "mode_changed", "call": state.summary()})
            logger.info("Manager %s left call %s; restored silent SPY mode", previous_manager, call_id)
            return True, None

    async def inject_manager_audio(self, call_id: str, pcm: bytes) -> bool:
        """Code-enforced outbound gate: send manager mic PCM ONLY while in BARGE mode."""
        if not pcm:
            return False
        aligned = len(pcm) - (len(pcm) % SAMPLE_WIDTH)
        if aligned <= 0:
            return False
        state = self._calls.get(call_id)
        controller = self._controllers.get(call_id)
        if state is None or controller is None or state.status != "live" or state.mode != "barge":
            self.gated_outbound_chunks += 1
            return False
        try:
            await controller.send_audio(pcm[:aligned])
            self.injected_outbound_chunks += 1
            return True
        except BufferFullError:
            logger.warning("Outbound audio buffer full on %s; dropping manager chunk", call_id)
            return False
        except CallClosedError:
            return False

    def emit_transcript_fragment(
        self,
        call_id: str,
        speaker: str,
        text: str,
        *,
        finished: bool = False,
    ) -> TranscriptEntry | None:
        state = self._calls.get(call_id)
        if state is None:
            return None
        cleaned = text.strip()
        pending = state._pending.get(speaker)

        if cleaned:
            if pending is None:
                state._turn_seq += 1
                pending = TranscriptEntry(
                    turn_id=f"{call_id}:{speaker}:{state._turn_seq}",
                    call_id=call_id,
                    speaker=speaker,
                    text=cleaned,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    final=False,
                )
                state._pending[speaker] = pending
            else:
                if cleaned.startswith(pending.text):
                    pending.text = cleaned
                else:
                    sep = "" if pending.text.endswith((" ", "\n")) or text.startswith((" ", ",", ".", "?", "!", "'")) else " "
                    pending.text = f"{pending.text}{sep}{cleaned}".strip()

            self._evaluate_escalation(state, speaker, pending.text)

        if finished:
            return self.finalize_transcript(call_id, speaker)

        if pending is not None and cleaned:
            self._broadcast({"type": "transcript", "entry": pending.to_dict()})
        return pending

    def finalize_transcript(self, call_id: str, speaker: str) -> TranscriptEntry | None:
        state = self._calls.get(call_id)
        if state is None:
            return None
        pending = state._pending.pop(speaker, None)
        if pending is None or not pending.text.strip():
            return None
        pending.final = True
        state.transcripts.append(pending)
        self._persist_transcript(pending)
        self._evaluate_escalation(state, speaker, pending.text)
        self._broadcast({"type": "transcript", "entry": pending.to_dict()})
        return pending

    def _evaluate_escalation(self, state: ManagedCallState, speaker: str, text: str) -> None:
        signal = detect_escalation(speaker, text)
        if signal is None:
            return
        prev = state.escalation
        if prev is not None and prev.severity == "critical" and signal.severity != "critical":
            return
        if prev == signal:
            return
        state.escalation = signal
        self._broadcast({"type": "escalation", "call": state.summary(), "signal": signal.to_dict()})

    def push_audio(self, call_id: str, speaker: str, pcm: bytes) -> None:
        if not pcm or speaker not in {"caller", "callee"}:
            return
        state = self._calls.get(call_id)
        if state is None or state.status != "live":
            return

        partial_attr = "_caller_partial" if speaker == "caller" else "_callee_partial"
        pcm = getattr(state, partial_attr) + pcm
        aligned = len(pcm) - len(pcm) % SAMPLE_WIDTH
        setattr(state, partial_attr, pcm[aligned:])
        pcm = pcm[:aligned]
        if not pcm:
            return

        for q in list(self._audio_subs.get((call_id, speaker), ())):
            _push_drop_oldest(q, pcm)

        if self._audio_subs.get((call_id, "mix")):
            buf = state._caller_buf if speaker == "caller" else state._callee_buf
            now = time.monotonic()
            seen_attr = "_caller_seen" if speaker == "caller" else "_callee_seen"
            late_attr = "_caller_late" if speaker == "caller" else "_callee_late"
            seen = getattr(state, seen_attr)
            if seen is None or now - seen > JITTER_WINDOW_SECONDS:
                setattr(state, late_attr, 0)
            skip = min(getattr(state, late_attr), len(pcm))
            setattr(state, late_attr, getattr(state, late_attr) - skip)
            setattr(state, seen_attr, now)
            pcm = pcm[skip:]
            buf.extend(pcm)
            max_buf = SAMPLE_RATE * SAMPLE_WIDTH
            if len(buf) > max_buf:
                overflow = len(buf) - max_buf
                overflow += overflow % SAMPLE_WIDTH
                del buf[:overflow]
            self._ensure_mixer(call_id)

    def subscribe_events(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=self._event_queue_size)
        self._event_subs.add(q)
        return q

    def unsubscribe_events(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._event_subs.discard(q)

    def subscribe_audio(self, call_id: str, track: str = "mix") -> asyncio.Queue[bytes | None]:
        if track not in VALID_TRACKS:
            raise ValueError(f"Unsupported track: {track}")
        q: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=self._audio_queue_size)
        state = self._calls.get(call_id)
        if state is None or state.status != "live":
            q.put_nowait(None)
            return q
        key = (call_id, track)
        self._audio_subs.setdefault(key, set()).add(q)
        if track == "mix":
            self._ensure_mixer(call_id)
        return q

    def unsubscribe_audio(self, call_id: str, track: str, q: asyncio.Queue[bytes | None]) -> None:
        key = (call_id, track)
        subs = self._audio_subs.get(key)
        if subs is not None:
            subs.discard(q)
            if not subs:
                self._audio_subs.pop(key, None)
                if track == "mix":
                    self._stop_mixer(call_id)

    def snapshot(self) -> dict[str, Any]:
        return {"type": "snapshot", "calls": [c.detail() for c in self._calls.values()]}

    def list_calls(self) -> list[dict[str, Any]]:
        return [c.summary() for c in self._calls.values()]

    def get_call(self, call_id: str) -> dict[str, Any] | None:
        state = self._calls.get(call_id)
        return state.detail() if state is not None else None

    def active_call_count(self) -> int:
        return sum(1 for c in self._calls.values() if c.status == "live")

    def _barge_elapsed(self, state: ManagedCallState) -> float | None:
        if state.barge_started_monotonic is None:
            return None
        try:
            now = asyncio.get_running_loop().time()
        except RuntimeError:
            return None
        return round(max(0.0, now - state.barge_started_monotonic), 2)

    def _broadcast(self, event: dict[str, Any]) -> None:
        for q in list(self._event_subs):
            _push_drop_oldest(q, event)

    def _ensure_mixer(self, call_id: str) -> None:
        task = self._mixer_tasks.get(call_id)
        if task is not None and not task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._mixer_tasks[call_id] = loop.create_task(self._mix_loop(call_id))

    def _stop_mixer(self, call_id: str) -> None:
        task = self._mixer_tasks.pop(call_id, None)
        if task is not None and not task.done():
            task.cancel()
        state = self._calls.get(call_id)
        if state is not None:
            state._caller_buf.clear()
            state._callee_buf.clear()
            state._caller_late = state._callee_late = 0
            state._caller_seen = state._callee_seen = None

    async def _mix_loop(self, call_id: str) -> None:
        interval = MIX_FRAME_MS / 1000.0
        loop = asyncio.get_running_loop()
        next_tick = loop.time()
        try:
            while True:
                state = self._calls.get(call_id)
                subs = self._audio_subs.get((call_id, "mix"))
                if state is None or state.status != "live" or not subs:
                    break
                take = min(max(len(state._caller_buf), len(state._callee_buf)), MIX_FRAME_BYTES * 4)
                take_a = min(len(state._caller_buf), take)
                take_a -= take_a % SAMPLE_WIDTH
                take_b = min(len(state._callee_buf), take)
                take_b -= take_b % SAMPLE_WIDTH
                if take_a > 0 or take_b > 0:
                    chunk_a = bytes(state._caller_buf[:take_a])
                    chunk_b = bytes(state._callee_buf[:take_b])
                    del state._caller_buf[:take_a]
                    del state._callee_buf[:take_b]
                    mixed = mix_pcm_s16le(chunk_a, chunk_b)
                    played = len(mixed)
                    now = time.monotonic()
                    if state._caller_seen is not None and now - state._caller_seen <= JITTER_WINDOW_SECONDS:
                        state._caller_late = min(SAMPLE_RATE * SAMPLE_WIDTH, state._caller_late + played - take_a)
                    if state._callee_seen is not None and now - state._callee_seen <= JITTER_WINDOW_SECONDS:
                        state._callee_late = min(SAMPLE_RATE * SAMPLE_WIDTH, state._callee_late + played - take_b)
                    if mixed:
                        for q in list(subs):
                            _push_drop_oldest(q, mixed)
                    next_tick = max(next_tick, loop.time()) + played / (SAMPLE_RATE * SAMPLE_WIDTH)
                else:
                    next_tick = loop.time() + interval
                await asyncio.sleep(max(0, next_tick - loop.time()))
        except asyncio.CancelledError:
            raise
        finally:
            if self._mixer_tasks.get(call_id) is asyncio.current_task():
                self._mixer_tasks.pop(call_id, None)

    def _persist_transcript(self, entry: TranscriptEntry) -> None:
        if self._transcripts_dir is None:
            return
        safe_id = _SAFE_ID_RE.sub("_", entry.call_id).strip("._") or "call"
        path = self._transcripts_dir / f"{safe_id}.jsonl"
        self._queue_write(path, json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")

    def _log_intervention(
        self,
        *,
        call_id: str,
        caller: str,
        callee: str,
        manager: str,
        action: str,
        duration_seconds: float | None = None,
        escalation_category: str | None = None,
    ) -> None:
        if self._interventions_path is None:
            return
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "call_id": call_id,
            "caller": caller,
            "callee": callee,
            "manager": manager,
            "action": action,
            "duration_seconds": duration_seconds,
            "escalation_category": escalation_category,
        }
        self._queue_write(self._interventions_path, json.dumps(record, ensure_ascii=False) + "\n")

    def _queue_write(self, path: Path, line: str) -> None:
        if self._writer is None:
            self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="manager-audit")
        future = self._writer.submit(_append_line, path, line)
        future.add_done_callback(
            lambda done: logger.error("Audit write failed (%s)", type(done.exception()).__name__)
            if done.exception() else None
        )

    async def flush_writes(self) -> None:
        if self._writer is not None:
            await asyncio.wrap_future(self._writer.submit(lambda: None))

    def _evict_old_calls(self) -> None:
        while len(self._calls) > self._max_calls:
            oldest_ended = next(
                (cid for cid, c in reversed(self._calls.items()) if c.status == "ended"),
                None,
            )
            if oldest_ended is None:
                break
            self._calls.pop(oldest_ended, None)
