"""Live state hub for supervisor transcript events and silent 24 kHz PCM fan-out."""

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
from typing import Any

SAMPLE_RATE = 24000
SAMPLE_WIDTH = 2
MIX_FRAME_MS = 40
MIX_FRAME_BYTES = (SAMPLE_RATE * MIX_FRAME_MS // 1000) * SAMPLE_WIDTH  # 1920 bytes
JITTER_WINDOW_SECONDS = 0.2
VALID_TRACKS = frozenset({"mix", "caller", "callee"})
DEFAULT_TRANSCRIPTS_DIR = Path(__file__).resolve().parent / "data" / "transcripts"
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")
logger = logging.getLogger(__name__)


def mask_phone(value: str | None) -> str:
    """Mask phone numbers so dashboards and logs never expose raw PII."""
    if not value:
        return "unknown"
    text = str(value).strip()
    if len(text) <= 4:
        return "****"
    return f"***-{text[-4:]}"


def mix_pcm_s16le(track_a: bytes, track_b: bytes) -> bytes:
    """Mix two 24 kHz mono signed 16-bit little-endian PCM tracks with clamping."""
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
class MonitoredCall:
    call_id: str
    caller: str
    callee: str
    started_at: str
    status: str = "live"  # "live" | "ended"
    ended_at: str | None = None
    sample_rate: int = SAMPLE_RATE
    transcripts: list[TranscriptEntry] = field(default_factory=list)
    _caller_buf: bytearray = field(default_factory=bytearray, repr=False)
    _callee_buf: bytearray = field(default_factory=bytearray, repr=False)
    _caller_late: int = field(default=0, repr=False)
    _callee_late: int = field(default=0, repr=False)
    _caller_seen: float | None = field(default=None, repr=False)
    _callee_seen: float | None = field(default=None, repr=False)
    _pending: dict[str, TranscriptEntry] = field(default_factory=dict, repr=False)
    _turn_seq: int = field(default=0, repr=False)

    def summary(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "caller": self.caller,
            "callee": self.callee,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "status": self.status,
            "mode": "spy",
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


class SupervisorHub:
    """In-memory state store and pub/sub broker for transcripts and silent PCM audio."""

    def __init__(
        self,
        *,
        max_calls: int = 50,
        transcripts_dir: Path | None = DEFAULT_TRANSCRIPTS_DIR,
        event_queue_size: int = 256,
        audio_queue_size: int = 64,
    ) -> None:
        self._max_calls = max_calls
        self._transcripts_dir = transcripts_dir
        self._event_queue_size = event_queue_size
        self._audio_queue_size = audio_queue_size
        self._calls: OrderedDict[str, MonitoredCall] = OrderedDict()
        self._event_subs: set[asyncio.Queue[dict[str, Any]]] = set()
        self._audio_subs: dict[tuple[str, str], set[asyncio.Queue[bytes | None]]] = {}
        self._mixer_tasks: dict[str, asyncio.Task[None]] = {}
        self._write_executor: ThreadPoolExecutor | None = None
        self._pending_writes: set[asyncio.Future[None]] = set()

    def start_call(
        self,
        call_id: str,
        *,
        caller: str | None,
        callee: str | None,
    ) -> MonitoredCall:
        now = datetime.now(timezone.utc).isoformat()
        call_state = MonitoredCall(
            call_id=call_id,
            caller=mask_phone(caller),
            callee=mask_phone(callee),
            started_at=now,
            status="live",
        )
        self._calls[call_id] = call_state
        self._calls.move_to_end(call_id, last=False)
        self._evict_old_calls()
        self._broadcast({"type": "call_started", "call": call_state.summary()})
        return call_state

    def end_call(self, call_id: str) -> MonitoredCall | None:
        call_state = self._calls.get(call_id)
        if call_state is None:
            return None
        for speaker in list(call_state._pending.keys()):
            self.finalize_transcript(call_id, speaker)
        call_state.status = "ended"
        call_state.ended_at = datetime.now(timezone.utc).isoformat()
        self._stop_mixer(call_id)
        for track in VALID_TRACKS:
            for q in list(self._audio_subs.get((call_id, track), ())):
                _push_drop_oldest(q, None)
        self._broadcast({"type": "call_ended", "call": call_state.summary()})
        return call_state

    def emit_transcript_fragment(
        self,
        call_id: str,
        speaker: str,
        text: str,
        *,
        finished: bool = False,
    ) -> TranscriptEntry | None:
        call_state = self._calls.get(call_id)
        if call_state is None:
            return None
        cleaned = text.strip()
        pending = call_state._pending.get(speaker)

        if cleaned:
            if pending is None:
                call_state._turn_seq += 1
                pending = TranscriptEntry(
                    turn_id=f"{call_id}:{speaker}:{call_state._turn_seq}",
                    call_id=call_id,
                    speaker=speaker,
                    text=cleaned,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    final=False,
                )
                call_state._pending[speaker] = pending
            else:
                # Gemini Live can emit text fragments or a growing prefix.
                if cleaned.startswith(pending.text):
                    pending.text = cleaned
                else:
                    sep = "" if pending.text.endswith((" ", "\n")) or text.startswith((" ", ",", ".", "?", "!", "'")) else " "
                    pending.text = f"{pending.text}{sep}{cleaned}".strip()

        if finished:
            return self.finalize_transcript(call_id, speaker)

        if pending is not None and cleaned:
            self._broadcast({"type": "transcript", "entry": pending.to_dict()})
        return pending

    def finalize_transcript(self, call_id: str, speaker: str) -> TranscriptEntry | None:
        call_state = self._calls.get(call_id)
        if call_state is None:
            return None
        pending = call_state._pending.pop(speaker, None)
        if pending is None or not pending.text.strip():
            return None
        pending.final = True
        call_state.transcripts.append(pending)
        self._persist_transcript(pending)
        self._broadcast({"type": "transcript", "entry": pending.to_dict()})
        return pending

    def push_audio(self, call_id: str, speaker: str, pcm: bytes) -> None:
        """Fan out isolated speaker audio and feed the real-time mix buffer."""
        if not pcm or speaker not in {"caller", "callee"}:
            return
        call_state = self._calls.get(call_id)
        if call_state is None or call_state.status != "live":
            return

        for q in list(self._audio_subs.get((call_id, speaker), ())):
            _push_drop_oldest(q, pcm)

        if self._audio_subs.get((call_id, "mix")):
            buf = call_state._caller_buf if speaker == "caller" else call_state._callee_buf
            now = time.monotonic()
            seen_attr = "_caller_seen" if speaker == "caller" else "_callee_seen"
            late_attr = "_caller_late" if speaker == "caller" else "_callee_late"
            seen = getattr(call_state, seen_attr)
            if seen is None or now - seen > JITTER_WINDOW_SECONDS:
                setattr(call_state, late_attr, 0)
            skip = min(getattr(call_state, late_attr), len(pcm) - len(pcm) % SAMPLE_WIDTH)
            setattr(call_state, late_attr, getattr(call_state, late_attr) - skip)
            setattr(call_state, seen_attr, now)
            pcm = pcm[skip:]
            buf.extend(pcm)
            max_buf = SAMPLE_RATE * SAMPLE_WIDTH  # 1s cap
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
        call_state = self._calls.get(call_id)
        if call_state is not None and call_state.status != "live":
            q.put_nowait(None)
            return q
        key = (call_id, track)
        self._audio_subs.setdefault(key, set()).add(q)
        if track == "mix" and call_state is not None and call_state.status == "live":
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
        return {
            "type": "snapshot",
            "calls": [c.detail() for c in self._calls.values()],
        }

    def list_calls(self) -> list[dict[str, Any]]:
        return [c.summary() for c in self._calls.values()]

    def get_call(self, call_id: str) -> dict[str, Any] | None:
        call_state = self._calls.get(call_id)
        return call_state.detail() if call_state is not None else None

    def active_call_count(self) -> int:
        return sum(1 for c in self._calls.values() if c.status == "live")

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
        call_state = self._calls.get(call_id)
        if call_state is not None:
            call_state._caller_buf.clear()
            call_state._callee_buf.clear()
            call_state._caller_late = call_state._callee_late = 0
            call_state._caller_seen = call_state._callee_seen = None

    async def _mix_loop(self, call_id: str) -> None:
        interval = MIX_FRAME_MS / 1000.0
        loop = asyncio.get_running_loop()
        next_tick = loop.time()
        try:
            while True:
                call_state = self._calls.get(call_id)
                subs = self._audio_subs.get((call_id, "mix"))
                if call_state is None or call_state.status != "live" or not subs:
                    break
                take = min(max(len(call_state._caller_buf), len(call_state._callee_buf)), MIX_FRAME_BYTES * 4)
                take_a = min(len(call_state._caller_buf), take)
                take_a -= take_a % SAMPLE_WIDTH
                take_b = min(len(call_state._callee_buf), take)
                take_b -= take_b % SAMPLE_WIDTH
                if take_a > 0 or take_b > 0:
                    chunk_a = bytes(call_state._caller_buf[:take_a])
                    chunk_b = bytes(call_state._callee_buf[:take_b])
                    del call_state._caller_buf[:take_a]
                    del call_state._callee_buf[:take_b]
                    mixed = mix_pcm_s16le(chunk_a, chunk_b)
                    played = len(mixed)
                    now = time.monotonic()
                    if call_state._caller_seen is not None and now - call_state._caller_seen <= JITTER_WINDOW_SECONDS:
                        call_state._caller_late = min(SAMPLE_RATE * SAMPLE_WIDTH, call_state._caller_late + played - take_a)
                    if call_state._callee_seen is not None and now - call_state._callee_seen <= JITTER_WINDOW_SECONDS:
                        call_state._callee_late = min(SAMPLE_RATE * SAMPLE_WIDTH, call_state._callee_late + played - take_b)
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
        line = json.dumps(entry.to_dict(), ensure_ascii=False) + "\n"
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._append_transcript(path, line)
            return
        if self._write_executor is None:
            self._write_executor = ThreadPoolExecutor(max_workers=1)
        future = loop.run_in_executor(self._write_executor, self._append_transcript, path, line)
        self._pending_writes.add(future)
        future.add_done_callback(self._write_finished)

    @staticmethod
    def _append_transcript(path: Path, line: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line)

    def _write_finished(self, future: asyncio.Future[None]) -> None:
        self._pending_writes.discard(future)
        if not future.cancelled() and future.exception() is not None:
            logger.error("Transcript persistence failed (%s)", type(future.exception()).__name__)

    async def flush_transcripts(self) -> None:
        if self._pending_writes:
            await asyncio.gather(*self._pending_writes)

    def _evict_old_calls(self) -> None:
        while len(self._calls) > self._max_calls:
            oldest_ended = next(
                (cid for cid, c in reversed(self._calls.items()) if c.status == "ended"),
                None,
            )
            if oldest_ended is None:
                break
            self._calls.pop(oldest_ended, None)
