"""Dual-track 16-bit little-endian mono PCM mixer for silent call monitoring."""

from __future__ import annotations

import array
import sys

SAMPLE_RATE = 24000
SAMPLE_WIDTH = 2  # signed 16-bit little-endian mono PCM
FRAME_MS = 40
FRAME_BYTES = (SAMPLE_RATE * FRAME_MS // 1000) * SAMPLE_WIDTH  # 1920 bytes


def mix_pcm_s16le(track_a: bytes, track_b: bytes) -> bytes:
    """Mix two mono s16le PCM byte strings with int16 clamping.

    If only one track has samples, returns that track aligned to 2-byte sample
    boundaries without waiting on the other track.
    """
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


class DualTrackBuffer:
    """Bounded per-party byte buffer for non-blocking 1x real-time PCM mixing."""

    def __init__(self, *, max_buffer_bytes: int = SAMPLE_RATE * SAMPLE_WIDTH) -> None:
        self._max_buffer_bytes = max_buffer_bytes
        self._caller = bytearray()
        self._callee = bytearray()

    def push(self, track: str, chunk: bytes) -> None:
        """Append raw PCM bytes for 'caller' or 'callee', dropping oldest on overflow."""
        if not chunk:
            return
        buf = self._caller if track == "caller" else self._callee
        buf.extend(chunk)
        if len(buf) > self._max_buffer_bytes:
            overflow = len(buf) - self._max_buffer_bytes
            overflow += overflow % SAMPLE_WIDTH
            del buf[:overflow]

    def has_audio(self) -> bool:
        return len(self._caller) >= SAMPLE_WIDTH or len(self._callee) >= SAMPLE_WIDTH

    def pop_mixed(self, max_bytes: int = FRAME_BYTES) -> bytes:
        """Pop up to max_bytes from each track and return a mixed s16le frame."""
        aligned = max_bytes - (max_bytes % SAMPLE_WIDTH)
        if aligned <= 0:
            return b""
        take_a = min(len(self._caller), aligned)
        take_a -= take_a % SAMPLE_WIDTH
        take_b = min(len(self._callee), aligned)
        take_b -= take_b % SAMPLE_WIDTH

        chunk_a = bytes(self._caller[:take_a])
        chunk_b = bytes(self._callee[:take_b])
        del self._caller[:take_a]
        del self._callee[:take_b]
        return mix_pcm_s16le(chunk_a, chunk_b)
