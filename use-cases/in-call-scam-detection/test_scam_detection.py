"""Offline unit tests for in-call scam detection audio gate, whisper cycle, and mixer."""

from __future__ import annotations

import asyncio
import json
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from alert_store import ScamAlertStore, mask_phone
from audio_mixer import DualTrackBuffer, mix_pcm_s16le
from main import GeminiScamDetectionBridge, MonitorMode, handle_call


class FakeCommandResult:
    def __init__(self, success: bool = True, error_code: str | None = None, error_message: str | None = None):
        self.success = success
        self.error_code = error_code
        self.error_message = error_message

    def __bool__(self) -> bool:
        return self.success


class FakeParty:
    def __init__(self, value: str, chunks: list[bytes], stop: asyncio.Event):
        self.value = value
        self._chunks = chunks
        self._stop = stop

    async def audio_stream(self):
        for chunk in self._chunks:
            yield chunk
        await self._stop.wait()


class FakeCall:
    def __init__(
        self,
        *,
        call_id: str = "call-1",
        caller_chunks: list[bytes] | None = None,
        callee_chunks: list[bytes] | None = None,
        connect_result: FakeCommandResult | None = None,
        whisper_result: FakeCommandResult | None = None,
        spy_result: FakeCommandResult | None = None,
    ):
        self.id = call_id
        self.subscriber_id = "+15559990001"
        self.state = "LIVE"
        self._stop = asyncio.Event()
        self.caller = FakeParty("+15551112222", caller_chunks or [], self._stop)
        self.callee = FakeParty("+15559990001", callee_chunks or [], self._stop)
        self._connect_result = (
            connect_result if connect_result is not None else FakeCommandResult(True)
        )
        self._whisper_result = (
            whisper_result if whisper_result is not None else FakeCommandResult(True)
        )
        self._spy_result = (
            spy_result if spy_result is not None else FakeCommandResult(True)
        )
        self._hangup_cb = None
        self.commands: list[str] = []
        self.sent_audio: list[bytes] = []
        self.barge_called = False

    def on_hangup(self, cb):
        self._hangup_cb = cb
        return cb

    async def trigger_hangup(self):
        self._stop.set()
        if self._hangup_cb:
            res = self._hangup_cb(None)
            if asyncio.iscoroutine(res):
                await res

    async def connect(self, *, ring_time_seconds: int = 60):
        self.commands.append("connect")
        return self._connect_result

    async def spy(self):
        self.commands.append("spy")
        return self._spy_result

    async def whisper(self):
        self.commands.append("whisper")
        return self._whisper_result

    async def barge(self):
        self.barge_called = True
        self.commands.append("barge")
        return FakeCommandResult(True)

    async def send_audio(self, data: bytes):
        self.sent_audio.append(data)

    async def clear_send_audio_buffer(self):
        self.commands.append("clear_buffer")
        return FakeCommandResult(True)

    def get_send_audio_buffer_size(self) -> int:
        return 0

    async def close(self):
        self.commands.append("close")
        self._stop.set()
        return FakeCommandResult(True)

    async def disconnect(self):
        self.commands.append("disconnect")
        self._stop.set()
        return FakeCommandResult(True)


def _audio_response(pcm: bytes, *, turn_complete: bool = False):
    part = SimpleNamespace(inline_data=SimpleNamespace(data=pcm))
    sc = SimpleNamespace(
        model_turn=SimpleNamespace(parts=[part]),
        interrupted=False,
        turn_complete=turn_complete,
    )
    return SimpleNamespace(tool_call=None, server_content=sc)


def _tool_response(call_id: str, name: str, args: dict):
    fc = SimpleNamespace(id=call_id, name=name, args=args)
    return SimpleNamespace(tool_call=SimpleNamespace(function_calls=[fc]), server_content=None)


class FakeLiveSession:
    def __init__(self, turns: list[list[object]], call: FakeCall):
        self._turns = list(turns)
        self._call = call
        self.tool_responses: list[object] = []
        self.realtime_inputs: list[object] = []
        self._tool_response_ready = asyncio.Event()

    async def send_realtime_input(self, **kwargs):
        self.realtime_inputs.append(kwargs)

    async def send_tool_response(self, *, function_responses):
        self.tool_responses.extend(function_responses)
        self._tool_response_ready.set()

    async def receive(self):
        if not self._turns:
            await self._call.trigger_hangup()
            return
        turn = self._turns.pop(0)
        for event in turn:
            yield event
            if event.tool_call:
                await self._tool_response_ready.wait()
                self._tool_response_ready.clear()
            await asyncio.sleep(0)
        if "whisper" in self._call.commands and "spy" not in self._call.commands:
            for _ in range(100):
                if "spy" in self._call.commands:
                    break
                await asyncio.sleep(0.001)
        if not self._turns:
            await self._call.trigger_hangup()


class AudioMixerTests(unittest.TestCase):
    def test_mix_clamps_int16_and_handles_uneven_tracks(self):
        a = struct.pack("<3h", 30000, -30000, 1000)
        b = struct.pack("<2h", 10000, -10000)
        mixed = mix_pcm_s16le(a, b)
        self.assertEqual(struct.unpack("<3h", mixed), (32767, -32768, 1000))

    def test_dual_track_buffer_outputs_single_party_without_stalling(self):
        buf = DualTrackBuffer()
        chunk = struct.pack("<4h", 100, 200, 300, 400)
        buf.push("caller", chunk)
        self.assertTrue(buf.has_audio())
        self.assertEqual(buf.pop_mixed(8), chunk)
        self.assertFalse(buf.has_audio())

    def test_delayed_track_does_not_replay_an_already_mixed_slot(self):
        buf = DualTrackBuffer()
        frame = struct.pack("<4h", 100, 200, 300, 400)
        buf.push("caller", frame)
        buf.push("callee", frame)
        buf.pop_mixed(len(frame))
        buf.push("caller", frame)
        self.assertEqual(buf.pop_mixed(len(frame)), frame)
        buf.push("callee", frame)
        self.assertFalse(buf.has_audio())

    def test_mask_phone(self):
        self.assertEqual(mask_phone("+15551112222"), "***-2222")
        self.assertEqual(mask_phone("123"), "****")
        self.assertEqual(mask_phone(None), "unknown")


class ScamDetectionBridgeTests(unittest.IsolatedAsyncioTestCase):
    async def test_partial_frame_uses_its_actual_duration(self):
        call = FakeCall()
        bridge = GeminiScamDetectionBridge(call, FakeLiveSession([], call))

        class PartialMixer:
            def has_audio(self):
                return True

            def pop_mixed(self, _max_bytes):
                return b"\x01\x00" * 240  # 10 ms

        bridge._mixer = PartialMixer()
        sleeps = []
        original_sleep = asyncio.sleep

        async def record_sleep(delay):
            sleeps.append(delay)
            await original_sleep(0)

        async def send_once(**_kwargs):
            bridge._terminated = True

        bridge._live.send_realtime_input = send_once
        with patch("main.asyncio.sleep", record_sleep):
            await bridge._stream_mixed_audio()
        self.assertLess(sleeps[1], 0.02)

    async def test_model_input_paces_backlog_without_drift(self):
        call = FakeCall()
        live = FakeLiveSession([], call)
        bridge = GeminiScamDetectionBridge(call, live, frame_interval_seconds=0.04)
        bridge._mixer.push("caller", b"\x01\x00" * 2880)  # Three 40 ms frames
        sent_at: list[float] = []
        all_sent = asyncio.Event()
        original_send = live.send_realtime_input

        async def record_send(**kwargs):
            sent_at.append(asyncio.get_running_loop().time())
            await original_send(**kwargs)
            if len(sent_at) == 3:
                all_sent.set()

        live.send_realtime_input = record_send
        task = asyncio.create_task(bridge._stream_mixed_audio())
        try:
            await asyncio.wait_for(all_sent.wait(), 1)
            self.assertEqual(len(live.realtime_inputs), 3)
            self.assertGreaterEqual(min(b - a for a, b in zip(sent_at, sent_at[1:])), 0.03)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def test_audio_gate_blocks_in_spy_whispers_on_tool_and_returns_to_spy(self):
        with tempfile.TemporaryDirectory() as tmp:
            alerts_path = Path(tmp) / "scam_alerts.jsonl"
            store = ScamAlertStore(path=alerts_path, min_confidence=0.65, cooldown_seconds=15.0)
            call = FakeCall(
                caller_chunks=[b"\x01\x00" * 16],
                callee_chunks=[b"\x02\x00" * 16],
            )
            spontaneous_pcm = b"\x10\x00" * 20
            whisper_pcm = b"\x20\x00" * 20
            post_spy_pcm = b"\x30\x00" * 20

            turns = [
                # 1. Spontaneous audio in SPY mode must be gated out.
                [_audio_response(spontaneous_pcm, turn_complete=True)],
                # 2. High-risk tool call triggers whisper, speaks alert, then returns to spy.
                [
                    _tool_response(
                        "fc-1",
                        "report_scam_risk",
                        {
                            "risk_level": "high",
                            "scam_type": "otp_phishing",
                            "confidence": 0.92,
                            "indicators": ["demanded 6-digit OTP", "account freeze threat"],
                            "evidence_summary": "Caller demanded an OTP under urgency.",
                            "alert_message": "Private alert: caller asked for an OTP. Do not share codes.",
                        },
                    ),
                    _audio_response(whisper_pcm, turn_complete=True),
                ],
                # 3. Audio after returning to SPY must be gated out again.
                [_audio_response(post_spy_pcm, turn_complete=True)],
            ]
            live = FakeLiveSession(turns, call)
            bridge = GeminiScamDetectionBridge(
                call,
                live,
                alert_store=store,
                drain_timeout=0.2,
                frame_interval_seconds=0.005,
            )
            bridge._playback_until = 0.0
            await bridge.run()

            self.assertFalse(call.barge_called)
            self.assertEqual(call.commands, ["whisper", "spy"])
            self.assertEqual(call.sent_audio, [whisper_pcm])
            self.assertEqual(bridge.gated_audio_chunks, 2)
            self.assertEqual(bridge.whispered_audio_chunks, 1)
            self.assertEqual(bridge.mode, MonitorMode.SPY)

            # Verify JSONL persistence and masked numbers.
            lines = alerts_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            entry = json.loads(lines[0])
            self.assertEqual(entry["call_id"], "call-1")
            self.assertEqual(entry["caller"], "***-2222")
            self.assertEqual(entry["executive"], "***-0001")
            self.assertEqual(entry["scam_type"], "otp_phishing")
            self.assertTrue(entry["whisper_delivered"])

    async def test_failed_whisper_keeps_audio_gate_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            alerts_path = Path(tmp) / "scam_alerts.jsonl"
            store = ScamAlertStore(path=alerts_path)
            call = FakeCall(
                whisper_result=FakeCommandResult(False, error_code="INVALID_COMMAND")
            )
            turns = [
                [
                    _tool_response(
                        "fc-2",
                        "report_scam_risk",
                        {
                            "risk_level": "critical",
                            "scam_type": "remote_access",
                            "confidence": 0.95,
                            "indicators": ["AnyDesk install request"],
                            "evidence_summary": "Caller asked to install AnyDesk.",
                            "alert_message": "Private alert: do not install remote access tools.",
                        },
                    ),
                    _audio_response(b"\x40\x00" * 10, turn_complete=True),
                ]
            ]
            live = FakeLiveSession(turns, call)
            bridge = GeminiScamDetectionBridge(
                call, live, alert_store=store, frame_interval_seconds=0.005
            )
            await bridge.run()

            self.assertEqual(call.sent_audio, [])
            self.assertEqual(bridge.gated_audio_chunks, 1)
            self.assertEqual(live.tool_responses[0].response["mode"], "spy")
            self.assertFalse(live.tool_responses[0].response["ok"])
            entry = json.loads(alerts_path.read_text(encoding="utf-8").strip())
            self.assertFalse(entry["whisper_delivered"])

    async def test_low_confidence_alert_logged_without_whisper(self):
        with tempfile.TemporaryDirectory() as tmp:
            alerts_path = Path(tmp) / "scam_alerts.jsonl"
            store = ScamAlertStore(path=alerts_path, min_confidence=0.7)
            call = FakeCall()
            turns = [
                [
                    _tool_response(
                        "fc-3",
                        "report_scam_risk",
                        {
                            "risk_level": "high",
                            "scam_type": "impersonation",
                            "confidence": 0.4,
                            "indicators": ["unclear caller"],
                            "evidence_summary": "Weak signal.",
                            "alert_message": "Alert",
                        },
                    ),
                    _audio_response(b"\x50\x00" * 10, turn_complete=True),
                ]
            ]
            live = FakeLiveSession(turns, call)
            bridge = GeminiScamDetectionBridge(
                call, live, alert_store=store, frame_interval_seconds=0.005
            )
            await bridge.run()

            self.assertNotIn("whisper", call.commands)
            self.assertEqual(call.sent_audio, [])
            self.assertTrue(live.tool_responses[0].response["whisper_suppressed"])
            entry = json.loads(alerts_path.read_text(encoding="utf-8").strip())
            self.assertFalse(entry["whisper_delivered"])

    async def test_unanswered_connect_exits_without_spy_or_gemini(self):
        call = FakeCall(
            connect_result=FakeCommandResult(False, error_code="CALL_UNANSWERED")
        )
        with patch("main.connect_live") as connect_live_mock:
            await handle_call(call)
            connect_live_mock.assert_not_called()
        self.assertEqual(call.commands, ["connect", "close"])


if __name__ == "__main__":
    unittest.main()
