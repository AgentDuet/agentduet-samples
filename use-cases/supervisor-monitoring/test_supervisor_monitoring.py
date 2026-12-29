"""Offline unit tests for silent supervisor monitoring, isolated transcription, and WebSockets."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import struct
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from hub import SupervisorHub, mask_phone, mix_pcm_s16le
from monitor import IsolatedTrackTranscriber, monitor_call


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
            await asyncio.sleep(0)
        await self._stop.wait()


class FakeCall:
    def __init__(
        self,
        *,
        call_id: str = "sup-call-1",
        caller_chunks: list[bytes] | None = None,
        callee_chunks: list[bytes] | None = None,
        connect_result: FakeCommandResult | None = None,
    ):
        self.id = call_id
        self.subscriber_id = "+15559990002"
        self.state = "LIVE"
        self._stop = asyncio.Event()
        self.caller = FakeParty("+15553334444", caller_chunks or [], self._stop)
        self.callee = FakeParty("+15559990002", callee_chunks or [], self._stop)
        self._connect_result = (
            connect_result if connect_result is not None else FakeCommandResult(True)
        )
        self._hangup_cb = None
        self.commands: list[str] = []
        self.sent_audio: list[bytes] = []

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
        return FakeCommandResult(True)

    async def whisper(self):
        self.commands.append("whisper")
        raise AssertionError("Supervisor monitor must never call whisper()")

    async def barge(self):
        self.commands.append("barge")
        raise AssertionError("Supervisor monitor must never call barge()")

    async def send_audio(self, data: bytes):
        self.sent_audio.append(data)
        raise AssertionError("Supervisor monitor must never call send_audio()")

    async def close(self):
        self.commands.append("close")
        self._stop.set()
        return FakeCommandResult(True)

    async def disconnect(self):
        self.commands.append("disconnect")
        self._stop.set()
        return FakeCommandResult(True)


def _transcription_msg(text: str, *, finished: bool = False, model_pcm: bytes | None = None):
    parts = [SimpleNamespace(inline_data=SimpleNamespace(data=model_pcm))] if model_pcm else []
    sc = SimpleNamespace(
        input_transcription=SimpleNamespace(text=text, finished=finished),
        model_turn=SimpleNamespace(parts=parts) if parts else None,
        turn_complete=finished,
    )
    return SimpleNamespace(tool_call=None, server_content=sc)


class FakeLiveSession:
    def __init__(self, events: list[object], on_done=None):
        self._events = list(events)
        self._on_done = on_done
        self.sent_audio: list[bytes] = []

    async def send_realtime_input(self, **kwargs):
        if "audio" in kwargs:
            self.sent_audio.append(kwargs["audio"].data)

    async def receive(self):
        for event in self._events:
            yield event
            await asyncio.sleep(0)
        self._events.clear()
        if self._on_done:
            await self._on_done()
        await asyncio.Event().wait()


class HubAndAudioTests(unittest.TestCase):
    def test_growing_transcript_prefix_replaces_interim_text(self):
        hub = SupervisorHub(transcripts_dir=None)
        hub.start_call("correction", caller=None, callee=None)
        hub.emit_transcript_fragment("correction", "caller", "I need")
        hub.emit_transcript_fragment("correction", "caller", "I needed help", finished=True)
        self.assertEqual(hub.get_call("correction")["transcripts"][0]["text"], "I needed help")

    def test_streamed_transcript_preserves_word_boundaries(self):
        hub = SupervisorHub(transcripts_dir=None)
        hub.start_call("spacing", caller=None, callee=None)
        for fragment in ("Hel", "lo", " ", "world"):
            hub.emit_transcript_fragment("spacing", "caller", fragment)
        hub.finalize_transcript("spacing", "caller")
        self.assertEqual(hub.get_call("spacing")["transcripts"][0]["text"], "Hello world")

    def test_mix_pcm_and_mask_phone(self):
        a = struct.pack("<2h", 20000, -25000)
        b = struct.pack("<2h", 20000, -25000)
        self.assertEqual(struct.unpack("<2h", mix_pcm_s16le(a, b)), (32767, -32768))
        self.assertEqual(mask_phone("+15553334444"), "***-4444")


class SilentSupervisorMonitorTests(unittest.IsolatedAsyncioTestCase):
    async def test_empty_receive_cycle_exits_instead_of_spinning(self):
        class EmptyLive:
            async def receive(self):
                if False:
                    yield None

        transcriber = IsolatedTrackTranscriber(
            call_id="empty", party=SimpleNamespace(), speaker="caller",
            live=EmptyLive(), hub=SupervisorHub(transcripts_dir=None), terminated=asyncio.Event(),
        )
        with self.assertRaisesRegex(RuntimeError, "ended without a response"):
            await asyncio.wait_for(transcriber.receive_transcripts(), 1)

    async def test_mix_reconnect_discards_old_audio(self):
        hub = SupervisorHub(transcripts_dir=None)
        hub.start_call("reconnect", caller=None, callee=None)
        old = hub.subscribe_audio("reconnect", track="mix")
        hub.push_audio("reconnect", "caller", b"\x01\x00" * 960)
        hub.unsubscribe_audio("reconnect", "mix", old)
        self.assertEqual(hub._calls["reconnect"]._caller_buf, b"")
        fresh = hub.subscribe_audio("reconnect", track="mix")
        hub.push_audio("reconnect", "caller", b"\x02\x00" * 960)
        self.assertEqual(await asyncio.wait_for(fresh.get(), 1), b"\x02\x00" * 960)
        hub.end_call("reconnect")

    async def test_mix_paces_large_chunks_by_audio_duration(self):
        hub = SupervisorHub(transcripts_dir=None)
        hub.start_call("pace", caller=None, callee=None)
        queue = hub.subscribe_audio("pace", track="mix")
        frame = b"\x01\x00" * 3840  # 160 ms
        hub.push_audio("pace", "caller", frame)
        self.assertEqual(await asyncio.wait_for(queue.get(), 1), frame)
        first_at = asyncio.get_running_loop().time()
        hub.push_audio("pace", "caller", frame)
        self.assertEqual(await asyncio.wait_for(queue.get(), 1), frame)
        self.assertGreaterEqual(asyncio.get_running_loop().time() - first_at, 0.12)
        hub.end_call("pace")

    async def test_late_mix_track_does_not_replay_old_time_slot(self):
        hub = SupervisorHub(transcripts_dir=None)
        hub.start_call("jitter", caller=None, callee=None)
        queue = hub.subscribe_audio("jitter", track="mix")
        frame = b"\x01\x00" * 960
        hub.push_audio("jitter", "caller", frame)
        hub.push_audio("jitter", "callee", frame)
        await asyncio.wait_for(queue.get(), 1)
        hub.push_audio("jitter", "caller", frame)
        await asyncio.wait_for(queue.get(), 1)
        hub.push_audio("jitter", "callee", frame)
        self.assertEqual(hub._calls["jitter"]._callee_buf, b"")
        hub.end_call("jitter")

    async def test_transcript_write_runs_off_event_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            hub = SupervisorHub(transcripts_dir=Path(tmp))
            hub.start_call("threaded", caller=None, callee=None)
            writer_threads = []
            original_write = hub._append_transcript

            def record_write(path, line):
                writer_threads.append(threading.current_thread())
                original_write(path, line)

            with patch.object(hub, "_append_transcript", side_effect=record_write):
                hub.emit_transcript_fragment("threaded", "caller", "Hello", finished=True)
                await hub.flush_transcripts()
            self.assertTrue(writer_threads)
            self.assertIsNot(writer_threads[0], threading.current_thread())

    async def test_mix_drains_audio_burst_and_ended_listener_closes(self):
        hub = SupervisorHub(transcripts_dir=None)
        hub.push_audio("missing", "caller", b"\x01\x00")
        hub.start_call("burst", caller=None, callee=None)
        queue = hub.subscribe_audio("burst", track="mix")
        burst = b"\x01\x00" * 2400
        hub.push_audio("burst", "caller", burst)
        self.assertEqual(await asyncio.wait_for(queue.get(), 1), burst)
        hub.end_call("burst")
        self.assertIsNone(hub.subscribe_audio("burst", track="caller").get_nowait())

    async def test_isolated_caller_callee_transcription_is_strictly_silent(self):
        with tempfile.TemporaryDirectory() as tmp:
            hub = SupervisorHub(transcripts_dir=Path(tmp))
            caller_pcm = struct.pack("<4h", 100, 200, 300, 400)
            callee_pcm = struct.pack("<4h", 50, 60, 70, 80)
            call = FakeCall(caller_chunks=[caller_pcm], callee_chunks=[callee_pcm])

            done_count = 0

            async def mark_done():
                nonlocal done_count
                done_count += 1
                if done_count >= 2:
                    await call.trigger_hangup()

            caller_live = FakeLiveSession(
                [
                    _transcription_msg("Hi I need", finished=False, model_pcm=b"\x99\x00" * 8),
                    _transcription_msg(" help with billing.", finished=True),
                ],
                on_done=mark_done,
            )
            callee_live = FakeLiveSession(
                [_transcription_msg("Sure, let me check your account.", finished=True)],
                on_done=mark_done,
            )
            sessions = [caller_live, callee_live]

            @asynccontextmanager
            async def fake_connect_live(*, model, config):
                yield sessions.pop(0)

            caller_audio_q = hub.subscribe_audio(call.id, track="caller")
            callee_audio_q = hub.subscribe_audio(call.id, track="callee")
            event_q = hub.subscribe_events()

            with patch("monitor.connect_live", side_effect=fake_connect_live):
                await monitor_call(call, hub)

            self.assertEqual(call.commands, ["connect", "spy", "close"])
            self.assertEqual(call.sent_audio, [])
            self.assertEqual(caller_live.sent_audio, [caller_pcm])
            self.assertEqual(callee_live.sent_audio, [callee_pcm])

            # Audio fan-out delivered isolated PCM to each track subscriber before EOF sentinel.
            self.assertEqual(caller_audio_q.get_nowait(), caller_pcm)
            self.assertIsNone(caller_audio_q.get_nowait())
            self.assertEqual(callee_audio_q.get_nowait(), callee_pcm)
            self.assertIsNone(callee_audio_q.get_nowait())

            # Transcript history and persisted JSONL preserve speaker attribution.
            detail = hub.get_call(call.id)
            self.assertIsNotNone(detail)
            self.assertEqual(detail["status"], "ended")
            by_speaker = {t["speaker"]: t["text"] for t in detail["transcripts"]}
            self.assertEqual(by_speaker["caller"], "Hi I need help with billing.")
            self.assertEqual(by_speaker["callee"], "Sure, let me check your account.")

            jsonl_path = Path(tmp) / f"{call.id}.jsonl"
            lines = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(lines), 2)

            # Event stream emitted call_started, transcript updates, and call_ended.
            event_types = []
            while not event_q.empty():
                event_types.append(event_q.get_nowait()["type"])
            self.assertIn("call_started", event_types)
            self.assertIn("transcript", event_types)
            self.assertIn("call_ended", event_types)

    async def test_unanswered_connect_exits_without_spy_or_hub_entry(self):
        hub = SupervisorHub(transcripts_dir=None)
        call = FakeCall(
            connect_result=FakeCommandResult(False, error_code="CALL_UNANSWERED")
        )
        with patch("monitor.connect_live") as connect_mock:
            await monitor_call(call, hub)
            connect_mock.assert_not_called()
        self.assertEqual(call.commands, ["connect", "close"])
        self.assertEqual(hub.list_calls(), [])


class FastAPIServerTests(unittest.TestCase):
    def test_public_bind_is_rejected(self):
        from server import require_local_host

        require_local_host("127.0.0.1")
        require_local_host("::1")
        with self.assertRaises(ValueError):
            require_local_host("0.0.0.0")

    def test_rest_and_websocket_endpoints(self):
        try:
            from fastapi.testclient import TestClient
            from server import create_app
        except ImportError:
            self.skipTest("fastapi/httpx not installed in this environment")

        hub = SupervisorHub(transcripts_dir=None)
        hub.start_call("call-ws-1", caller="+15551112222", callee="+15559998888")
        hub.emit_transcript_fragment("call-ws-1", "caller", "Hello there", finished=True)

        app = create_app(hub)
        with TestClient(app) as client:
            self.assertEqual(client.get("/").status_code, 200)
            self.assertEqual(client.get("/static/styles.css").status_code, 200)
            self.assertEqual(client.get("/static/app.js").status_code, 200)

            calls_resp = client.get("/api/calls")
            self.assertEqual(calls_resp.status_code, 200)
            self.assertEqual(len(calls_resp.json()["calls"]), 1)

            with client.websocket_connect("/ws/supervisor") as ws:
                snap = ws.receive_json()
                self.assertEqual(snap["type"], "snapshot")
                self.assertEqual(snap["calls"][0]["call_id"], "call-ws-1")

                hub.emit_transcript_fragment("call-ws-1", "callee", "Welcome", finished=True)
                evt = ws.receive_json()
                self.assertEqual(evt["type"], "transcript")
                self.assertEqual(evt["entry"]["speaker"], "callee")
                self.assertEqual(evt["entry"]["text"], "Welcome")

            with client.websocket_connect("/ws/supervisor", headers={"origin": "https://testserver"}) as ws:
                self.assertEqual(ws.receive_json()["type"], "snapshot")

            pcm = struct.pack("<4h", 111, 222, 333, 444)
            with client.websocket_connect("/ws/audio/call-ws-1?track=caller") as audio_ws:
                hub.push_audio("call-ws-1", "caller", pcm)
                received = audio_ws.receive_bytes()
                self.assertEqual(received, pcm)

            pcm_a = struct.pack("<2h", 1000, -1000)
            pcm_b = struct.pack("<2h", 500, -500)
            with client.websocket_connect("/ws/audio/call-ws-1?track=mix") as mix_ws:
                hub.push_audio("call-ws-1", "caller", pcm_a)
                hub.push_audio("call-ws-1", "callee", pcm_b)
                mixed_bytes = mix_ws.receive_bytes()
                self.assertEqual(struct.unpack("<2h", mixed_bytes), (1500, -1500))

            hub.end_call("call-ws-1")
            from starlette.websockets import WebSocketDisconnect
            with self.assertRaises(WebSocketDisconnect):
                with client.websocket_connect("/ws/supervisor", headers={"origin": "https://other.example"}):
                    pass
            with self.assertRaises(WebSocketDisconnect):
                with client.websocket_connect("/ws/audio/call-ws-1"):
                    pass


if __name__ == "__main__":
    unittest.main()
