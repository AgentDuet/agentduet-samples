"""Offline unit tests for human manager intervention, barge-in audio gate, and escalation."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agentduet import CallClosedError
from escalation import detect_escalation
from gemini_runtime import GeminiBridge
from hub import InterventionHub, mask_phone, mix_pcm_s16le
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
        call_id: str = "mgr-call-1",
        caller_chunks: list[bytes] | None = None,
        callee_chunks: list[bytes] | None = None,
        connect_result: FakeCommandResult | None = None,
        barge_result: FakeCommandResult | None = None,
    ):
        self.id = call_id
        self.subscriber_id = "+15559990020"
        self.state = "LIVE"
        self._stop = asyncio.Event()
        self.caller = FakeParty("+15554445555", caller_chunks or [], self._stop)
        self.callee = FakeParty("+15559990020", callee_chunks or [], self._stop)
        self._connect_result = (
            connect_result if connect_result is not None else FakeCommandResult(True)
        )
        self._barge_result = (
            barge_result if barge_result is not None else FakeCommandResult(True)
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

    async def barge(self):
        self.commands.append("barge")
        return self._barge_result

    async def send_audio(self, data: bytes):
        self.sent_audio.append(data)

    async def clear_send_audio_buffer(self):
        self.commands.append("clear_buffer")
        return FakeCommandResult(True)

    async def close(self):
        self.commands.append("close")
        self._stop.set()
        return FakeCommandResult(True)


def _tx_event(text: str, *, finished: bool = True):
    sc = SimpleNamespace(
        input_transcription=SimpleNamespace(text=text, finished=finished),
        model_turn=None,
        turn_complete=finished,
    )
    return SimpleNamespace(tool_call=None, server_content=sc)


class FakeLiveSession:
    def __init__(self, events: list[object], on_done=None):
        self._events = list(events)
        self._on_done = on_done

    async def send_realtime_input(self, **kwargs):
        return None

    async def receive(self):
        for event in self._events:
            yield event
            await asyncio.sleep(0)
        self._events.clear()
        if self._on_done:
            await self._on_done()
        await asyncio.Event().wait()


class EscalationAndAudioTests(unittest.TestCase):
    def test_escalation_detection_rules(self):
        sig = detect_escalation("caller", "This is unacceptable, let me speak to a manager now.")
        self.assertIsNotNone(sig)
        self.assertEqual(sig.category, "manager_requested")
        self.assertEqual(sig.severity, "critical")

        self.assertIsNone(detect_escalation("caller", "Thanks for checking my invoice."))

    def test_pcm_mix_and_mask(self):
        a = struct.pack("<2h", 30000, -30000)
        b = struct.pack("<2h", 10000, -10000)
        self.assertEqual(struct.unpack("<2h", mix_pcm_s16le(a, b)), (32767, -32768))
        self.assertEqual(mask_phone("+15554445555"), "***-5555")


class ManagerInterventionFlowTests(unittest.IsolatedAsyncioTestCase):
    async def test_split_pcm_sample_keeps_mixer_aligned(self):
        hub = InterventionHub(interventions_path=None, transcripts_dir=None)
        call = FakeCall()
        hub.start_call(call.id, caller=None, callee=None, controller=call)
        queue = hub.subscribe_audio(call.id)
        hub.push_audio(call.id, "caller", b"\x34")
        self.assertEqual(hub._calls[call.id]._caller_buf, b"")
        hub.push_audio(call.id, "caller", b"\x12\x78\x56")
        self.assertEqual(await asyncio.wait_for(queue.get(), 1), b"\x34\x12\x78\x56")
        hub.end_call(call.id)

    async def test_call_closed_in_transcriber_stops_bridge_cleanly(self):
        class ClosedParty:
            async def audio_stream(self):
                raise CallClosedError("caller hung up")
                yield b""

        bridge = GeminiBridge()
        transcriber = IsolatedTrackTranscriber(
            call_id="closed", party=ClosedParty(), speaker="caller",
            live=FakeLiveSession([]), hub=InterventionHub(interventions_path=None, transcripts_dir=None),
            terminated=bridge._hangup,
        )
        await asyncio.wait_for(bridge._run_tasks([asyncio.create_task(transcriber.stream_to_model())]), 1)
        self.assertTrue(bridge._hangup.is_set())

    async def test_mix_paces_bursts_and_discards_late_track(self):
        hub = InterventionHub(interventions_path=None, transcripts_dir=None)
        call = FakeCall()
        hub.start_call(call.id, caller=None, callee=None, controller=call)
        queue = hub.subscribe_audio(call.id, track="mix")
        burst = b"\x01\x00" * 3840  # 160 ms
        hub.push_audio(call.id, "caller", burst)
        self.assertEqual(await asyncio.wait_for(queue.get(), 1), burst)
        first_at = asyncio.get_running_loop().time()
        hub.push_audio(call.id, "caller", burst)
        self.assertEqual(await asyncio.wait_for(queue.get(), 1), burst)
        self.assertGreaterEqual(asyncio.get_running_loop().time() - first_at, 0.12)
        hub.end_call(call.id)

    async def test_late_mix_audio_does_not_replay_prior_slot(self):
        hub = InterventionHub(interventions_path=None, transcripts_dir=None)
        call = FakeCall()
        hub.start_call(call.id, caller=None, callee=None, controller=call)
        queue = hub.subscribe_audio(call.id)
        frame = b"\x01\x00" * 960
        hub.push_audio(call.id, "caller", frame)
        hub.push_audio(call.id, "callee", frame)
        await asyncio.wait_for(queue.get(), 1)
        hub.push_audio(call.id, "caller", frame)
        await asyncio.wait_for(queue.get(), 1)
        hub.push_audio(call.id, "callee", frame)
        self.assertEqual(hub._calls[call.id]._callee_buf, b"")
        hub.end_call(call.id)

    async def test_hangup_during_barge_keeps_call_ended(self):
        hub = InterventionHub(interventions_path=None, transcripts_dir=None)
        call = FakeCall()
        hub.start_call(call.id, caller=None, callee=None, controller=call)
        entered, release = asyncio.Event(), asyncio.Event()

        async def slow_barge():
            entered.set()
            await release.wait()
            return True

        call.barge = slow_barge
        task = asyncio.create_task(hub.start_barge(call.id))
        await entered.wait()
        hub.end_call(call.id)
        release.set()
        self.assertEqual(await task, (False, "CALL_CLOSED"))
        self.assertEqual(hub.get_call(call.id)["mode"], "spy")

    async def test_audio_subscription_after_end_closes_and_reconnect_discards_stale_mix(self):
        hub = InterventionHub(interventions_path=None, transcripts_dir=None)
        call = FakeCall()
        hub.start_call(call.id, caller=None, callee=None, controller=call)
        queue = hub.subscribe_audio(call.id)
        hub.push_audio(call.id, "caller", b"\x01\x00" * 100)
        hub.unsubscribe_audio(call.id, "mix", queue)
        self.assertEqual(hub._calls[call.id]._caller_buf, b"")
        hub.end_call(call.id)
        self.assertIsNone(hub.subscribe_audio(call.id).get_nowait())

    async def test_mix_drains_audio_burst(self):
        hub = InterventionHub(interventions_path=None, transcripts_dir=None)
        call = FakeCall()
        hub.start_call(call.id, caller=call.caller.value, callee=call.callee.value, controller=call)
        queue = hub.subscribe_audio(call.id, track="mix")
        burst = b"\x01\x00" * 2400  # 100 ms, larger than one mixer frame
        hub.push_audio(call.id, "caller", burst)
        self.assertEqual(await asyncio.wait_for(queue.get(), 1), burst)
        hub.end_call(call.id)

    async def test_barge_gate_and_spy_restore_with_audit_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            interventions_path = Path(tmp) / "interventions.jsonl"
            hub = InterventionHub(
                interventions_path=interventions_path,
                transcripts_dir=Path(tmp) / "transcripts",
            )
            call = FakeCall()
            hub.start_call(call.id, caller=call.caller.value, callee=call.callee.value, controller=call)

            mic_pcm_1 = struct.pack("<4h", 100, 200, 300, 400)
            mic_pcm_2 = struct.pack("<4h", 500, 600, 700, 800)

            # While in SPY mode, manager mic audio is gated out.
            self.assertFalse(await hub.inject_manager_audio(call.id, mic_pcm_1))
            self.assertEqual(call.sent_audio, [])
            self.assertEqual(hub.gated_outbound_chunks, 1)

            # Manager joins conversation -> call.barge() opens outbound audio gate.
            ok, err = await hub.start_barge(call.id, manager_name="Elena")
            self.assertTrue(ok)
            self.assertIsNone(err)
            self.assertEqual(call.commands, ["barge"])

            self.assertTrue(await hub.inject_manager_audio(call.id, mic_pcm_2))
            self.assertEqual(call.sent_audio, [mic_pcm_2])
            self.assertEqual(hub.injected_outbound_chunks, 1)

            # Manager leaves conversation -> buffer cleared, call.spy() restored, gate closed.
            ok, err = await hub.return_to_spy(call.id, manager_name="Elena")
            self.assertTrue(ok)
            self.assertIsNone(err)
            self.assertEqual(call.commands, ["barge", "clear_buffer", "spy"])

            self.assertFalse(await hub.inject_manager_audio(call.id, mic_pcm_1))
            self.assertEqual(call.sent_audio, [mic_pcm_2])

            records = [
                json.loads(line)
                for line in interventions_path.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual([r["action"] for r in records], ["barge_started", "barge_ended"])
            self.assertEqual(records[0]["manager"], "Elena")
            self.assertEqual(records[0]["caller"], "***-5555")

    async def test_monitor_call_flags_escalation_from_isolated_transcript(self):
        with tempfile.TemporaryDirectory() as tmp:
            hub = InterventionHub(
                interventions_path=Path(tmp) / "interventions.jsonl",
                transcripts_dir=Path(tmp) / "transcripts",
            )
            call = FakeCall(caller_chunks=[b"\x01\x00" * 8], callee_chunks=[b"\x02\x00" * 8])
            done_count = 0

            async def done():
                nonlocal done_count
                done_count += 1
                if done_count >= 2:
                    await call.trigger_hangup()

            sessions = [
                FakeLiveSession(
                    [_tx_event("I want to speak to a manager right away.")],
                    on_done=done,
                ),
                FakeLiveSession([_tx_event("I understand your concern.")], on_done=done),
            ]

            @asynccontextmanager
            async def fake_connect_live(*, model, config):
                yield sessions.pop(0)

            with patch("monitor.connect_live", side_effect=fake_connect_live):
                await monitor_call(call, hub)

            detail = hub.get_call(call.id)
            self.assertIsNotNone(detail)
            self.assertEqual(detail["escalation"]["category"], "manager_requested")
            self.assertEqual(call.commands, ["connect", "spy", "close"])


class ManagerFastAPITests(unittest.TestCase):
    def test_rest_barge_spy_and_full_duplex_audio_ws(self):
        from fastapi.testclient import TestClient
        from server import create_app

        hub = InterventionHub(interventions_path=None, transcripts_dir=None)
        call = FakeCall(call_id="mgr-ws-1")
        hub.start_call(call.id, caller=call.caller.value, callee=call.callee.value, controller=call)

        token = "test-token-" * 4
        app = create_app(hub, access_token=token)
        with TestClient(app) as client:
            self.assertEqual(client.get("/").status_code, 200)
            self.assertEqual(client.get("/static/styles.css").status_code, 200)
            self.assertEqual(client.get("/static/app.js").status_code, 200)
            self.assertEqual(client.get("/api/calls").status_code, 401)
            self.assertEqual(client.get("/api/calls", headers={b"authorization": b"B\xe9arer bad"}).status_code, 401)
            self.assertEqual(client.post("/api/calls/mgr-ws-1/barge").status_code, 401)
            self.assertEqual(call.commands, [])
            from starlette.websockets import WebSocketDisconnect
            with self.assertRaises(WebSocketDisconnect):
                with client.websocket_connect("/ws/audio/mgr-ws-1?track=caller"):
                    pass
            with client.websocket_connect("/ws/manager", subprotocols=[f"manager-auth.{token}"]) as ws:
                self.assertEqual(ws.accepted_subprotocol, f"manager-auth.{token}")
                self.assertEqual(ws.receive_json()["type"], "snapshot")
            auth = {"Authorization": f"Bearer {token}"}

            # Switch to barge via REST.
            resp = client.post("/api/calls/mgr-ws-1/barge", json={"manager_name": "Alex"}, headers=auth)
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(resp.json()["call"]["mode"], "barge")
            self.assertEqual(call.commands, ["barge"])

            # Full-duplex WebSocket: downlink call audio + uplink manager mic PCM -> call.send_audio.
            downlink_pcm = struct.pack("<4h", 10, 20, 30, 40)
            uplink_pcm = struct.pack("<4h", 1000, 2000, 3000, 4000)
            with client.websocket_connect("/ws/audio/mgr-ws-1?track=caller", subprotocols=[f"manager-auth.{token}"]) as ws:
                ws.send_bytes(uplink_pcm)
                hub.push_audio("mgr-ws-1", "caller", downlink_pcm)
                self.assertEqual(ws.receive_bytes(), downlink_pcm)

            self.assertEqual(call.sent_audio, [uplink_pcm])

            # Return to silent spy via REST.
            resp2 = client.post("/api/calls/mgr-ws-1/spy", json={"manager_name": "Alex"}, headers=auth)
            self.assertEqual(resp2.status_code, 200)
            self.assertEqual(resp2.json()["call"]["mode"], "spy")
            self.assertEqual(call.commands, ["barge", "clear_buffer", "spy"])


if __name__ == "__main__":
    unittest.main()
