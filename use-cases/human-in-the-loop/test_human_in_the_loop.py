"""Offline unit tests for seamless human-in-the-loop warm handoff."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agentduet import CallClosedError
from gemini_runtime import GeminiBridge
from handoff_store import HandoffStore, mask_phone, normalize_handoff_args
from main import GeminiHumanInTheLoopBridge, HandoffPhase, handle_call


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
        call_id: str = "hitl-1",
        caller_chunks: list[bytes] | None = None,
        connect_result: FakeCommandResult | None = None,
        whisper_result: FakeCommandResult | None = None,
    ):
        self.id = call_id
        self.subscriber_id = "+15559990010"
        self.state = "LIVE"
        self._stop = asyncio.Event()
        self.caller = FakeParty("+15552223333", caller_chunks or [], self._stop)
        self.callee = FakeParty("+15559990010", [], self._stop)
        self._connect_result = (
            connect_result if connect_result is not None else FakeCommandResult(True)
        )
        self._whisper_result = (
            whisper_result if whisper_result is not None else FakeCommandResult(True)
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

    async def answer(self):
        self.commands.append("answer")
        return FakeCommandResult(True)

    async def whisper(self):
        self.commands.append("whisper")
        return self._whisper_result

    async def barge(self):
        self.commands.append("barge")
        raise AssertionError("Human-in-the-loop warm handoff must not call barge()")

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


def _audio_event(pcm: bytes, *, turn_complete: bool = False):
    part = SimpleNamespace(inline_data=SimpleNamespace(data=pcm))
    sc = SimpleNamespace(
        model_turn=SimpleNamespace(parts=[part]),
        interrupted=False,
        turn_complete=turn_complete,
    )
    return SimpleNamespace(tool_call=None, server_content=sc)


def _tool_event(call_id: str, name: str, args: dict):
    fc = SimpleNamespace(id=call_id, name=name, args=args)
    return SimpleNamespace(tool_call=SimpleNamespace(function_calls=[fc]), server_content=None)


class FakeLiveSession:
    def __init__(self, turns: list[list[object]], call: FakeCall):
        self._turns = list(turns)
        self._call = call
        self.tool_responses: list[object] = []
        self.inputs: list[object] = []
        self._tool_response_ready = asyncio.Event()

    async def send_realtime_input(self, **kwargs):
        self.inputs.append(kwargs)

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
        if not self._turns:
            await self._call.trigger_hangup()


class HumanInTheLoopTests(unittest.IsolatedAsyncioTestCase):
    async def test_empty_live_stream_fails_without_spinning(self):
        call = FakeCall()
        live = FakeLiveSession([], call)

        async def empty_receive():
            if False:
                yield None

        live.receive = empty_receive
        bridge = GeminiHumanInTheLoopBridge(call, live)
        with self.assertRaisesRegex(RuntimeError, "receive ended"):
            await asyncio.wait_for(bridge._from_model(), 1)

    async def test_failed_answer_disconnects_caller(self):
        call = FakeCall()

        async def failed_answer():
            call.commands.append("answer")
            return FakeCommandResult(False, error_code="ANSWER_FAILED")

        @asynccontextmanager
        async def live_session(**_kwargs):
            yield FakeLiveSession([], call)

        call.answer = failed_answer
        with patch("main.connect_live", live_session):
            with self.assertRaisesRegex(RuntimeError, "Failed to answer"):
                await handle_call(call)
        self.assertEqual(call.commands, ["answer", "disconnect", "close"])

    async def test_handoff_and_end_call_same_turn_keeps_human_connected(self):
        with tempfile.TemporaryDirectory() as tmp:
            call = FakeCall()
            live = FakeLiveSession([], call)
            bridge = GeminiHumanInTheLoopBridge(
                call, live, store=HandoffStore(path=Path(tmp) / "handoffs.jsonl")
            )
            calls = [
                SimpleNamespace(id="1", name="handoff_to_human", args={}),
                SimpleNamespace(id="2", name="end_call", args={}),
            ]
            await bridge._handle_tool_calls(calls)
            self.assertEqual(bridge.phase, HandoffPhase.WHISPER_BRIEFING)
            self.assertFalse(bridge._closing.is_set())
            self.assertEqual(call.commands, ["connect", "whisper"])

    async def test_call_closed_during_handoff_exits_without_handler_error(self):
        call = FakeCall()

        @asynccontextmanager
        async def live_session(**_kwargs):
            yield FakeLiveSession([], call)

        with patch("main.connect_live", live_session), patch.object(
            GeminiHumanInTheLoopBridge, "run", side_effect=CallClosedError("caller hung up")
        ):
            await handle_call(call)
        self.assertEqual(call.commands, ["answer", "close"])

    async def test_audio_send_hangup_sets_termination_before_stream_ends(self):
        call = FakeCall()
        live = FakeLiveSession([[_audio_event(b"audio")]], call)
        bridge = GeminiHumanInTheLoopBridge(call, live)
        with patch.object(bridge, "_send_audio", side_effect=CallClosedError("caller hung up")):
            await bridge._from_model()
        self.assertTrue(bridge._terminated)
        self.assertTrue(bridge._hangup.is_set())

    async def test_release_timeout_still_completes_teardown(self):
        call = FakeCall()

        async def timeout_close():
            raise asyncio.TimeoutError

        call.close = timeout_close
        bridge = GeminiHumanInTheLoopBridge(call, FakeLiveSession([], call))
        with self.assertLogs("human_in_the_loop", level="ERROR"):
            await bridge._release_to_humans(drain=False)
        self.assertTrue(bridge._terminated)
        self.assertEqual(bridge.phase, HandoffPhase.RELEASED)

    async def test_ai_failure_disconnects_unhanded_caller(self):
        call = FakeCall()

        @asynccontextmanager
        async def live_session(**_kwargs):
            yield FakeLiveSession([], call)

        with patch("main.connect_live", live_session), patch.object(
            GeminiHumanInTheLoopBridge, "run", side_effect=RuntimeError("AI failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "AI failed"):
                await handle_call(call)
        self.assertEqual(call.commands, ["answer", "disconnect", "close"])

    async def test_second_handoff_does_not_reconnect(self):
        with tempfile.TemporaryDirectory() as tmp:
            call = FakeCall()
            bridge = GeminiHumanInTheLoopBridge(
                call, FakeLiveSession([], call),
                store=HandoffStore(path=Path(tmp) / "handoffs.jsonl"), drain_timeout=0.01,
            )
            first, _ = await bridge._execute_handoff({})
            second, _ = await bridge._execute_handoff({})
            self.assertTrue(first["ok"])
            self.assertFalse(second["ok"])
            self.assertEqual(call.commands.count("connect"), 1)

    async def test_failed_whisper_releases_even_after_second_handoff_tool(self):
        with tempfile.TemporaryDirectory() as tmp:
            call = FakeCall(whisper_result=FakeCommandResult(False, error_code="WHISPER_FAILED"))
            live = FakeLiveSession([], call)
            bridge = GeminiHumanInTheLoopBridge(
                call, live, store=HandoffStore(path=Path(tmp) / "handoffs.jsonl")
            )
            calls = [SimpleNamespace(id=str(i), name="handoff_to_human", args={}) for i in range(2)]
            await bridge._handle_tool_calls(calls)
            self.assertEqual(call.commands, ["connect", "whisper", "close"])
            self.assertEqual(bridge.phase, HandoffPhase.RELEASED)

    def test_null_tool_arguments_use_fallbacks(self):
        normalized = normalize_handoff_args({"caller_name": None, "account_ref": None})
        self.assertEqual(normalized["caller_name"], "Caller")
        self.assertEqual(normalized["account_ref"], "unprovided")

    def test_closing_waits_for_new_turn(self):
        bridge = GeminiBridge()
        bridge._turn_finished.set()
        bridge._request_end_call(disconnect=True)
        self.assertFalse(bridge._turn_finished.is_set())

    def test_mask_phone(self):
        self.assertEqual(mask_phone("+15552223333"), "***-3333")
        self.assertEqual(mask_phone(None), "unknown")

    async def test_warm_handoff_connects_whispers_briefing_and_releases_via_close(self):
        with tempfile.TemporaryDirectory() as tmp:
            store_path = Path(tmp) / "handoffs.jsonl"
            store = HandoffStore(path=store_path)
            call = FakeCall(caller_chunks=[b"\x01\x00" * 16])

            greeting_pcm = b"\x11\x00" * 16
            briefing_pcm = b"\x22\x00" * 16
            turns = [
                [_audio_event(greeting_pcm, turn_complete=True)],
                [
                    _tool_event(
                        "fc-handoff",
                        "handoff_to_human",
                        {
                            "caller_name": "Maya Chen",
                            "account_ref": "ORD-8821",
                            "reason": "billing_waiver_exception",
                            "urgency": "high",
                            "issue_summary": "Duplicate charge on order ORD-8821 requiring manual fee waiver.",
                            "attempted_steps": ["Verified order ID", "Confirmed duplicate charge"],
                            "whisper_briefing": "Maya Chen on order ORD-8821 needs a manual fee waiver for a verified duplicate charge.",
                        },
                    ),
                    _audio_event(briefing_pcm, turn_complete=True),
                ],
            ]
            live = FakeLiveSession(turns, call)
            bridge = GeminiHumanInTheLoopBridge(call, live, store=store, drain_timeout=0.2)
            await bridge.run()

            # Must use connect -> whisper -> close (never disconnect or barge).
            self.assertEqual(call.commands, ["connect", "whisper", "close"])
            self.assertNotIn("disconnect", call.commands)
            self.assertEqual(call.sent_audio, [greeting_pcm, briefing_pcm])
            self.assertTrue(bridge.handed_off)
            self.assertEqual(bridge.phase, HandoffPhase.RELEASED)
            self.assertEqual(live.tool_responses[0].response["mode"], "whisper")

            entries = [json.loads(line) for line in store_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["caller_name"], "Maya Chen")
            self.assertEqual(entries[0]["caller"], "***-3333")
            self.assertEqual(entries[0]["human_agent"], "***-0010")
            self.assertEqual(entries[0]["status"], "handed_off")
            self.assertTrue(entries[0]["whisper_delivered"])

    async def test_unanswered_human_keeps_caller_with_ai(self):
        with tempfile.TemporaryDirectory() as tmp:
            store_path = Path(tmp) / "handoffs.jsonl"
            store = HandoffStore(path=store_path)
            call = FakeCall(
                connect_result=FakeCommandResult(False, error_code="CALL_UNANSWERED")
            )
            fallback_pcm = b"\x33\x00" * 16
            turns = [
                [
                    _tool_event(
                        "fc-handoff-2",
                        "handoff_to_human",
                        {
                            "caller_name": "Jordan",
                            "reason": "empathy_escalation",
                            "urgency": "normal",
                            "issue_summary": "Caller requested a human specialist.",
                            "whisper_briefing": "Jordan requested a specialist.",
                        },
                    ),
                    _audio_event(fallback_pcm, turn_complete=True),
                ]
            ]
            live = FakeLiveSession(turns, call)
            bridge = GeminiHumanInTheLoopBridge(call, live, store=store, drain_timeout=0.2)
            await bridge.run()

            self.assertEqual(call.commands, ["connect"])
            self.assertFalse(bridge.handed_off)
            self.assertEqual(bridge.phase, HandoffPhase.AI_ACTIVE)
            self.assertEqual(call.sent_audio, [fallback_pcm])
            self.assertFalse(live.tool_responses[0].response["ok"])
            self.assertEqual(live.tool_responses[0].response["error_code"], "CALL_UNANSWERED")

            entry = json.loads(store_path.read_text(encoding="utf-8").strip())
            self.assertEqual(entry["status"], "human_unavailable")
            self.assertFalse(entry["whisper_delivered"])


if __name__ == "__main__":
    unittest.main()
