"""Offline regressions: no dotenv files, credentials, or live calls."""
from __future__ import annotations

import asyncio
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from google.genai import types
from agentduet.call import CommandResult
from integrations.gemini_runtime import GeminiBridge, connect_live, finish_call, managed_call, outbound_status
from integrations.gemini_test_helpers import FakeCall


class RuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_missing_key_does_not_create_client(self):
        with patch.dict(os.environ, {}, clear=True), patch('google.genai.Client') as client:
            with self.assertRaisesRegex(ValueError, 'GEMINI_API_KEY'):
                async with connect_live(model='test', config={}):
                    self.fail('Should not connect')
            client.assert_not_called()

    async def test_connection_pins_version_and_closes_both_transports(self):
        client = MagicMock()
        aio = AsyncMock()
        client.aio = aio
        aio.__aenter__.return_value = aio
        session = object()
        connection = AsyncMock()
        connection.__aenter__.return_value = session
        aio.live = SimpleNamespace(connect=MagicMock(return_value=connection))
        with patch.dict(os.environ, {'GEMINI_API_KEY': 'offline-placeholder'}, clear=True), patch('google.genai.Client', return_value=client) as factory:
            async with connect_live(model='test', config={}) as live:
                self.assertIs(live, session)
        self.assertEqual(factory.call_args.kwargs['http_options'].api_version, 'v1beta')
        self.assertFalse(factory.call_args.kwargs['vertexai'])
        connection.__aexit__.assert_awaited_once()
        aio.__aexit__.assert_awaited_once()
        client.close.assert_called_once()

    async def test_call_cleanup_on_failed_handshake(self):
        call = FakeCall()
        with self.assertRaisesRegex(RuntimeError, 'handshake'):
            async with managed_call(call):
                raise RuntimeError('handshake')
        call.close.assert_awaited_once()

    async def test_cleanup_checks_falsy_command_result(self):
        call = FakeCall()
        call.disconnect.return_value = CommandResult(success=False, error_code='INVALID_COMMAND')
        with self.assertRaisesRegex(RuntimeError, 'INVALID_COMMAND'):
            await finish_call(call, disconnect=True)

    async def test_undialed_shell_closes_without_opening_voice_socket(self):
        from agentduet import CallState
        call = FakeCall()
        call.state = CallState.NEW
        await finish_call(call, disconnect=True)
        call.close.assert_awaited_once()
        call.disconnect.assert_not_awaited()

    async def test_hangup_during_disconnect_does_not_cancel_socket_cleanup(self):
        bridge = GeminiBridge()
        bridge._call = FakeCall()
        finished = asyncio.Event()
        async def disconnect():
            await bridge._on_hangup(None)
            await asyncio.sleep(0.01)
            finished.set()
            return CommandResult(success=True)
        bridge._call.disconnect.side_effect = disconnect
        bridge._turn_finished.set()
        bridge._request_end_call(disconnect=True)
        tasks = [asyncio.create_task(asyncio.Event().wait()) for _ in range(2)]
        await asyncio.wait_for(bridge._run_tasks(tasks), 1)
        self.assertTrue(finished.is_set())

    async def test_tool_request_clears_previous_turn_completion(self):
        bridge = GeminiBridge()
        bridge._turn_finished.set()
        bridge._observe_response(types.LiveServerMessage(tool_call=types.LiveServerToolCall(function_calls=[types.FunctionCall(id='offline-tool', name='end_call', args={})])))
        self.assertFalse(bridge._turn_finished.is_set())

    async def test_stream_failure_cancels_peer(self):
        bridge = GeminiBridge()
        bridge._call = FakeCall()
        stopped = asyncio.Event()
        started = asyncio.Event()
        async def peer():
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()
        async def fail():
            await started.wait()
            raise RuntimeError('stream failed')
        tasks = [asyncio.create_task(peer()), asyncio.create_task(fail())]
        with self.assertRaisesRegex(RuntimeError, 'stream failed'):
            await asyncio.wait_for(bridge._run_tasks(tasks), 1)
        self.assertTrue(stopped.is_set())
        self.assertTrue(all(t.done() for t in tasks))

    async def test_hangup_callback_does_not_cancel_its_caller(self):
        bridge = GeminiBridge()
        await bridge._on_hangup(None)
        self.assertFalse(asyncio.current_task().cancelling())
        self.assertTrue(bridge._hangup.is_set())

    async def test_external_cancellation_stops_all_streams(self):
        bridge = GeminiBridge()
        bridge._call = FakeCall()
        tasks = [asyncio.create_task(asyncio.Event().wait()) for _ in range(2)]
        runner = asyncio.create_task(bridge._run_tasks(tasks))
        await asyncio.sleep(0)
        runner.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await runner
        self.assertTrue(all(t.done() for t in tasks))

    async def test_closing_waits_for_late_audio_and_turn_end(self):
        bridge = GeminiBridge()
        bridge._call = FakeCall()
        bridge._closing_timeout = 0.5
        closing = asyncio.create_task(bridge._close_when_requested())
        bridge._request_end_call(disconnect=True)
        await asyncio.sleep(0)
        bridge._call.disconnect.assert_not_awaited()
        bridge._observe_response(types.LiveServerMessage(server_content=types.LiveServerContent(model_turn=types.Content(parts=[types.Part(inline_data=types.Blob(data=b'xx'))]))))
        await bridge._send_audio(b'xx')
        bridge._call.disconnect.assert_not_awaited()
        bridge._observe_response(types.LiveServerMessage(server_content=types.LiveServerContent(turn_complete=True)))
        await asyncio.wait_for(closing, 1)
        bridge._call.disconnect.assert_awaited_once()
        bridge._call.send_audio.assert_awaited_once()

    async def test_unknown_outcome_is_not_unanswered(self):
        self.assertEqual(outbound_status('CALLER_ID_NOT_ALLOWED'), 'REJECTED')
        self.assertEqual(outbound_status('CALL_BUSY'), 'BUSY')
        self.assertEqual(outbound_status('CALL_UNANSWERED'), 'UNANSWERED')
        self.assertEqual(outbound_status('PROVIDER_BROKEN'), 'FAILED')


if __name__ == "__main__":
    unittest.main()
