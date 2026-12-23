"""Offline regressions: no dotenv files, credentials, or live calls."""
from __future__ import annotations

import asyncio
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from agentduet.call import CommandResult
from test_helpers import FakeCall, load_sample


class OutboundTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.feedback = load_sample('outbound-feedback')

    def test_feedback_validation_and_persistence(self):
        tools = self.feedback['tools']
        valid = {'comfort_rating': 3, 'on_time': False, 'driver_and_cleanliness': 'Clean'}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'feedback.jsonl'
            for invalid in ({}, {**valid, 'comfort_rating': 8}, {**valid, 'comfort_rating': True}, {**valid, 'on_time': 'false'}, {**valid, 'driver_and_cleanliness': ''}):
                result, record = tools.handle_record_feedback_tool('trip', 'offline-number', invalid, log_path=path)
                self.assertEqual(result['status'], 'error')
                self.assertIsNone(record)
            self.assertFalse(path.exists())
            result, record = tools.handle_record_feedback_tool('trip', 'offline-number', valid, log_path=path)
            self.assertEqual(result['status'], 'success')
            self.assertFalse(record.on_time)
            self.assertEqual(len(path.read_text().splitlines()), 1)

    def test_write_failure_never_reports_success(self):
        tools = self.feedback['tools']
        args = dict(trip_id='trip', passenger_phone='offline', args={'comfort_rating': 3, 'on_time': True, 'driver_and_cleanliness': 'Clean'})
        with patch.object(tools, 'save_feedback_record', side_effect=OSError('simulated disk failure')):
            result, record = tools.handle_record_feedback_tool(**args)
        self.assertEqual(result['status'], 'error')
        self.assertIsNone(record)

    async def test_rejected_dial_is_saved_as_rejected(self):
        main = self.feedback['main']
        tools = self.feedback['tools']
        call = FakeCall()
        call.dial.return_value = CommandResult(success=False, error_code='CALLER_ID_NOT_ALLOWED')
        sm = SimpleNamespace(open_session=AsyncMock(return_value=SimpleNamespace(make_call=AsyncMock(return_value=call))))
        @asynccontextmanager
        async def fake_connect(**kwargs):
            yield object()
        saved = []
        with patch.object(main, 'connect_live', fake_connect), patch.object(tools, 'save_feedback_record', side_effect=lambda record, **kw: saved.append(record)):
            record = await main.dial_passenger_for_feedback(sm, 'subscriber', 'offline')
        self.assertEqual(record.call_status, 'REJECTED')
        self.assertEqual(record.disposition, 'CALLER_ID_NOT_ALLOWED')
        self.assertIs(saved[0], record)
        call.disconnect.assert_awaited_once()

    async def test_hangup_returns_incomplete_not_completed(self):
        main = self.feedback['main']
        call = FakeCall()
        live = SimpleNamespace(send_realtime_input=AsyncMock())
        bridge = main.GeminiLiveFeedbackBridge(call, live, 'trip', 'offline')
        async def receiver():
            await bridge._on_hangup(None)
        bridge._from_model = receiver
        with patch.object(main, 'save_feedback_record') as save:
            record = await asyncio.wait_for(bridge.run(), 1)
        self.assertEqual(record.call_status, 'INCOMPLETE')
        self.assertEqual(record.disposition, 'CALL_ENDED')
        save.assert_called_once_with(record)

    async def test_bridge_failure_is_persisted_and_propagated(self):
        main = self.feedback['main']
        bridge = main.GeminiLiveFeedbackBridge(FakeCall(), SimpleNamespace(send_realtime_input=AsyncMock(side_effect=RuntimeError('setup failed'))), 'trip', 'offline')
        with patch.object(main, 'save_feedback_record') as save:
            with self.assertRaisesRegex(RuntimeError, 'setup failed'):
                await bridge.run()
        self.assertEqual(save.call_args.args[0].call_status, 'FAILED')


if __name__ == "__main__":
    unittest.main()
