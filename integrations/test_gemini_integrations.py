"""Offline regressions: no dotenv files, credentials, or live calls."""
from __future__ import annotations

import asyncio
import unittest
from types import SimpleNamespace

from google.genai import types
from integrations.gemini_runtime import GeminiBridge
from integrations.gemini_test_helpers import FakeCall, ROOT


class IntegrationBridgeTests(unittest.IsolatedAsyncioTestCase):
    async def test_every_gemini_bridge_propagates_receive_failure(self):
        # Load the real bridge classes without starting optional frameworks,
        # reading dotenv files, or creating webhook/calendar/gateway clients.
        import ast
        import logging
        from google.genai import errors as genai_errors
        from agentduet import BufferFullError, CallClosedError
        from websockets import ConnectionClosed
        samples = {
            'use-cases/appointment-booking/main.py': 'GeminiBookingBridge',
            'integrations/make/hotel_reservation_agent.py': 'HotelReservationVoiceAgent',
            'integrations/n8n/restaurant_reservation_agent.py': 'RestaurantReservationVoiceAgent',
            'integrations/mcp/omnibank-servicing/main.py': 'McpAgentIntegration',
            'integrations/langgraph/order-tracking/main.py': 'GeminiOrderBridge',
            'integrations/openclaw/personal-agent/main.py': 'PersonalAgentBridge',
            'integrations/openclaw/after-hours-voicemail/main.py': 'VoicemailBridge',
        }
        async def broken_receive():
            raise RuntimeError('offline receive failure')
            yield
        for path, class_name in samples.items():
            with self.subTest(sample=path):
                tree = ast.parse((ROOT / path).read_text())
                node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
                isolated = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), node], type_ignores=[])
                ast.fix_missing_locations(isolated)
                ns = dict(GeminiBridge=GeminiBridge, asyncio=asyncio, types=types, genai_errors=genai_errors, BufferFullError=BufferFullError, CallClosedError=CallClosedError, ConnectionClosed=ConnectionClosed, logger=logging.getLogger('offline'))
                exec(compile(isolated, path, 'exec'), ns)
                bridge = object.__new__(ns[class_name])
                GeminiBridge.__init__(bridge)
                bridge._call = FakeCall()
                bridge._live = bridge._gemini = SimpleNamespace(receive=broken_receive)
                receive = getattr(bridge, '_from_model', None) or bridge._receive_from_gemini
                tasks = [asyncio.create_task(receive()), asyncio.create_task(asyncio.Event().wait())]
                with self.assertRaisesRegex(RuntimeError, 'offline receive failure'):
                    await asyncio.wait_for(bridge._run_tasks(tasks), 1)
                self.assertTrue(all(t.done() for t in tasks))


if __name__ == "__main__":
    unittest.main()
