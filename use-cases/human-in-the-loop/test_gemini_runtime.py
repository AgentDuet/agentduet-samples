"""Offline checks for this example's local Gemini runtime."""

import asyncio
import os
import unittest
from unittest.mock import patch

from agentduet import CallClosedError
from gemini_runtime import GeminiBridge, connect_live, finish_call


class GeminiRuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_call_closed_stops_peer_without_error(self):
        bridge = GeminiBridge()

        async def peer():
            await asyncio.Event().wait()

        async def hangup():
            raise CallClosedError("caller hung up")

        tasks = [asyncio.create_task(peer()), asyncio.create_task(hangup())]
        await asyncio.wait_for(bridge._run_tasks(tasks), 1)
        self.assertTrue(all(task.done() for task in tasks))

    async def test_cleanup_timeout_is_logged_without_masking_call_result(self):
        class SlowCall:
            state = "LIVE"

            async def close(self):
                raise asyncio.TimeoutError

        with self.assertLogs("gemini_runtime", level="ERROR"):
            await finish_call(SlowCall())

    async def test_no_key_fails_before_client_creation(self):
        with patch.dict(os.environ, {}, clear=True), patch("google.genai.Client") as client:
            with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
                async with connect_live(model="offline", config={}):
                    pass
            client.assert_not_called()

    async def test_failed_stream_cancels_peer(self):
        bridge = GeminiBridge()

        async def peer():
            await asyncio.Event().wait()

        async def fail():
            raise RuntimeError("offline stream failure")

        tasks = [asyncio.create_task(peer()), asyncio.create_task(fail())]
        with self.assertRaisesRegex(RuntimeError, "offline stream failure"):
            await asyncio.wait_for(bridge._run_tasks(tasks), 1)
        self.assertTrue(all(task.done() for task in tasks))

if __name__ == "__main__":
    unittest.main()
