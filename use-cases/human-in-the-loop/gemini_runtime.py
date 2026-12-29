"""Gemini Live connection and call lifecycle helpers.

This module never loads dotenv files or creates clients during import.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
from contextlib import asynccontextmanager
from typing import Any

logger = logging.getLogger(__name__)


@asynccontextmanager
async def connect_live(*, model: str, config: Any):
    """Use the Live endpoint explicitly and close both SDK transports."""
    from google import genai
    from google.genai import types

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError("Set GEMINI_API_KEY or GOOGLE_API_KEY before starting Gemini Live")
    client = genai.Client(
        vertexai=False,
        api_key=api_key,
        http_options=types.HttpOptions(api_version="v1beta"),
    )
    try:
        async with client.aio.live.connect(model=model, config=config) as live:
            yield live
    finally:
        aclose = getattr(client.aio, "aclose", None)
        if callable(aclose):
            await aclose()
        close = getattr(client, "close", None)
        if callable(close):
            close()


async def finish_call(call: Any, *, disconnect: bool = False) -> None:
    """Check operational failures as well as raised cleanup errors."""
    from agentduet import CallClosedError, CallState

    if getattr(call, "state", None) == CallState.NEW:
        # Closing an undialed shell is local. disconnect() would open its voice
        # socket unnecessarily after, for example, a failed Gemini handshake.
        disconnect = False
    command = call.disconnect if disconnect else call.close
    try:
        result = await asyncio.wait_for(command(), timeout=15)
    except CallClosedError:
        return
    except asyncio.TimeoutError:
        logger.error("Call %s timed out during cleanup", "disconnect" if disconnect else "close")
        return
    if result is not None and not result:
        code = getattr(result, "error_code", None) or "UNKNOWN"
        raise RuntimeError(f"Call {'disconnect' if disconnect else 'close'} failed ({code})")


@asynccontextmanager
async def managed_call(call: Any, *, disconnect: bool = False):
    """Clean up on success, setup failure, early return, and cancellation."""
    primary_error: BaseException | None = None
    try:
        yield call
    except BaseException as exc:
        primary_error = exc
        raise
    finally:
        try:
            await finish_call(call, disconnect=disconnect)
        except Exception as exc:
            # Keep the original failure; never log SDK URLs or credential-bearing headers.
            logger.error("Call cleanup failed (%s)", type(exc).__name__)
            if disconnect:
                try:
                    await finish_call(call)
                except Exception as fallback:
                    logger.error("Fallback call close failed (%s)", type(fallback).__name__)
            if primary_error is None:
                raise


def outbound_status(code: str) -> str:
    """Keep configuration/provider failures distinct from unanswered calls."""
    return {
        "CALL_UNANSWERED": "UNANSWERED",
        "TIMEOUT": "UNANSWERED",
        "CALL_BUSY": "BUSY",
        "CALL_REJECTED": "REJECTED",
        "CALLER_ID_NOT_ALLOWED": "REJECTED",
    }.get(code, "FAILED")


class GeminiBridge:
    """Supervise both audio directions and a nonblocking closing sequence."""

    def __init__(self) -> None:
        self._terminated = False
        self._tasks: list[asyncio.Task] = []
        self._hangup = asyncio.Event()
        self._closing = asyncio.Event()
        self._turn_finished = asyncio.Event()
        self._disconnect_on_end = False
        self._playback_until = 0.0
        self._closing_timeout = 10.0
        self._closing_command_started = False

    async def _on_hangup(self, _evt: Any) -> None:
        # SDK callbacks can run inside close()/disconnect(). Do not await or
        # cancel the command's task from this callback.
        self._terminated = True
        self._hangup.set()

    def _observe_response(self, response: Any) -> None:
        if response.tool_call:
            # A previous turn's completion must not end a new tool/closing turn.
            self._turn_finished.clear()
        content = response.server_content
        if content is None:
            return
        if content.model_turn:
            self._turn_finished.clear()
        if content.interrupted:
            self._playback_until = 0.0
        if content.turn_complete:
            self._turn_finished.set()

    async def _send_audio(self, data: bytes) -> None:
        await self._call.send_audio(data)
        # Gemini output is mono signed 16-bit PCM at 24 kHz. Track playback
        # duration too: an empty SDK buffer can mean bytes were sent, not heard.
        now = asyncio.get_running_loop().time()
        self._playback_until = max(now, self._playback_until) + len(data) / 48000

    def _request_end_call(self, *, disconnect: bool = False) -> None:
        if not self._closing.is_set():
            self._disconnect_on_end = disconnect
            # The tool-call turn may already be complete; wait for the goodbye turn.
            self._turn_finished.clear()
            self._closing.set()

    async def _close_when_requested(self) -> None:
        await self._closing.wait()
        try:
            await asyncio.wait_for(self._turn_finished.wait(), self._closing_timeout)
        except asyncio.TimeoutError:
            logger.warning("Timed out waiting for Gemini's closing turn")
        from agentduet import CallClosedError

        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._closing_timeout
        while loop.time() < deadline and not self._terminated:
            remaining = max(0.05, deadline - loop.time())
            try:
                size = self._call.get_send_audio_buffer_size()
                if inspect.isawaitable(size):
                    size = await asyncio.wait_for(size, timeout=remaining)
            except CallClosedError:
                self._terminated = True
                break
            except asyncio.TimeoutError:
                logger.warning("Timed out waiting for closing audio playback")
                break
            if size == 0 and loop.time() >= self._playback_until:
                break
            await asyncio.sleep(0.05)
        else:
            if not self._terminated:
                logger.warning("Timed out waiting for closing audio playback")
        if not self._terminated:
            self._closing_command_started = True
            await finish_call(self._call, disconnect=self._disconnect_on_end)
            self._terminated = True

    async def _run_tasks(self, tasks: list[asyncio.Task]) -> None:
        """Stop the peer stream when either stream fails, ends, or is cancelled."""
        from agentduet import CallClosedError

        self._tasks = tasks
        closing = asyncio.create_task(self._close_when_requested())
        hangup = asyncio.create_task(self._hangup.wait())
        watched = [*tasks, closing, hangup]
        primary_error: BaseException | None = None
        try:
            done, _ = await asyncio.wait(watched, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                if not task.cancelled():
                    try:
                        task.result()
                    except CallClosedError:
                        self._terminated = True
                        return
            if not self._terminated:
                raise RuntimeError("Audio stream ended before the call was terminated")
        except BaseException as exc:
            primary_error = exc
            raise
        finally:
            self._terminated = True
            for task in watched:
                # A successful SDK close can emit hangup before it finishes
                # closing its socket. Let that bounded command finish.
                if not task.done() and not (task is closing and self._closing_command_started):
                    task.cancel()
            results = await asyncio.gather(*watched, return_exceptions=True)
            if primary_error is None:
                for result in results:
                    if isinstance(result, Exception):
                        raise result
