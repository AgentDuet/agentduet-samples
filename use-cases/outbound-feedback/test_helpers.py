"""Offline regressions. No dotenv files, real credentials, or live calls are used."""
from __future__ import annotations

import asyncio
import importlib.util
import os
import sys
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from google.genai import types
from agentduet.call import CommandResult

from gemini_runtime import GeminiBridge, connect_live, finish_call, managed_call, outbound_status

ROOT = Path(__file__).resolve().parents[2]


def load_sample(folder):
    directory = ROOT / 'use-cases' / folder
    loaded = {}
    # Import with dotenv disabled and fake/empty environment. Preserve other tests' modules.
    with patch.dict(os.environ, {}, clear=True), patch('dotenv.load_dotenv', return_value=False), patch('google.genai.Client', side_effect=AssertionError('Client created during import')):
        with patch.dict(sys.modules), patch.object(sys, 'path', [str(directory), *sys.path]):
            for name in ('tools', 'prompts', 'main'):
                spec = importlib.util.spec_from_file_location(name, directory / f'{name}.py')
                module = importlib.util.module_from_spec(spec)
                sys.modules[name] = module
                spec.loader.exec_module(module)
                loaded[name] = module
    return loaded


class FakeCall:
    def __init__(self):
        self.id = 'offline-call'
        self.callback = None
        self.send_audio = AsyncMock()
        self.get_send_audio_buffer_size = AsyncMock(return_value=0)
        self.close = AsyncMock(return_value=CommandResult(success=True))
        self.disconnect = AsyncMock(return_value=CommandResult(success=True))
        self.dial = AsyncMock(return_value=CommandResult(success=True))
        self.clear_send_audio_buffer = AsyncMock()
        self.callee = self.caller = SimpleNamespace(audio_stream=self.audio_stream)

    def on_hangup(self, callback):
        self.callback = callback

    async def audio_stream(self):
        await asyncio.Event().wait()
        yield b''
