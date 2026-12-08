import asyncio
import logging
from typing import Any, Dict, List, Optional

from agentduet import (
    BufferFullError,
    Call,
    CallClosedError,
)
from google.genai import errors as genai_errors
from google.genai import types
from google.genai.live import AsyncSession
from websockets import ConnectionClosed

from n8n_client import N8nLostItemClient

logger = logging.getLogger(__name__)

SAMPLE_RATE = 24000
DEFAULT_VOICE = "Aoede"

LOST_ITEM_SYSTEM_INSTRUCTION = (
    "You handle lost-item reports for a venue by phone. Keep responses brief and caring. "
    "Ask for the caller's name, a callback number, a description of the item, where it was "
    "last seen, and when it was last seen. Confirm the details with the caller before calling "
    "`report_lost_item`. Only say the report was recorded and give a case ID if the tool returns "
    "status `recorded` with a case_id. Otherwise explain that the report was not saved. "
    "Never claim the item has been found, promise a recovery time, or invent a case ID."
)


def get_lost_item_tool_declarations() -> List[types.FunctionDeclaration]:
    """Return the n8n lost-item tool declaration."""
    return [
        types.FunctionDeclaration(
            name="report_lost_item",
            description="Save a lost-item report in n8n and return its case ID.",
            parameters={
                "type": "object",
                "properties": {
                    "contact_name": {"type": "string", "description": "Name of the person reporting."},
                    "contact_phone": {"type": "string", "description": "Confirmed callback number."},
                    "item_description": {"type": "string", "description": "Description of the lost item."},
                    "last_seen_location": {"type": "string", "description": "Where the item was last seen."},
                    "last_seen_at": {"type": "string", "description": "When the item was last seen."},
                },
                "required": ["contact_name", "contact_phone", "item_description", "last_seen_location", "last_seen_at"],
            },
        ),
    ]


def build_gemini_config(voice_name: str = DEFAULT_VOICE) -> types.LiveConnectConfig:
    """Build the Gemini Live configuration with speech and n8n reporting."""
    return types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice_name)
            )
        ),
        system_instruction=LOST_ITEM_SYSTEM_INSTRUCTION,
        tools=[types.Tool(function_declarations=get_lost_item_tool_declarations())],
    )


class LostItemVoiceAgent:
    """Connect AgentDuet and Gemini Live to n8n lost-item reporting."""

    def __init__(
        self,
        call: Call,
        gemini_session: AsyncSession,
        n8n_client: N8nLostItemClient,
        caller_phone: str = "",
    ):
        self._call = call
        self._gemini = gemini_session
        self._n8n = n8n_client
        self._caller_phone = caller_phone
        self._send_task: Optional[asyncio.Task] = None
        self._recv_task: Optional[asyncio.Task] = None
        self._terminated = False

    async def _on_hangup(self, _evt: Any) -> None:
        """Cleans up audio tasks and Gemini session on call hangup."""
        logger.info("Call %s hangup event received", self._call.id)
        self._terminated = True
        try:
            await self._gemini.close()
        except Exception:
            pass

        for task in (self._send_task, self._recv_task):
            if task:
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    logger.debug("Ignored task cleanup error on call %s hangup", self._call.id)

    async def run(self) -> None:
        """Starts bidirectional audio streaming between AgentDuet and Gemini Live."""
        self._call.on_hangup(self._on_hangup)

        # Ask Gemini Live to deliver the opening greeting first.
        await self._gemini.send_client_content(
            turns=types.Content(
                role="user",
                parts=[
                    types.Part(
                        text=(
                            "The caller has just connected on the phone line. "
                            "Greet them and ask what item they have lost."
                        )
                    )
                ],
            ),
            turn_complete=True,
        )

        self._send_task = asyncio.create_task(self._stream_to_gemini())
        self._recv_task = asyncio.create_task(self._receive_from_gemini())

        await asyncio.gather(self._send_task, self._recv_task, return_exceptions=True)

    async def _stream_to_gemini(self) -> None:
        """Pipes incoming caller audio chunks from AgentDuet to Gemini Live."""
        try:
            async for chunk in self._call.caller.audio_stream():
                if self._terminated:
                    break
                await self._gemini.send_realtime_input(
                    audio=types.Blob(
                        data=chunk,
                        mime_type=f"audio/pcm;rate={SAMPLE_RATE}",
                    )
                )
        except ConnectionClosed:
            pass
        except Exception as e:
            if not self._terminated:
                logger.exception("Error streaming caller audio to Gemini: %s", e)

    async def _receive_from_gemini(self) -> None:
        """Receives Gemini Live audio output and routes tool calls to n8n."""
        try:
            while not self._terminated:
                async for response in self._gemini.receive():
                    if self._terminated:
                        return

                    # Handle tool calls triggered by the LLM
                    if response.tool_call:
                        responses = []
                        for fc in response.tool_call.function_calls:
                            args = dict(fc.args or {})
                            logger.info("LLM triggered tool: %s", fc.name)
                            tool_result = await self.dispatch_tool(fc.name, args)
                            responses.append(
                                types.FunctionResponse(
                                    id=fc.id,
                                    name=fc.name,
                                    response=tool_result,
                                )
                            )
                        await self._gemini.send_tool_response(function_responses=responses)
                        continue

                    server_content = response.server_content
                    if not server_content:
                        continue

                    # Handle caller barge-in / interruption: flush buffer instantly
                    if server_content.interrupted:
                        logger.debug("Caller interrupted agent: clearing audio buffer")
                        await self._call.clear_send_audio_buffer()
                        break

                    # Pipe synthesized model voice back to caller telephone
                    if server_content.model_turn:
                        for part in server_content.model_turn.parts or []:
                            if part.inline_data and isinstance(part.inline_data.data, bytes):
                                try:
                                    await self._call.send_audio(part.inline_data.data)
                                except BufferFullError:
                                    logger.warning("Send audio buffer full, dropping chunk")
                                except CallClosedError:
                                    return
        except (ConnectionClosed, genai_errors.APIError):
            logger.debug("Gemini session closed normally")
        except asyncio.CancelledError:
            raise
        except CallClosedError:
            logger.debug("Telephone call closed by caller")
        except Exception as e:
            if not self._terminated:
                logger.exception("Error receiving from Gemini: %s", e)

    async def dispatch_tool(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """Dispatches Gemini function calls directly to the n8n webhook."""
        if tool_name == "report_lost_item":
            return await self._n8n.report_item(
                contact_name=str(args.get("contact_name") or ""),
                contact_phone=str(args.get("contact_phone") or self._caller_phone),
                item_description=str(args.get("item_description") or ""),
                last_seen_location=str(args.get("last_seen_location") or ""),
                last_seen_at=str(args.get("last_seen_at") or ""),
            )

        return {"error": f"Unknown tool: {tool_name}"}
