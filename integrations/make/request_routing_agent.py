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

from make_client import MakeRoutingClient

logger = logging.getLogger(__name__)

SAMPLE_RATE = 24000
DEFAULT_VOICE = "Zephyr"

ROUTING_SYSTEM_INSTRUCTION = (
    "You answer inbound calls for a small business and help callers reach sales or support. "
    "Keep responses brief and natural for telephone speech. "
    "Ask for the caller's name, whether the request is for sales or support, a short description, "
    "and a contact phone number or email address. Caller ID may be available, but confirm a "
    "usable contact method with the caller. Summarize their request and ask permission to send "
    "it to the relevant team. Then call `route_customer_request`. "
    "Only say the team was notified when the tool returns status `routed` and "
    "notification_sent true. If the tool returns an error or a simulated result, explain that "
    "the request was not sent and offer to take the details again. "
    "Do not promise a response time or invent a case number."
)


def get_routing_tool_declarations() -> List[types.FunctionDeclaration]:
    """Return the Make request-routing tool declaration."""
    return [
        types.FunctionDeclaration(
            name="route_customer_request",
            description="Send a sales or support request to the corresponding team through Make.",
            parameters={
                "type": "object",
                "properties": {
                    "caller_name": {"type": "string", "description": "Caller's name."},
                    "caller_phone": {"type": "string", "description": "Confirmed callback number."},
                    "contact_email": {"type": "string", "description": "Optional contact email."},
                    "category": {"type": "string", "enum": ["sales", "support"]},
                    "request_summary": {"type": "string", "description": "Short summary for the team."},
                },
                "required": ["caller_name", "category", "request_summary"],
            },
        ),
    ]


def build_gemini_config(voice_name: str = DEFAULT_VOICE) -> types.LiveConnectConfig:
    """Build the Gemini Live configuration with speech and Make routing."""
    return types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice_name)
            )
        ),
        system_instruction=ROUTING_SYSTEM_INSTRUCTION,
        tools=[types.Tool(function_declarations=get_routing_tool_declarations())],
    )


class RequestRoutingVoiceAgent:
    """Connect AgentDuet and Gemini Live to Make request routing."""

    def __init__(
        self,
        call: Call,
        gemini_session: AsyncSession,
        make_client: MakeRoutingClient,
        caller_phone: str = "",
    ):
        self._call = call
        self._gemini = gemini_session
        self._make = make_client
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

        # Ask Gemini Live to deliver the opening phone greeting first.
        await self._gemini.send_client_content(
            turns=types.Content(
                role="user",
                parts=[
                    types.Part(
                        text=(
                            "A caller has connected. Greet them and ask whether they need "
                            "the sales or support team."
                        )
                    )
                ],
            ),
            turn_complete=True,
        )

        self._send_task = asyncio.create_task(self._stream_to_gemini())
        self._recv_task = asyncio.create_task(self._receive_from_gemini())

        done, pending = await asyncio.wait(
            (self._send_task, self._recv_task),
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        for task in done:
            if not task.cancelled():
                exc = task.exception()
                if exc and not self._terminated:
                    raise exc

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
        """Receives Gemini Live audio output and routes tool calls to Make.com."""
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
                        continue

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
        """Dispatch Gemini function calls to Make."""
        if tool_name == "route_customer_request":
            return await self._make.route_request(
                caller_name=str(args.get("caller_name") or ""),
                caller_phone=str(args.get("caller_phone") or self._caller_phone),
                contact_email=str(args.get("contact_email") or ""),
                category=str(args.get("category") or ""),
                request_summary=str(args.get("request_summary") or ""),
            )

        return {"error": f"Unknown tool: {tool_name}"}
