import asyncio
import logging
import os

from dotenv import load_dotenv
from google import genai

from agentduet import (
    CallAudioConfig,
    IncomingCallNotification,
    SessionManager,
    SessionManagerConfig,
    new_session_id,
)

from n8n_client import N8nLostItemClient
from lost_item_agent import (
    DEFAULT_VOICE,
    SAMPLE_RATE,
    LostItemVoiceAgent,
    build_gemini_config,
)

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Gemini Live Client
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
MODEL = os.getenv("GEMINI_LIVE_MODEL", "models/gemini-2.0-flash-exp")


async def main():
    load_dotenv()
    agentduet_api_key = os.getenv("AGENTDUET_API_KEY")
    connector_uuid = os.getenv("AGENTDUET_CONNECTOR_UUID")
    gemini_api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or GEMINI_API_KEY
    model = os.getenv("GEMINI_LIVE_MODEL") or MODEL
    n8n_client = N8nLostItemClient()

    if not agentduet_api_key or not connector_uuid:
        logger.warning(
            "AGENTDUET_API_KEY or AGENTDUET_CONNECTOR_UUID not set. "
            "Please configure your .env file with credentials from https://agentduet.com"
        )
        return

    if not gemini_api_key:
        logger.warning(
            "GEMINI_API_KEY not set. Gemini Live requires a Google AI Studio API key. "
            "Get one at https://aistudio.google.com"
        )
        return

    if not n8n_client.webhook_url:
        logger.error("N8N_LOST_ITEM_WEBHOOK_URL is required. Configure it in .env.")
        return

    genai_client = genai.Client(vertexai=False, api_key=gemini_api_key)

    # 24kHz audio configuration matching Gemini Live speech output
    config = SessionManagerConfig.create(
        api_key=agentduet_api_key,
        connector_uuid=connector_uuid,
        call_audio=CallAudioConfig(
            sample_rate=SAMPLE_RATE,
            buffer_size=1024 * 1024,  # 1MB buffer
        ),
    )

    gemini_live_config = build_gemini_config(voice_name=DEFAULT_VOICE)

    async with SessionManager(config) as sm:
        logger.info("AgentDuet connected: %s. Ready for lost-item reports.", sm.id)

        @sm.on_incoming_call
        async def on_call(noti: IncomingCallNotification):
            session = await sm.open_session(new_session_id(), noti.subscriber)
            call = await session.process_call(noti)
            caller_phone = str(getattr(call.caller, "address", call.caller) or "")
            logger.info("Incoming lost-item call %s", call.id)

            try:
                async with genai_client.aio.live.connect(
                    model=model,
                    config=gemini_live_config,
                ) as gemini_session:
                    result = await call.answer()
                    if not result:
                        logger.error(
                            "Failed to answer call %s: %s (%s)",
                            call.id,
                            result.error_message,
                            result.error_code,
                        )
                        return

                    agent = LostItemVoiceAgent(
                        call=call,
                        gemini_session=gemini_session,
                        n8n_client=n8n_client,
                        caller_phone=caller_phone,
                    )
                    logger.info("Lost-item voice agent active for call %s", call.id)
                    await agent.run()
            except Exception as e:
                logger.exception("Error processing call %s: %s", call.id, e)
            finally:
                try:
                    await call.close()
                except Exception:
                    logger.debug("Call %s already closed", call.id)
                logger.info("Call %s completed", call.id)

        await sm.run_forever()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Server stopped by user")
