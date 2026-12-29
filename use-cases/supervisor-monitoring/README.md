# Live Transcript and Supervisor Monitoring

Silent real-time call monitoring and live transcription with **AgentDuet** (`agentduet==1.2.0b2`), **Gemini Live S2S** (`models/gemini-3.1-flash-live-preview`), and a **FastAPI / WebSocket** supervisor dashboard.

Incoming calls are bridged directly to the human agent via `call.connect()` and monitored silently via `call.spy()`. The monitor never injects audio into the call. Isolated `call.caller` and `call.callee` 24 kHz mono PCM tracks each stream to their own Gemini Live S2S session for speaker-accurate live transcription, while raw 24 kHz PCM streams over WebSockets to the browser's Web Audio player.

## Overview

- **Strictly silent monitoring**: `call.connect()` + `call.spy()` with zero `send_audio()`, `whisper()`, or `barge()` calls.
- **Isolated dual-track transcription**: Separate Gemini Live S2S sessions (`input_audio_transcription`) for `caller` and `callee` tracks guarantee clean speaker attribution even during overlapping speech.
- **FastAPI + WebSocket backend**: Streams JSON transcript/lifecycle events on `/ws/supervisor` and raw 24 kHz mono s16le PCM on `/ws/audio/{call_id}?track=mix|caller|callee`.
- **Supervisor dashboard**: Minimal white dashboard with live/recent call list, speaker filtering, transcript search, and a silent Web Audio 24 kHz PCM player (`Both`, `Caller`, or `Callee` track).
- **Transcript persistence**: Finalized turns are written to `data/transcripts/<call_id>.jsonl` with masked phone numbers.

**State flow:** `NEW` -> `call.connect()` -> `call.spy()` (silent dual-track transcription + PCM WebSocket fan-out) -> `call.close()` on exit

## Stack

| Piece | Choice |
|---|---|
| Telephony | `agentduet==1.2.0b2` (`connect`, `spy`, isolated `caller`/`callee` streams) |
| Live Transcription | Gemini Live S2S (`models/gemini-3.1-flash-live-preview`, `input_audio_transcription`) |
| Backend | FastAPI + Uvicorn WebSockets (`/ws/supervisor`, `/ws/audio/{call_id}`) |
| Browser Audio | Web Audio API 24 kHz mono `s16le` PCM player |

## Run

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill AGENTDUET_*, GEMINI_API_KEY
python main.py
```

Open `http://127.0.0.1:8080` in your browser, place a call to your connector number, and click **Listen live** to hear silent 24 kHz call audio alongside the live transcript.

The dashboard contains private call transcripts and audio. It binds only to a loopback address; use an authenticated reverse proxy if you need remote access.

## Offline tests

```bash
python -m unittest discover -s . -p "test_*.py" -v
```

## Gemini Live runtime

This example includes `gemini_runtime.py` in its own folder. Install the local
`requirements.txt` and run `python main.py` from this folder.
