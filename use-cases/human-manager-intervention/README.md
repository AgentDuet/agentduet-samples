# Human Manager Intervention — Live Three-Way Barge-In

Real-time call monitoring and on-demand manager intervention built with **AgentDuet** (`agentduet==1.2.0b2`), **Gemini Live S2S** (`models/gemini-3.1-flash-live-preview`), and a **FastAPI / WebSocket** Manager Desk.

Incoming calls are bridged directly to the human agent via `call.connect()` and monitored silently in `call.spy()` with isolated caller and agent live transcripts plus escalation flagging. When a call escalates or needs senior input, a manager clicks **Join conversation** to execute `call.barge()` and speak openly with both participants simultaneously over full-duplex 24 kHz Web Audio PCM, then clicks **Leave conversation** to return silently to `call.spy()`.

## Overview

- **Silent oversight by default**: `call.connect()` + `call.spy()` with a code-enforced outbound audio gate that drops any manager microphone audio unless `BARGE` mode is active.
- **Isolated dual-track live transcription**: Independent Gemini Live S2S sessions (`input_audio_transcription`) transcribe `call.caller` and `call.callee` with exact speaker attribution and flag escalation cues in real time.
- **Instant three-way manager barge-in**: `POST /api/calls/{call_id}/barge` invokes `call.barge()` and opens full-duplex 24 kHz `s16le` PCM over `/ws/audio/{call_id}` so the manager speaks openly to both participants at once.
- **Clean return to spy mode**: `POST /api/calls/{call_id}/spy` closes the outbound audio gate, clears buffered playback (`call.clear_send_audio_buffer()`), and restores `call.spy()` without disrupting the call.
- **Audit logs**: Persists transcripts to `data/transcripts/<call_id>.jsonl` and barge-in intervention durations to `data/interventions.jsonl` with masked phone numbers.

**State flow:** `NEW` -> `call.connect()` -> `call.spy()` (silent oversight) -> manager joins -> `call.barge()` (full-duplex three-way audio) -> manager leaves -> `call.spy()` -> `call.close()` on exit

## Stack

| Piece | Choice |
|---|---|
| Telephony | `agentduet==1.2.0b2` (`connect`, `spy`, `barge`, `send_audio`, `clear_send_audio_buffer`) |
| Live Transcription | Gemini Live S2S (`models/gemini-3.1-flash-live-preview`, `input_audio_transcription`) |
| Backend | FastAPI + Uvicorn (`/api/calls/{id}/barge`, `/api/calls/{id}/spy`, `/ws/manager`, `/ws/audio/{id}`) |
| Browser Audio | Full-duplex Web Audio API 24 kHz mono `s16le` PCM playback + microphone capture |

## Run

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill AGENTDUET_*, GEMINI_API_KEY
python main.py
```

Open `http://127.0.0.1:8080`, watch live transcripts and escalation flags, and click **Join conversation** whenever a call needs senior manager input.

## Offline tests

```bash
python -m unittest discover -s . -p "test_*.py" -v
```

## Gemini Live runtime

This example includes `gemini_runtime.py` in its own folder. Install the local
`requirements.txt` and run `python main.py` from this folder.
