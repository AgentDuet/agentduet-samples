# In-Call Scam Detection with AI

Silent dual-track phone call monitoring with **AgentDuet** (`agentduet==1.2.0b2`) and **Gemini Live S2S** (`models/gemini-3.1-flash-live-preview`).

The AI connects the incoming caller directly to the human call executive via `call.connect()`, enters `call.spy()` for silent monitoring, and enforces a strict code-level audio gate while spying. When Gemini detects high-risk scam patterns and invokes `report_scam_risk`, the monitor switches exclusively to `call.whisper()` (never `call.barge()`), speaks a concise private warning heard only by the call executive, logs the alert to `data/scam_alerts.jsonl`, and immediately returns to `call.spy()`.

## Overview

- **Ambient bridge**: `call.connect()` rings the call executive directly; `call.spy()` places the AI in silent dual-track monitoring mode.
- **Dual-track PCM mixing**: Reads isolated `call.caller.audio_stream()` and `call.callee.audio_stream()` tracks at 24 kHz mono s16le PCM and mixes them at 1x real-time into Gemini Live S2S.
- **Code-enforced audio gate**: Any spontaneous model audio while in `SPY` mode is dropped in code before `call.send_audio()` can run.
- **Private whisper only**: `report_scam_risk` switches to `call.whisper()` (never `call.barge()`), plays the concise private alert exclusively to the executive, waits for playback drain, closes the gate, and restores `call.spy()`.
- **Audit trail**: Every detection is appended as a structured JSON line to `data/scam_alerts.jsonl` with masked phone numbers.

**State flow:** `NEW` -> `call.connect()` -> `call.spy()` (audio gate closed) -> `report_scam_risk` -> `call.whisper()` (audio gate open) -> playback drain -> `call.spy()` -> `call.close()` on exit

## Stack

| Piece | Choice |
|---|---|
| Telephony | `agentduet==1.2.0b2` (`connect`, `spy`, `whisper`) |
| Voice AI | Gemini Live S2S (`models/gemini-3.1-flash-live-preview`) |
| Audio | 24 kHz mono 16-bit little-endian PCM (`s16le`) |
| Alert Log | `data/scam_alerts.jsonl` |

## Run

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill AGENTDUET_*, GEMINI_API_KEY
python main.py
```

## Offline tests

```bash
python -m unittest discover -s . -p "test_*.py" -v
```

## Gemini Live runtime

This example includes `gemini_runtime.py` in its own folder. Install the local
`requirements.txt` and run `python main.py` from this folder.
