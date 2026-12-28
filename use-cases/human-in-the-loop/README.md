# Human in the Loop — Seamless AI-to-Human Warm Handoff

Voice support agent built with **AgentDuet** (`agentduet==1.2.0b2`) and **Gemini Live S2S** (`models/gemini-3.1-flash-live-preview`) that resolves routine inquiries directly and seamlessly hands complex or empathetic requests over to a live human agent with full conversation context.

When the AI triggers `handoff_to_human`, it bridges the live human agent into the active call via `call.connect()`, switches to `call.whisper()` to speak a concise private summary exclusively to the human agent so the caller never has to repeat themselves, logs the structured context to `data/handoffs.jsonl`, and calls `call.close()` to step away while the caller and human agent stay connected.

## Overview

- **AI-first resolution**: Answers incoming calls via `call.answer()` and converses over 24 kHz Gemini Live S2S.
- **Warm handoff without repetition**: `handoff_to_human` bridges the live human agent (`call.connect()`), privately briefs them via `call.whisper()`, and releases the AI via `call.close()` (never `disconnect()`).
- **Graceful fallback**: If the human agent does not answer (`CALL_UNANSWERED`), the caller stays on the line and the AI apologizes and continues helping.
- **Handoff audit trail**: Writes structured handoff summaries with masked phone numbers to `data/handoffs.jsonl`.

**State flow:** `NEW` -> `call.answer()` (`LIVE`) -> `handoff_to_human` -> `call.connect()` -> `call.whisper()` (private briefing) -> playback drain -> `call.close()` (caller + human stay connected)

## Stack

| Piece | Choice |
|---|---|
| Telephony | `agentduet==1.2.0b2` (`answer`, `connect`, `whisper`, `close`) |
| Voice AI | Gemini Live S2S (`models/gemini-3.1-flash-live-preview`) |
| Audio | 24 kHz mono 16-bit little-endian PCM (`s16le`) |
| Handoff Log | `data/handoffs.jsonl` |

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
