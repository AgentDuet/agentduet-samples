# Human Manager Intervention

This example bridges a caller to a human agent with AgentDuet, transcribes both sides with Gemini Live, and flags escalation cues. A manager can listen silently, click **Join conversation** to call `call.barge()` and speak to both parties, then click **Leave conversation** to gate the microphone and restore `call.spy()`.

The dashboard plays 24 kHz PCM audio. Masked-phone intervention records go to `data/interventions.jsonl`; transcripts go to `data/transcripts/`.

## Run

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill AGENTDUET_*, GEMINI_API_KEY
# add MANAGER_ACCESS_TOKEN before starting the dashboard
python main.py
```

Generate a separate token with `python -c 'import secrets; print(secrets.token_urlsafe(32))'`, add it as `MANAGER_ACCESS_TOKEN` in `.env`, and paste it when the dashboard prompts. Open `http://127.0.0.1:8080`. Run offline tests with `python -m unittest discover -s . -p "test_*.py" -v`.
