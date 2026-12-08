# Route sales and support calls with Make

An AgentDuet voice agent collects a caller's name, contact method, and request. Gemini Live classifies the request as sales or support. Make routes it to the corresponding team inbox and returns confirmation only after the email module succeeds.

## Test in stages

1. **Offline Python tests** (no accounts or messages):

   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   python test_make_integration.py
   ```

2. **Make webhook and email**: follow [scenario_setup.md](scenario_setup.md). Copy `.env.example` to `.env` and set `MAKE_ROUTING_WEBHOOK_URL`. Run the smoke tests:

   ```bash
   python smoke_test.py --live --category sales
   python smoke_test.py --live --category support
   ```

   Each command sends **one real test email**. Confirm the sales and support messages reach the corresponding test inboxes. The smoke test fails if Make does not return the expected route and email confirmation.

3. **Phone call**: add the AgentDuet connector and Gemini API credentials to `.env`, then run `python main.py` and call the connector's number. Try one sales request and one support request. The agent should only say the team was notified after Make confirms the email was sent.

The repository includes a Make builder recipe, not an importable blueprint. An email connection and two test inboxes are required for the live webhook test. Offline tests use a simulated HTTP transport and do not send email.

## Webhook contract

Request fields: `caller_name`, `caller_phone`, `contact_email`, `category` (`sales` or `support`), and `request_summary`. At least one contact method is required. A successful response is `{"status":"routed","department":"sales","notification_sent":true}` (or `support`). The Python client treats any other response as an error.

Files: [request_routing_agent.py](request_routing_agent.py) handles the voice conversation; [make_client.py](make_client.py) sends the webhook; [main.py](main.py) starts the AgentDuet bridge.
