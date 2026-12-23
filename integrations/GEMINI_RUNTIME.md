# Gemini sample runtime

The Gemini Live examples in `use-cases/` and `integrations/` share
[`gemini_runtime.py`](gemini_runtime.py). Run each example from its existing directory as before.
Keep `integrations/gemini_runtime.py` when copying or deploying an example. Python 3.11 or newer is required.

The runtime:

- Explicitly selects the Gemini Developer API's `v1beta` Live endpoint.
- Creates the client only when connecting, after checking for an API key, and
  closes both SDK transports when the session ends.
- Stops both audio streams if either fails, or the call hangs up.
- Keeps receiving Gemini audio after an end-call tool request. It waits for the
  closing turn and queued playback before ending the call, with bounded timeouts.
- Checks unsuccessful call close/disconnect results and cleans up on early returns
  and setup failures. An outbound shell that has not been dialed is closed locally.

Pipecat manages its own Gemini client; its Live configuration pins
`v1beta` directly. Ordinary text-generation Gemini clients do not need this Live
endpoint setting.

Google's [Live examples](https://github.com/google-gemini/gemini-live-api-examples)
document the explicit API version. Pipecat exposes
[`http_options`](https://reference-server.pipecat.ai/en/latest/api/pipecat.services.google.gemini_live.llm.html)
for configuring its Gemini Live client.

## Outbound results

The feedback and document-collection examples preserve the provider's exact
disposition while classifying it:

| Disposition | Status |
| --- | --- |
| `CALL_UNANSWERED`, `TIMEOUT` | `UNANSWERED` |
| `CALL_BUSY` | `BUSY` |
| `CALLER_ID_NOT_ALLOWED`, `CALL_REJECTED` | `REJECTED` |
| Unrecognized dial failure | `FAILED` |

`CALLER_ID_NOT_ALLOWED` requires an authorized `AGENTDUET_SUBSCRIBER` for the
configured account and connector. Changing application code cannot authorize it.
The sample reports the rejection and exits unsuccessfully; it does not retry it
or describe it as an unanswered call.

Feedback/acknowledgment tool arguments are validated. Missing answers are not
replaced with positive defaults, and storage errors are returned to Gemini as
errors. The returned record is the actual saved result, including incomplete
surveys. A generic hangup event is recorded as `CALL_ENDED`, rather than assuming
the remote party initiated it.

## Offline verification

From the repository root, using an environment with `agentduet`, `google-genai`,
and `python-dotenv` installed:

```bash
python -m unittest discover -s integrations -p 'test_gemini_*.py' -v
python -m unittest discover -s use-cases/outbound-feedback -p 'test_gemini_*.py' -v
```

The tests disable dotenv loading, supply only fake credentials, mock network
connections and telephony, and write test records only to temporary directories.
They do not dial numbers, send messages, or invoke external booking services.

## Environment troubleshooting

`ModuleNotFoundError: No module named '_socket'` indicates a broken Python
installation or virtual environment. It is not a missing pip dependency. Check
the interpreter and recreate the virtual environment using a working Python
installation if necessary. Do not copy virtual environments between Python
installations; reinstall the sample's `requirements.txt` instead.
