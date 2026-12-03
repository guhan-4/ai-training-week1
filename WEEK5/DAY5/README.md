# Gemini Chat Application

A small FastAPI chat application with a browser frontend, Gemini responses, SQLite/PostgreSQL persistence, streaming, session history, API-key authentication, rate limiting, and per-session usage tracking.

## Architecture

- `app/main.py` defines the FastAPI routes, SQLAlchemy models, Gemini adapter, rate limiter, and server-sent event (SSE) stream.
- `frontend/index.html` is a static HTML/JavaScript client served by FastAPI.
- `tests/test_app.py` tests the API using an in-memory SQLite database and a mocked LLM; the suite does not call Gemini.
- Messages and session usage are stored in the database. The LLM request uses saved session history, limited to `HISTORY_WINDOW` messages.
- A SHA-256 hash of each API key is used for database-backed rolling-window rate-limit records; the raw key is not stored there.
- User message content is limited to 32,000 characters to bound prompt size and model usage.

## Requirements and setup

Python 3.10+ is recommended. Run these commands in PowerShell from `WEEK5\DAY5`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

If `.env` already exists, do not overwrite it; update the required settings in that file instead. Set a private `API_KEY` and a database URL. The example uses SQLite for local development:

```dotenv
API_KEY=replace-with-a-long-random-secret
DATABASE_URL=sqlite:///./chat.db
```

The Gemini adapter reads `GEMINI_API_KEY` and optionally `GEMINI_MODEL` from `WEEK5\DAY3\.env` (or from the Day 5 `.env`). Set up your own Gemini API key there; never commit either `.env` file. PostgreSQL can be used by setting `DATABASE_URL` to a valid SQLAlchemy PostgreSQL URL and ensuring that database is running.

The checked-in [.env.example](.env.example) contains safe local defaults and no Gemini credential. Its token prices are estimates: verify and adjust them for the selected Gemini model before relying on cost totals.

## Run the application

From `WEEK5\DAY5`, with the virtual environment active and configuration set:

```powershell
python TASK3.py
```

Open <http://127.0.0.1:8000/> and enter the configured `API_KEY` in the settings field. Alternatively, start the API with:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Run the Task 4 test and coverage check with `python TASK4.py`.

## API

All API routes require the `X-API-Key` header. The browser UI at `/` prompts for the key and sends it with API requests.

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/sessions` | Create a session; returns its ID. |
| `GET` | `/sessions` | List sessions and their usage totals. |
| `GET` | `/sessions/{id}/messages` | Load saved messages and session token/cost totals. |
| `DELETE` | `/sessions/{id}` | Delete a session and its messages. |
| `POST` | `/sessions/{id}/messages` | Send a message and receive a complete JSON reply. |
| `POST` | `/sessions/{id}/chat` | Send a message and receive a progressive SSE reply, followed by usage and `[DONE]`. |

Both chat endpoints share a per-API-key rolling rate limit. Defaults are 20 messages per 3600 seconds. A rejected request returns HTTP 429 with `{"detail":"Rate limit exceeded"}` and a `Retry-After` header. See `.env.example` for all configurable settings.

## Tests and coverage

The tests cover API-key auth (including fail-closed configuration), session isolation, exact 20/21 rate-limit behavior across sessions, streaming and persisted usage, Gemini adapter behavior using mocks, and CORS.

```powershell
python -m coverage run --source=app -m pytest -q
python -m coverage report --fail-under=80
```

The coverage command exits unsuccessfully if the `app` package falls below 80%. Tests use fake LLM responses and do not require a live Gemini key or PostgreSQL.

## Five-minute demo outline

Use your own API key and a demo database. Start the server and open the UI:

1. **0:00-0:45 - Create a session:** enter the API key, create a new session, and show it in the session list.
2. **0:45-1:45 - Stream a reply:** ask a short question and point out that the answer appears progressively.
3. **1:45-2:30 - Reload history:** refresh the session list or reopen the session and show that both messages persist.
4. **2:30-3:15 - Show usage:** point out the session's input/output token counts and estimated cost.
5. **3:15-4:15 - Demonstrate rate limiting:** for a quick live demo, set `RATE_LIMIT_MAX_MESSAGES=2` in the local `.env`, restart the server, and send three messages with the same API key. The third request should return 429 and a `Retry-After` header. Restore the normal limit afterward. The automated test verifies the configured 20th request succeeds and the 21st is rejected across sessions.
6. **4:15-5:00 - Explain resilience and cost controls** using the answers below.

The live Gemini demonstration can incur usage charges. The quick rate-limit demonstration above makes at most two successful LLM calls before rejection.

### What if the LLM is down?

Transient Gemini API errors (HTTP 429 and 5xx) are retried up to three times. If the request still fails, the API reports a friendly error; non-streaming calls return HTTP 502, while streaming calls emit an SSE `error` event. A user message is retained for diagnosis/history, but a failed or partial assistant response is not saved as a completed answer.

### How do you control cost?

The app limits each API key to a configurable number of messages per rolling window, sends only the configured sliding history window to Gemini, and records token usage and estimated cost per session. Set the supported model and per-million-token prices carefully, monitor usage, and lower the rate limit or history window as needed. Cost totals are estimates based on the configured prices, not a billing statement.
