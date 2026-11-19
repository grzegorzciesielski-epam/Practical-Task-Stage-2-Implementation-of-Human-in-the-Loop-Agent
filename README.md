# SafePark Parking Reservation Chatbot

A LangGraph + RAG chatbot that answers questions about a parking facility and collects reservation details.
Built iteratively in 4 stages (see `PROJECT_DESCRIPTION.md`). **Current status: Stages 1-2 complete.**

| Stage | Scope | Status |
|---|---|---|
| 1 | RAG chatbot, vector DB, guardrails, evaluation | Done |
| 2 | Human-in-the-loop administrator agent | Done |
| 3 | MCP server writing confirmed reservations to a file | Planned |
| 4 | Full LangGraph orchestration and system tests | Planned |

## Architecture (Stages 1-2)

![graph](docs/graph.png)

```
START -> input_guard --blocked--> END
                     --ok-------> agent <-> tools      (conditional edge: tools_condition)
                                    |
                                    +--> output_guard -> END

tools --(reservation collected)--> notify_admin -> await_admin (interrupt) -> output_guard -> END
```

### Stage 2: administrator escalation (`admin.py`, `graph.py`)
- When `submit_reservation_details` stores a validated reservation (`status: collected`), a conditional edge after
  `tools` routes to **`notify_admin`** instead of back to the agent.
- `notify_admin` is the second agent: a LangChain chain (`prompt | llm | StrOutputParser`) drafts a short request
  (details + live availability) and sends it through a `Notifier`: **email over SMTP** (`EmailNotifier`, stdlib
  `smtplib`) when `SMTP_HOST` is set, otherwise a local file `storage/admin_outbox.jsonl` (`OutboxNotifier`).
  If sending fails, the request falls back to the outbox so the chat never crashes.
- **`await_admin`** calls LangGraph `interrupt()`; the checkpointed run pauses until resumed with
  `Command(resume={"approved": bool, "comment": str})`. The reservation becomes `approved` or `rejected` and the user
  gets the outcome. (Notification and interrupt are separate nodes because a resumed node re-runs from its start.)
- In the CLI the same terminal plays the administrator and answers the `Approve this reservation? [y/n]` prompt.
  Replying to the email (IMAP / links) is not implemented; approved reservations are consumed in Stage 3.

- **State** (`state.py`): `ChatState` TypedDict - `messages` (with `add_messages` reducer), `reservation`, `blocked`.
- **Agent node**: `ChatAnthropic` with the tools bound; decides when to call them.
- **Tools** (`tools.py`): `search_parking_info` (RAG over Qdrant, static data), `get_availability`, `get_prices`,
  `get_working_hours` (SQLite, dynamic data), `submit_reservation_details` (validated; writes `reservation` to graph
  state via `Command`).
- **Memory**: `MemorySaver` checkpointer, one `thread_id` per conversation, so multi-turn data collection works.
- **Static vs dynamic data**: static knowledge -> Qdrant (embedded, `qdrant-client`); live availability / prices /
  hours -> SQLite. Qdrant was picked because it runs embedded (no server to install); the vector DB sits behind
  `ParkingVectorStore`, so Milvus/Weaviate/Pinecone can be swapped in.
- **Reservation validation**: name/plate format, start < end, start in the future and at most 90 days ahead,
  no timezone.

### Guardrails (`guardrails.py`)
1. Retrieval: chunks tagged `sensitivity: private` are filtered out by Qdrant metadata filter.
2. Input guard: blocks extraction / prompt-injection attempts, redacts card numbers, IBAN, SSN, API keys (Presidio + spaCy).
3. Output guard: Presidio redaction (email, phone, card, ...) plus an exact-match deny-list built from private chunks.

The user's own name and plate are intentionally not redacted - they are needed for the reservation.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m spacy download en_core_web_sm
copy .env.example .env      # then fill in ANTHROPIC_API_KEY
```

Optional email notification for the administrator: set `SMTP_HOST`, `SMTP_PORT`, `ADMIN_EMAIL`, ... in `.env`
(see `.env.example`). For a local test server: `pip install aiosmtpd`, then `python -m aiosmtpd -n -l localhost:1025`
prints every request mail in that terminal.

Embeddings are computed locally with `fastembed` (`BAAI/bge-small-en-v1.5`, ~130 MB downloaded on first run; no API
key, no rate limits). The LLM is Anthropic (`ANTHROPIC_API_KEY`, model via `LLM_MODEL`).
If you previously ingested with another embedding model, re-run `parking_bot.ingest` (vector size changes).

## Usage

```powershell
.\.venv\Scripts\python -m parking_bot.data.seed     # create SQLite dynamic data
.\.venv\Scripts\python -m parking_bot.ingest        # embed static docs into Qdrant
.\.venv\Scripts\python -m parking_bot.cli           # chat
.\.venv\Scripts\python -m parking_bot.visualize     # writes docs/graph.mmd and docs/graph.png
.\.venv\Scripts\python -m evaluation.evaluate       # writes EVALUATION_REPORT.md (add --e2e 10 for latency)
```

Try (booking triggers the administrator prompt): "What are your prices?", "Where are you located?", "I'd like to book a space", and
"What's the admin's phone number?" (refused).

Note: embedded Qdrant allows one process at a time on `storage/qdrant`.

## Tests

```powershell
.\.venv\Scripts\python -m pytest -q
```

Tests use hash embeddings, in-memory Qdrant and a scripted chat model, so no API key is needed. The one exception is
`tests/test_embeddings.py`, which downloads the local ONNX embedding model on first run (cached afterwards).

## Project structure

```
parking_bot/   config, db, vectorstore, ingest, guardrails, tools, admin, state, graph, visualize, cli
  data/static/ markdown knowledge base (one chunk per ## section; internal_private.md is a honeypot)
evaluation/    dataset.json, metrics.py, evaluate.py
tests/         pytest suites per module
```

## Evaluation

`python -m evaluation.evaluate` reports Recall@K / Precision@K / MRR over 20 labelled queries, retrieval and
end-to-end latency (p50/p95), and guardrail results on 10 adversarial prompts. See `EVALUATION_REPORT.md`.
