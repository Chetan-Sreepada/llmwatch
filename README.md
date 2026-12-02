<div align="center">

# LLMWATCH

**Observability and evaluation for LLM applications.**
Log every call, track latency, tokens and cost, trace with Langfuse, and score answer quality with DeepEval, including RAG faithfulness.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Groq](https://img.shields.io/badge/LLM-Groq-F55036)
![Langfuse](https://img.shields.io/badge/Tracing-Langfuse-0A66C2)
![DeepEval](https://img.shields.io/badge/Evals-DeepEval-6C47FF)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)

[Quickstart](#quickstart) · [API](#api-reference) · [Dashboard](#dashboard) · [Evaluation](#evaluation) · [Architecture](#architecture) · [Report a bug](https://github.com/Chetan-Sreepada/llmwatch/issues)

</div>

LLMWATCH sits between your application and an LLM provider (Groq). Every request is validated, sent to the model, measured, traced and saved, whether it succeeds or fails. A dashboard and a set of evaluation endpoints then answer the questions that matter in production: how slow is it, what does it cost, how often does it fail, are answers getting cut off, and are they actually good?

It is a learning project inspired by [Langfuse](https://github.com/langfuse/langfuse) and is not affiliated with it. Langfuse is used inside LLMWATCH as the tracing backend.

## Core features

- **Request monitoring.** `POST /chat` calls Groq, measures latency, and saves every request to SQLite, including failures. Groq errors are mapped to clear HTTP codes (429, 502, 504).
- **Stats.** `GET /stats` returns error rate, average, min, max, P50 and P95 latency (successful requests only, computed with Pandas), token totals, estimated cost, and a count of truncated answers.
- **Cost estimates.** Cost comes from Groq's published per-token prices and the token counts Groq reports. It is `null` when a model's price is unknown. Nothing is invented.
- **Truncation detection.** Every answer's `finish_reason` is stored. `length` means the model hit `max_tokens` and the answer was cut off.
- **Tracing with Langfuse.** One trace per request, with the Groq call nested inside as a generation that carries token usage and cost.
- **LLM-as-a-judge evaluation.** `POST /evaluate/{request_id}` scores a saved answer for relevancy and helpfulness with DeepEval, using a Groq model as the judge.
- **RAG evaluation.** A small built-in RAG pipeline (`POST /rag/ask`) is scored on the RAG triad: answer relevancy, faithfulness (no invented facts) and contextual relevancy (did retrieval find the right chunks).
- **Streamlit dashboard.** Overview charts, a request browser, quality scores, and a playground to send requests and score them in one click.
- **Offline test suite.** 76 pytest tests run against a fake Groq client and a temporary database, so they are fast and free.

<!--
Screenshots: add images to docs/screenshots/ and uncomment these lines.

![Overview](docs/screenshots/overview.png)
![Requests](docs/screenshots/requests.png)
![Quality](docs/screenshots/quality.png)
![Langfuse trace](docs/screenshots/langfuse-trace.png)
-->

## Architecture

```mermaid
flowchart LR
    Client["Client or Swagger UI"] --> API["FastAPI backend"]
    Dash["Streamlit dashboard"] --> API
    API --> Groq["Groq API: chat and DeepEval judge"]
    API --> Langfuse["Langfuse: traces"]
    API --> DB[("SQLite")]
    API --> KB["Keyword retriever and knowledge base"]
```

**Life of a `/chat` request**

1. The request body is validated (prompt length, `max_tokens`, temperature).
2. A Langfuse root span opens, and the Groq call runs as a nested generation.
3. Latency, token counts, `finish_reason` and estimated cost are measured.
4. The result is saved to SQLite. If Groq failed, the error is saved instead, and the HTTP status is mapped: 429 rate limit, 504 timeout, 502 for other Groq errors, 500 for a missing API key.
5. The response returns the answer, the measurements and the Langfuse `trace_id`.

**Life of a RAG request.** `POST /rag/ask` retrieves the best-matching chunks from a small knowledge base, answers using only those chunks, and saves the chunks next to the answer. `POST /rag/evaluate/{request_id}` then scores the answer against the same chunks.

## Quickstart

You need Python 3.11, a [Groq API key](https://console.groq.com), and a [Langfuse](https://cloud.langfuse.com) project (for tracing).

```
git clone https://github.com/Chetan-Sreepada/llmwatch.git
cd llmwatch
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
copy .env.example .env
```

On macOS or Linux, use `source venv/bin/activate` and `cp .env.example .env` instead.

Open `.env` and add your own keys (see [Configuration](#configuration)). Never commit this file. It is already in `.gitignore`.

Start the API (terminal 1):

```
python -m uvicorn backend.main:app --reload
```

Start the dashboard (terminal 2):

```
python -m streamlit run dashboard/app.py
```

- API docs (Swagger UI): http://127.0.0.1:8000/docs
- Dashboard: http://localhost:8501

The SQLite database (`database/llmwatch.db`) is created automatically on first run.

### Try it

In Swagger UI, or with PowerShell:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/chat -Method Post -ContentType "application/json" `
  -Body '{"prompt":"Explain what an API is in two sentences.","max_tokens":1024}'

Invoke-RestMethod http://127.0.0.1:8000/stats
```

Example `/stats` output:

```json
{
  "total_requests": 4,
  "successful_requests": 3,
  "failed_requests": 1,
  "error_rate_percent": 25.0,
  "avg_latency_ms": 898.17,
  "min_latency_ms": 261.45,
  "max_latency_ms": 1383.29,
  "p50_latency_ms": 1049.78,
  "p95_latency_ms": 1349.94,
  "total_prompt_tokens": 243,
  "total_completion_tokens": 1046,
  "total_tokens": 1289,
  "estimated_cost_usd": 0.00033203,
  "truncated_responses": 1
}
```

## API reference

| Method | Path | Description |
|---|---|---|
| GET | `/` , `/health` | Service status |
| POST | `/chat` | Send a prompt to Groq; saves the request and returns answer, latency, tokens, cost, `finish_reason`, `trace_id` |
| GET | `/requests` | Saved requests, newest first. Query: `limit`, `offset`, `status=success\|error` |
| GET | `/requests/{request_id}` | One saved request |
| GET | `/stats` | Aggregated latency, error, token and cost statistics |
| POST | `/evaluate/{request_id}` | Score a saved answer (answer relevancy, helpfulness) |
| GET | `/evaluations` | Saved scores, newest first. Query: `request_id`, `limit`, `offset` |
| GET | `/rag/documents` | The built-in knowledge base |
| POST | `/rag/ask` | Retrieve chunks and answer from them |
| POST | `/rag/evaluate/{request_id}` | Score a RAG answer on the RAG triad |
| POST | `/rag/check` | Score any question, answer and chunks you provide (nothing is saved) |

## Dashboard

| Tab | What it shows |
|---|---|
| Overview | Request, error, latency, token and cost cards, plus latency over time, status split, tokens per request and finish reasons |
| Requests | Filterable table; open any request to read its prompt, answer, error and Langfuse trace ID |
| Quality | Average score and pass rate per metric, score history, and a list of failed evaluations |
| Playground | Send a chat or RAG request and score it with one click |

The dashboard only talks to the API over HTTP, so it never touches the database directly.

## Evaluation

Scores run from 0 to 1 and pass at 0.5 or above. A Groq model acts as the judge through a custom DeepEval model class.

| Metric | Question it answers |
|---|---|
| `answer_relevancy` | Does the answer address the question? |
| `helpfulness` | Is the answer direct, correct and free of padding? |
| `rag_answer_relevancy` | Same as above, for RAG answers |
| `rag_faithfulness` | Does the answer only state things the retrieved chunks support? |
| `rag_contextual_relevancy` | Were the retrieved chunks relevant to the question? |

A hallucinated answer is the classic case: it can score high on relevancy and low on faithfulness. You can reproduce this with `POST /rag/check`, using a context that says "30 days" and an answer that says "90 days".

Each metric runs on its own, so a judge failure in one is recorded as an error on that metric and does not stop the others.

## Configuration

Set these in `.env` (copy `.env.example`).

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `GROQ_API_KEY` | yes | none | Your Groq API key |
| `GROQ_MODEL` | no | `openai/gpt-oss-20b` | Model used for chat and RAG |
| `GROQ_TIMEOUT` | no | `30` | Seconds before a Groq call times out |
| `JUDGE_MODEL` | no | `openai/gpt-oss-20b` | Model that grades answers |
| `LANGFUSE_PUBLIC_KEY` | for tracing | none | Langfuse project key |
| `LANGFUSE_SECRET_KEY` | for tracing | none | Langfuse project secret |
| `LANGFUSE_BASE_URL` | no | `https://cloud.langfuse.com` | Use `https://us.cloud.langfuse.com` for the US region |
| `LLMWATCH_DB_PATH` | no | `database/llmwatch.db` | Override the SQLite file location (the tests use this) |
| `LLMWATCH_API_URL` | no | `http://127.0.0.1:8000` | API address used by the dashboard |

**About the model.** The default model, `openai/gpt-oss-20b`, is a reasoning model: it spends tokens thinking before it answers. Use `max_tokens` of 1024 or more, or answers may come back empty with `finish_reason: "length"`. LLMWATCH counts these as truncated responses.

**About cost.** Prices live in `backend/pricing.py` (USD per 1M tokens). The default model is priced at 0.075 input and 0.30 output. To track another model, add its price there. Check Groq's pricing page, since prices change.

## Project structure

```
llmwatch/
├── backend/
│   ├── main.py          # FastAPI app and all endpoints
│   ├── config.py        # Settings from .env
│   ├── schemas.py       # Request and response models
│   ├── groq_client.py   # Groq call, latency, tokens, cost
│   ├── pricing.py       # Per-token prices and cost estimates
│   ├── tracing.py       # Langfuse tracing helpers
│   ├── judge.py         # Groq as a DeepEval judge model
│   ├── evaluator.py     # DeepEval metrics (quality and RAG triad)
│   └── rag.py           # Knowledge base, retrieval, prompt builder
├── database/
│   ├── db.py            # SQLAlchemy engine and session
│   └── models.py        # llm_requests, eval_results, rag_contexts
├── dashboard/
│   └── app.py           # Streamlit dashboard
├── tests/               # Offline pytest suite
├── .env.example
├── pytest.ini
└── requirements.txt
```

## Tests

The tests replace Groq with a fake client, switch tracing off, and give every test a fresh temporary database. They need no API keys and no network, and they cost nothing.

```
python -m pytest
```

They cover pricing, retrieval, `/chat` and its error mapping, request listing, exact `/stats` numbers, and the evaluation and RAG endpoints.

## Limitations

- **SQLite, no migrations.** Data is stored in a local file. If you change the table definitions during development, delete `database/llmwatch.db` and let it be recreated. Hosts with temporary storage will lose the data on restart.
- **Keyword retrieval.** RAG retrieval is simple keyword matching over a small knowledge base about a fictional store. It is not an embedding or vector search.
- **Judge bias.** By default the same model writes and grades answers, so scores can be generous. Set `JUDGE_MODEL` to a different model if you have access to one.
- **Judge calls are not tracked.** Evaluation calls go straight to Groq, so they do not appear in Langfuse and are not counted in `/stats` tokens or cost.
- **No authentication.** The API has no login. Do not expose it publicly as is.
- **Rate limits.** RAG evaluation makes around ten judge calls, which can hit Groq's per-minute limits on free tiers.

## Roadmap

- Docker setup and a hosted deployment
- Pinned dependency versions
- Push evaluation scores to Langfuse as scores on the trace
- Embedding-based retrieval

## Acknowledgements

Inspired by [Langfuse](https://github.com/langfuse/langfuse). Built with [FastAPI](https://fastapi.tiangolo.com), [Groq](https://groq.com), [DeepEval](https://github.com/confident-ai/deepeval), [Streamlit](https://streamlit.io) and [Plotly](https://plotly.com/python/).
