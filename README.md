# LLMWATCH

An LLM observability and evaluation platform, inspired by Langfuse. It wraps Groq chat calls with logging, cost and latency monitoring, Langfuse tracing, DeepEval quality scoring, and a RAG evaluation pipeline, with a Streamlit dashboard on top.

## Features

- `POST /chat`: calls Groq, measures latency, saves every request (success and error), maps Groq errors to 429/502/504
- `GET /requests`, `GET /requests/{request_id}`: request history with filtering and paging
- `GET /stats`: error rate, avg/min/max/P50/P95 latency, token totals, estimated cost, truncated answers
- Langfuse tracing: one trace per request, with the Groq call nested inside
- `POST /evaluate/{request_id}`: DeepEval answer relevancy and helpfulness, with a Groq model as judge
- RAG: `POST /rag/ask`, `POST /rag/evaluate/{request_id}`, `POST /rag/check` (faithfulness, contextual relevancy)
- Streamlit dashboard: overview charts, request browser, quality scores, playground

## Stack

Python 3.11, FastAPI, Uvicorn, Groq SDK, SQLite and SQLAlchemy, Pandas, Langfuse, DeepEval, Streamlit, Plotly.

## Setup

```
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
copy .env.example .env
```

Then edit `.env` and add your own keys.

## Run

API (terminal 1):

```
python -m uvicorn backend.main:app --reload
```

Dashboard (terminal 2):

```
python -m streamlit run dashboard/app.py
```

API docs: http://127.0.0.1:8000/docs

## Tests

The tests use a fake Groq client and a temporary database, so they are offline and free.

```
python -m pytest
```

## Cost note

Cost is an estimate from Groq's published per-token prices. It is `null` when the price for a model is unknown.