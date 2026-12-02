from datetime import datetime

import httpx
import pytest
from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    RateLimitError,
)

from backend.config import DEFAULT_MODEL


def _req():
    return httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


def _resp(status: int):
    return httpx.Response(status, request=_req())


ERROR_CASES = [
    pytest.param(lambda: RateLimitError("rate limited", response=_resp(429), body=None), 429, id="rate-limit"),
    pytest.param(lambda: AuthenticationError("bad key", response=_resp(401), body=None), 502, id="bad-key"),
    pytest.param(lambda: APITimeoutError(request=_req()), 504, id="timeout"),
    pytest.param(lambda: APIConnectionError(request=_req()), 502, id="connection"),
    pytest.param(lambda: APIStatusError("server broke", response=_resp(500), body=None), 502, id="other-groq-error"),
]


# ---------- basic endpoints ----------


def test_home(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["status"] == "Running"


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "healthy"


# ---------- POST /chat ----------


def test_chat_success(client):
    r = client.post("/chat", json={"prompt": "Explain what an API is.", "max_tokens": 1024})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "Fake answer."
    assert body["finish_reason"] == "stop"
    assert body["prompt_tokens"] == 80
    assert body["completion_tokens"] == 76
    assert body["total_tokens"] == 156
    assert body["estimated_cost_usd"] == pytest.approx(0.0000288)
    assert body["trace_id"] == "test-trace-id"
    assert body["latency_ms"] >= 0


def test_chat_forwards_settings_to_groq(client, fake_groq):
    client.post("/chat", json={"prompt": "Hi", "temperature": 0.2, "max_tokens": 300})
    sent = fake_groq.calls[0]
    assert sent["model"] == DEFAULT_MODEL
    assert sent["messages"] == [{"role": "user", "content": "Hi"}]
    assert sent["temperature"] == 0.2
    assert sent["max_tokens"] == 300


def test_chat_strips_prompt_whitespace(client, fake_groq):
    client.post("/chat", json={"prompt": "  hello  "})
    assert fake_groq.calls[0]["messages"][0]["content"] == "hello"


def test_chat_saves_the_request(client):
    request_id = client.post("/chat", json={"prompt": "Save me"}).json()["request_id"]
    rows = client.get("/requests").json()
    assert len(rows) == 1
    assert rows[0]["request_id"] == request_id
    assert rows[0]["status"] == "success"
    assert rows[0]["prompt"] == "Save me"
    assert rows[0]["response"] == "Fake answer."
    assert rows[0]["trace_id"] == "test-trace-id"


def test_unknown_model_has_no_cost(client, fake_groq):
    fake_groq.reply["model"] = "some-unpriced-model"
    body = client.post("/chat", json={"prompt": "Hi"}).json()
    assert body["estimated_cost_usd"] is None
    assert client.get("/stats").json()["estimated_cost_usd"] is None


@pytest.mark.parametrize(
    "body",
    [
        {"prompt": ""},
        {"prompt": "   "},
        {"prompt": "hi", "max_tokens": 0},
        {"prompt": "hi", "max_tokens": 5000},
        {"prompt": "hi", "temperature": 3},
    ],
    ids=["empty", "blank", "max-tokens-0", "max-tokens-too-big", "temperature-too-high"],
)
def test_chat_rejects_bad_input(client, fake_groq, body):
    assert client.post("/chat", json=body).status_code == 422
    assert fake_groq.calls == []  # Groq was never called


@pytest.mark.parametrize("make_error, expected_status", ERROR_CASES)
def test_groq_errors_are_mapped(client, fake_groq, make_error, expected_status):
    fake_groq.error = make_error()
    r = client.post("/chat", json={"prompt": "Hello"})
    assert r.status_code == expected_status
    assert r.json()["detail"]


def test_missing_api_key_gives_500(client, fake_groq):
    fake_groq.error = RuntimeError("GROQ_API_KEY is missing. Add it to your .env file.")
    r = client.post("/chat", json={"prompt": "Hello"})
    assert r.status_code == 500
    assert "GROQ_API_KEY" in r.json()["detail"]


def test_failed_request_is_saved_as_error(client, fake_groq):
    fake_groq.error = RateLimitError("rate limited", response=_resp(429), body=None)
    client.post("/chat", json={"prompt": "Hello"})
    rows = client.get("/requests", params={"status": "error"}).json()
    assert len(rows) == 1
    assert rows[0]["status"] == "error"
    assert rows[0]["error_message"]
    assert rows[0]["response"] is None
    assert rows[0]["prompt_tokens"] is None


def test_truncated_answer_is_counted(client, fake_groq):
    fake_groq.reply["content"] = ""
    fake_groq.reply["finish_reason"] = "length"
    r = client.post("/chat", json={"prompt": "Write an essay", "max_tokens": 50})
    assert r.status_code == 200
    assert r.json()["finish_reason"] == "length"
    assert client.get("/stats").json()["truncated_responses"] == 1


# ---------- GET /requests ----------


def test_requests_newest_first(client, seed):
    old = seed(prompt="old", created_at=datetime(2026, 1, 1, 10, 0, 0))
    mid = seed(prompt="mid", created_at=datetime(2026, 1, 1, 11, 0, 0))
    new = seed(prompt="new", created_at=datetime(2026, 1, 1, 12, 0, 0))
    ids = [row["request_id"] for row in client.get("/requests").json()]
    assert ids == [new, mid, old]


def test_requests_limit_and_offset(client, seed):
    for hour in range(5):
        seed(created_at=datetime(2026, 1, 1, hour, 0, 0))
    assert len(client.get("/requests", params={"limit": 2}).json()) == 2
    assert len(client.get("/requests", params={"limit": 10, "offset": 4}).json()) == 1


def test_requests_status_filter(client, seed):
    seed(status="success")
    seed(status="error", response=None, error_message="boom")
    assert len(client.get("/requests", params={"status": "success"}).json()) == 1
    assert len(client.get("/requests", params={"status": "error"}).json()) == 1
    assert len(client.get("/requests").json()) == 2


@pytest.mark.parametrize("query", ["status=bogus", "limit=0", "limit=201", "offset=-1"])
def test_requests_rejects_bad_query(client, query):
    assert client.get(f"/requests?{query}").status_code == 422


def test_get_request_by_id(client, seed):
    request_id = seed(prompt="find me")
    r = client.get(f"/requests/{request_id}")
    assert r.status_code == 200
    assert r.json()["prompt"] == "find me"


def test_get_unknown_request_is_404(client):
    r = client.get("/requests/does-not-exist")
    assert r.status_code == 404
    assert r.json()["detail"] == "Request not found."


# ---------- GET /stats ----------


def test_stats_on_empty_database(client):
    body = client.get("/stats").json()
    assert body["total_requests"] == 0
    assert body["successful_requests"] == 0
    assert body["failed_requests"] == 0
    assert body["error_rate_percent"] == 0.0
    assert body["avg_latency_ms"] is None
    assert body["p95_latency_ms"] is None
    assert body["estimated_cost_usd"] is None
    assert body["total_tokens"] == 0
    assert body["truncated_responses"] == 0


def test_stats_with_known_numbers(client, seed):
    seed(latency_ms=100.0, prompt_tokens=10, completion_tokens=20, total_tokens=30, estimated_cost_usd=0.00001)
    seed(latency_ms=200.0, prompt_tokens=20, completion_tokens=40, total_tokens=60, estimated_cost_usd=0.00002)
    seed(
        latency_ms=300.0, prompt_tokens=30, completion_tokens=60, total_tokens=90,
        estimated_cost_usd=None, finish_reason="length",
    )
    seed(  # a failed request: must not affect latency, tokens or cost
        status="error", response=None, error_message="boom", finish_reason=None,
        latency_ms=50.0, prompt_tokens=None, completion_tokens=None, total_tokens=None,
        estimated_cost_usd=None,
    )

    body = client.get("/stats").json()
    assert body["total_requests"] == 4
    assert body["successful_requests"] == 3
    assert body["failed_requests"] == 1
    assert body["error_rate_percent"] == 25.0
    assert body["avg_latency_ms"] == 200.0
    assert body["min_latency_ms"] == 100.0
    assert body["max_latency_ms"] == 300.0
    assert body["p50_latency_ms"] == 200.0
    assert body["p95_latency_ms"] == 290.0
    assert body["total_prompt_tokens"] == 60
    assert body["total_completion_tokens"] == 120
    assert body["total_tokens"] == 180
    assert body["estimated_cost_usd"] == pytest.approx(0.00003)
    assert body["truncated_responses"] == 1