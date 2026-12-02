import httpx
import pytest
from groq import RateLimitError

from backend.config import JUDGE_MODEL
from backend.rag import DOCUMENTS

REFUND_Q = "How long do I have to return a product and how do I get my money back?"

RAG_RESULTS = [
    {"metric": "rag_answer_relevancy", "score": 1.0, "passed": True, "reason": "on topic", "error_message": None},
    {"metric": "rag_faithfulness", "score": 0.9, "passed": True, "reason": "grounded", "error_message": None},
    {"metric": "rag_contextual_relevancy", "score": 0.4, "passed": False, "reason": "noisy", "error_message": None},
]


@pytest.fixture
def fake_rag_eval(monkeypatch):
    calls = []

    def fake(question, answer, contexts):
        calls.append({"question": question, "answer": answer, "contexts": contexts})
        return [dict(r) for r in RAG_RESULTS]

    monkeypatch.setattr("backend.main.run_rag_evaluation", fake)
    return calls


# ---------- GET /rag/documents ----------


def test_documents_are_listed(client):
    r = client.get("/rag/documents")
    assert r.status_code == 200
    assert len(r.json()) == len(DOCUMENTS)


# ---------- POST /rag/ask ----------


def test_rag_ask_answers_from_retrieved_chunks(client, fake_groq):
    r = client.post("/rag/ask", json={"question": REFUND_Q})
    assert r.status_code == 200
    body = r.json()
    assert body["question"] == REFUND_Q
    assert body["answer"] == "Fake answer."
    assert body["sources"][0]["doc_id"] == "refund-policy"
    assert 1 <= len(body["sources"]) <= 3

    sent = fake_groq.calls[0]["messages"][0]["content"]
    assert "30 days" in sent  # the refund chunk was put in the prompt
    assert REFUND_Q in sent

    saved = client.get(f"/requests/{body['request_id']}").json()
    assert saved["prompt"] == REFUND_Q  # we store the plain question
    assert saved["status"] == "success"


def test_rag_top_k_limits_sources(client):
    r = client.post("/rag/ask", json={"question": REFUND_Q, "top_k": 1})
    assert len(r.json()["sources"]) == 1


@pytest.mark.parametrize(
    "body",
    [
        {"question": REFUND_Q, "top_k": 0},
        {"question": REFUND_Q, "top_k": 6},
        {"question": "   "},
    ],
    ids=["top-k-0", "top-k-6", "blank-question"],
)
def test_rag_ask_rejects_bad_input(client, fake_groq, body):
    assert client.post("/rag/ask", json=body).status_code == 422
    assert fake_groq.calls == []


def test_rag_ask_with_no_matching_documents(client, fake_groq):
    r = client.post("/rag/ask", json={"question": "What is the capital of France?"})
    assert r.status_code == 200
    assert r.json()["sources"] == []
    assert "(no relevant documents were found)" in fake_groq.calls[0]["messages"][0]["content"]


def test_rag_ask_groq_error_is_mapped_and_saved(client, fake_groq):
    response = httpx.Response(429, request=httpx.Request("POST", "https://api.groq.com/x"))
    fake_groq.error = RateLimitError("rate limited", response=response, body=None)
    r = client.post("/rag/ask", json={"question": REFUND_Q})
    assert r.status_code == 429
    rows = client.get("/requests", params={"status": "error"}).json()
    assert len(rows) == 1
    assert rows[0]["prompt"] == REFUND_Q


# ---------- POST /rag/evaluate ----------


def test_rag_evaluate_uses_saved_question_answer_and_chunks(client, fake_rag_eval):
    request_id = client.post("/rag/ask", json={"question": REFUND_Q}).json()["request_id"]
    r = client.post(f"/rag/evaluate/{request_id}")
    assert r.status_code == 200
    body = r.json()
    assert body["judge_model"] == JUDGE_MODEL
    assert len(body["results"]) == 3

    call = fake_rag_eval[0]
    assert call["question"] == REFUND_Q
    assert call["answer"] == "Fake answer."
    assert isinstance(call["contexts"], list)
    assert "30 days" in call["contexts"][0]

    assert len(client.get("/evaluations", params={"request_id": request_id}).json()) == 3


def test_rag_evaluate_rejects_non_rag_request(client, fake_rag_eval):
    request_id = client.post("/chat", json={"prompt": "Hello"}).json()["request_id"]
    r = client.post(f"/rag/evaluate/{request_id}")
    assert r.status_code == 400
    assert "/rag/ask" in r.json()["detail"]
    assert fake_rag_eval == []


def test_rag_evaluate_needs_retrieved_chunks(client, fake_rag_eval):
    request_id = client.post(
        "/rag/ask", json={"question": "What is the capital of France?"}
    ).json()["request_id"]
    r = client.post(f"/rag/evaluate/{request_id}")
    assert r.status_code == 400
    assert "No documents were retrieved" in r.json()["detail"]
    assert fake_rag_eval == []


def test_rag_evaluate_unknown_request_is_404(client, fake_rag_eval):
    assert client.post("/rag/evaluate/nope").status_code == 404


# ---------- POST /rag/check ----------


def test_rag_check_scores_without_saving(client, fake_rag_eval):
    body = {"question": "q", "answer": "a", "contexts": ["chunk one"]}
    r = client.post("/rag/check", json=body)
    assert r.status_code == 200
    assert r.json()["judge_model"] == JUDGE_MODEL
    assert len(r.json()["results"]) == 3
    assert fake_rag_eval == [{"question": "q", "answer": "a", "contexts": ["chunk one"]}]
    assert client.get("/evaluations").json() == []  # nothing was saved


@pytest.mark.parametrize(
    "body",
    [
        {"question": "q", "answer": "a", "contexts": []},
        {"question": "q", "contexts": ["c"]},
    ],
    ids=["no-contexts", "no-answer"],
)
def test_rag_check_rejects_bad_input(client, fake_rag_eval, body):
    assert client.post("/rag/check", json=body).status_code == 422
    assert fake_rag_eval == []