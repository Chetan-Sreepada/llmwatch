import pytest

from backend.config import JUDGE_MODEL
from backend.evaluator import PASS_THRESHOLD, _score_metrics

FAKE_RESULTS = [
    {"metric": "answer_relevancy", "score": 0.9, "passed": True, "reason": "good", "error_message": None},
    {"metric": "helpfulness", "score": 0.4, "passed": False, "reason": "meh", "error_message": None},
]


class FakeMetric:
    def __init__(self, score, reason="because"):
        self.score = score
        self.reason = reason

    def measure(self, test_case):
        pass


class BrokenMetric:
    score = None
    reason = None

    def measure(self, test_case):
        raise ValueError("judge exploded")


@pytest.fixture
def fake_eval(monkeypatch):
    calls = []

    def fake(prompt, answer):
        calls.append((prompt, answer))
        return [dict(r) for r in FAKE_RESULTS]

    monkeypatch.setattr("backend.main.run_evaluation", fake)
    return calls


# ---------- the scoring loop (no DeepEval needed) ----------


def test_score_above_threshold_passes():
    results = _score_metrics({"m": lambda: FakeMetric(0.9)}, None)
    assert results[0]["score"] == 0.9
    assert results[0]["passed"] is True
    assert results[0]["error_message"] is None


def test_score_below_threshold_fails():
    results = _score_metrics({"m": lambda: FakeMetric(0.2)}, None)
    assert results[0]["passed"] is False


def test_score_exactly_at_threshold_passes():
    results = _score_metrics({"m": lambda: FakeMetric(PASS_THRESHOLD)}, None)
    assert results[0]["passed"] is True


def test_one_broken_metric_does_not_stop_the_others():
    results = _score_metrics(
        {"broken": lambda: BrokenMetric(), "fine": lambda: FakeMetric(0.8)}, None
    )
    by_name = {r["metric"]: r for r in results}
    assert by_name["broken"]["score"] is None
    assert by_name["broken"]["passed"] is None
    assert "ValueError" in by_name["broken"]["error_message"]
    assert "judge exploded" in by_name["broken"]["error_message"]
    assert by_name["fine"]["score"] == 0.8


def test_metric_without_a_score_is_an_error():
    results = _score_metrics({"m": lambda: FakeMetric(None)}, None)
    assert results[0]["score"] is None
    assert "no score" in results[0]["error_message"]


# ---------- POST /evaluate and GET /evaluations ----------


def test_evaluate_saves_and_returns_scores(client, seed, fake_eval):
    request_id = seed(prompt="What is an API?", response="A set of rules.")
    r = client.post(f"/evaluate/{request_id}")
    assert r.status_code == 200
    body = r.json()
    assert body["request_id"] == request_id
    assert body["judge_model"] == JUDGE_MODEL
    assert [x["metric"] for x in body["results"]] == ["answer_relevancy", "helpfulness"]
    assert fake_eval == [("What is an API?", "A set of rules.")]

    saved = client.get("/evaluations", params={"request_id": request_id}).json()
    assert len(saved) == 2


def test_evaluating_twice_keeps_both_runs(client, seed, fake_eval):
    request_id = seed()
    client.post(f"/evaluate/{request_id}")
    client.post(f"/evaluate/{request_id}")
    assert len(client.get("/evaluations").json()) == 4


def test_evaluate_unknown_request_is_404(client, fake_eval):
    assert client.post("/evaluate/nope").status_code == 404
    assert fake_eval == []


def test_cannot_evaluate_a_failed_request(client, seed, fake_eval):
    request_id = seed(status="error", response=None, error_message="boom")
    r = client.post(f"/evaluate/{request_id}")
    assert r.status_code == 400
    assert fake_eval == []


def test_cannot_evaluate_an_empty_answer(client, seed, fake_eval):
    request_id = seed(response="", finish_reason="length")
    r = client.post(f"/evaluate/{request_id}")
    assert r.status_code == 400
    assert "non-empty" in r.json()["detail"]
    assert fake_eval == []


def test_missing_deepeval_gives_clear_500(client, seed, monkeypatch):
    def boom(prompt, answer):
        raise ImportError("No module named deepeval")

    monkeypatch.setattr("backend.main.run_evaluation", boom)
    r = client.post(f"/evaluate/{seed()}")
    assert r.status_code == 500
    assert "deepeval" in r.json()["detail"].lower()


def test_evaluations_rejects_bad_limit(client):
    assert client.get("/evaluations", params={"limit": 0}).status_code == 422