import pytest

from backend.pricing import estimate_cost, estimate_cost_breakdown

MODEL = "openai/gpt-oss-20b"


def test_known_model_cost():
    # 80 input tokens * 0.075 + 76 output tokens * 0.30, per 1M tokens
    assert estimate_cost(MODEL, 80, 76) == pytest.approx(0.0000288)


def test_unknown_model_gives_none():
    assert estimate_cost("fake-model", 10, 10) is None


def test_missing_prompt_tokens_gives_none():
    assert estimate_cost(MODEL, None, 10) is None


def test_missing_completion_tokens_gives_none():
    assert estimate_cost(MODEL, 10, None) is None


def test_zero_tokens_cost_zero():
    assert estimate_cost(MODEL, 0, 0) == 0


def test_breakdown_splits_input_and_output():
    breakdown = estimate_cost_breakdown(MODEL, 1_000_000, 1_000_000)
    assert breakdown["input"] == pytest.approx(0.075)
    assert breakdown["output"] == pytest.approx(0.30)


def test_breakdown_unknown_model_gives_none():
    assert estimate_cost_breakdown("fake-model", 10, 10) is None