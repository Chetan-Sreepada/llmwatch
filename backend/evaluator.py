PASS_THRESHOLD = 0.5


def _score_metrics(metric_factories: dict, test_case) -> list[dict]:
    """Run each metric. A failing metric gets an error_message instead of crashing the others."""
    results = []
    for name, factory in metric_factories.items():
        try:
            metric = factory()
            metric.measure(test_case)
            if metric.score is None:
                raise RuntimeError("Metric returned no score.")
            results.append(
                {
                    "metric": name,
                    "score": round(float(metric.score), 3),
                    "passed": bool(metric.score >= PASS_THRESHOLD),
                    "reason": getattr(metric, "reason", None),
                    "error_message": None,
                }
            )
        except Exception as e:
            results.append(
                {
                    "metric": name,
                    "score": None,
                    "passed": None,
                    "reason": None,
                    "error_message": f"{type(e).__name__}: {e}"[:500],
                }
            )
    return results


def run_evaluation(prompt: str, answer: str) -> list[dict]:
    """General quality score for one (prompt, answer) pair."""
    # Imported here so the API starts fast and works even if DeepEval is missing
    from deepeval.metrics import AnswerRelevancyMetric, GEval
    from deepeval.test_case import LLMTestCase

    try:
        from deepeval.test_case import SingleTurnParams as Params  # DeepEval 4.x
    except ImportError:
        from deepeval.test_case import LLMTestCaseParams as Params  # older versions

    from backend.judge import GroqJudge

    judge = GroqJudge()
    test_case = LLMTestCase(input=prompt, actual_output=answer)

    factories = {
        "answer_relevancy": lambda: AnswerRelevancyMetric(
            threshold=PASS_THRESHOLD, model=judge, include_reason=True, async_mode=False
        ),
        "helpfulness": lambda: GEval(
            name="Helpfulness",
            criteria=(
                "Judge whether the actual output directly and correctly answers the "
                "input request, is clear, and does not pad the answer with irrelevant material."
            ),
            evaluation_params=[Params.INPUT, Params.ACTUAL_OUTPUT],
            model=judge,
            threshold=PASS_THRESHOLD,
            async_mode=False,
        ),
    }
    return _score_metrics(factories, test_case)


def run_rag_evaluation(question: str, answer: str, contexts: list[str]) -> list[dict]:
    """The RAG triad: answer relevancy, faithfulness, contextual relevancy."""
    from deepeval.metrics import (
        AnswerRelevancyMetric,
        ContextualRelevancyMetric,
        FaithfulnessMetric,
    )
    from deepeval.test_case import LLMTestCase

    from backend.judge import GroqJudge

    judge = GroqJudge()
    test_case = LLMTestCase(input=question, actual_output=answer, retrieval_context=contexts)

    factories = {
        # Does the answer address the question?
        "rag_answer_relevancy": lambda: AnswerRelevancyMetric(
            threshold=PASS_THRESHOLD, model=judge, include_reason=True, async_mode=False
        ),
        # Does the answer only say things the retrieved chunks support?
        "rag_faithfulness": lambda: FaithfulnessMetric(
            threshold=PASS_THRESHOLD, model=judge, include_reason=True, async_mode=False
        ),
        # Were the retrieved chunks actually relevant to the question?
        "rag_contextual_relevancy": lambda: ContextualRelevancyMetric(
            threshold=PASS_THRESHOLD, model=judge, include_reason=True, async_mode=False
        ),
    }
    return _score_metrics(factories, test_case)