from backend.rag import DOCUMENTS, build_prompt, list_documents, retrieve


def top_doc(question: str) -> str:
    return retrieve(question)[0]["doc_id"]


def test_refund_question_finds_refund_policy():
    question = "How long do I have to return a product and how do I get my money back?"
    assert top_doc(question) == "refund-policy"


def test_shipping_question_finds_shipping():
    assert top_doc("How much does express shipping cost?") == "shipping"


def test_password_question_finds_account_doc():
    assert top_doc("How do I reset my password?") == "account-security"


def test_battery_question_finds_pulse_doc():
    assert top_doc("How many hours of battery do the Pulse earbuds last?") == "pulse-battery"


def test_unrelated_question_returns_nothing():
    assert retrieve("What is the capital of France?") == []


def test_top_k_limits_results():
    assert len(retrieve("return shipping cost", top_k=1)) == 1


def test_results_sorted_best_first_with_positive_scores():
    results = retrieve("return shipping cost", top_k=5)
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)
    assert all(score > 0 for score in scores)


def test_list_documents_returns_copies():
    docs = list_documents()
    docs[0]["title"] = "CHANGED"
    assert DOCUMENTS[0]["title"] != "CHANGED"


def test_document_ids_are_unique():
    ids = [d["doc_id"] for d in DOCUMENTS]
    assert len(ids) == len(set(ids))


def test_prompt_contains_question_and_context():
    sources = retrieve("How do I reset my password?")
    prompt = build_prompt("How do I reset my password?", sources)
    assert "How do I reset my password?" in prompt
    assert "Forgot password" in prompt


def test_prompt_without_sources_says_so():
    prompt = build_prompt("anything", [])
    assert "(no relevant documents were found)" in prompt