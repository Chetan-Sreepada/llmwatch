import math
import re
from collections import Counter

# A tiny knowledge base about a FICTIONAL store, so the model cannot know the answers.
DOCUMENTS = [
    {
        "doc_id": "refund-policy",
        "title": "Refund Policy",
        "text": (
            "Customers can return any product within 30 days of delivery for a full refund. "
            "The item must be unused and in its original packaging. Refunds go to the original "
            "payment method within 5 to 7 business days after we receive the return. Return "
            "shipping is free for defective items; otherwise the customer pays return shipping."
        ),
    },
    {
        "doc_id": "shipping",
        "title": "Domestic Shipping",
        "text": (
            "Standard shipping takes 3 to 5 business days and costs $4.99. Orders over $50 ship "
            "free. Express shipping takes 1 to 2 business days and costs $14.99. Orders placed "
            "before 2 PM Eastern Time ship the same day."
        ),
    },
    {
        "doc_id": "international-shipping",
        "title": "International Shipping",
        "text": (
            "Zenith Electronics ships to Canada, the UK, and Australia. International orders take "
            "7 to 14 business days. Customers pay any import duties and taxes. We do not ship to "
            "P.O. boxes outside the United States."
        ),
    },
    {
        "doc_id": "warranty",
        "title": "Warranty",
        "text": (
            "Every Zenith product includes a 2-year limited warranty that covers manufacturing "
            "defects. Accidental damage, water damage, and normal wear are not covered. An extended "
            "warranty adds 3 more years and costs 12 percent of the product price at checkout."
        ),
    },
    {
        "doc_id": "support-hours",
        "title": "Customer Support Hours",
        "text": (
            "Customer support is available Monday to Friday, 9 AM to 6 PM Eastern Time, by live "
            "chat and by email at support@zenith-electronics.example. Phone support is not "
            "available. Email replies arrive within 24 hours."
        ),
    },
    {
        "doc_id": "pulse-battery",
        "title": "Zenith Pulse Earbuds Battery",
        "text": (
            "The Zenith Pulse wireless earbuds play for 8 hours per charge, and the charging case "
            "adds 24 more hours. A 10-minute quick charge gives 2 hours of playback. Charging uses "
            "a USB-C cable."
        ),
    },
    {
        "doc_id": "account-security",
        "title": "Password Reset and Account Lock",
        "text": (
            "To reset your password, click Forgot password on the login page and enter your email. "
            "The reset link expires after 1 hour. An account is locked for 15 minutes after 5 "
            "failed login attempts."
        ),
    },
    {
        "doc_id": "payment",
        "title": "Payment Methods",
        "text": (
            "Zenith accepts Visa, Mastercard, American Express, PayPal, and Apple Pay. We do not "
            "accept cryptocurrency or checks. Your card is charged when the order ships, not when "
            "it is placed."
        ),
    },
    {
        "doc_id": "repairs",
        "title": "Out-of-Warranty Repairs",
        "text": (
            "Out-of-warranty repairs cost a flat $39 for earbuds and $79 for speakers, plus return "
            "shipping. Repairs take about 10 business days. To start a repair, contact customer "
            "support with your order number."
        ),
    },
    {
        "doc_id": "trade-in",
        "title": "Trade-In Program",
        "text": (
            "The Zenith Trade-In program gives store credit for working Zenith devices: up to $40 "
            "for earbuds and up to $90 for speakers. Store credit expires after 12 months."
        ),
    },
]

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
    "get", "have", "how", "i", "in", "is", "it", "my", "of", "on", "or", "the", "to",
    "was", "what", "when", "where", "which", "who", "will", "with", "you", "your",
}


def _tokens(text: str) -> list[str]:
    out = []
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word in STOPWORDS:
            continue
        if len(word) > 3 and word.endswith("s"):  # crude plural handling: refunds -> refund
            word = word[:-1]
        out.append(word)
    return out


_DOC_TOKENS = {d["doc_id"]: set(_tokens(d["title"] + " " + d["text"])) for d in DOCUMENTS}
_DOC_FREQ = Counter(token for tokens in _DOC_TOKENS.values() for token in tokens)


def _idf(token: str) -> float:
    df = _DOC_FREQ.get(token, 0)
    return math.log(1 + len(DOCUMENTS) / df) if df else 0.0


def list_documents() -> list[dict]:
    return [dict(d) for d in DOCUMENTS]


def retrieve(query: str, top_k: int = 3) -> list[dict]:
    """Return the top_k documents that share the most (rare) words with the query."""
    query_tokens = set(_tokens(query))
    scored = []
    for doc in DOCUMENTS:
        score = sum(_idf(t) for t in query_tokens & _DOC_TOKENS[doc["doc_id"]])
        if score > 0:
            scored.append({**doc, "score": round(score, 3)})
    scored.sort(key=lambda d: d["score"], reverse=True)
    return scored[:top_k]


def build_prompt(question: str, sources: list[dict]) -> str:
    if sources:
        context = "\n\n".join(f"[{i}] {s['title']}: {s['text']}" for i, s in enumerate(sources, 1))
    else:
        context = "(no relevant documents were found)"
    return (
        "You are a customer support assistant. Answer the question using ONLY the context below. "
        "If the context does not contain the answer, reply exactly: "
        "I don't know based on the provided documents. Keep the answer short.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}"
    )