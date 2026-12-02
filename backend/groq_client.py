import time

from groq import Groq

from backend.config import GROQ_API_KEY, DEFAULT_MODEL, REQUEST_TIMEOUT
from backend.pricing import estimate_cost, estimate_cost_breakdown
from backend.tracing import observation

_client = None


def get_client() -> Groq:
    """Create the Groq client once and reuse it."""
    global _client
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is missing. Add it to your .env file.")
    if _client is None:
        _client = Groq(api_key=GROQ_API_KEY, timeout=REQUEST_TIMEOUT)
    return _client


def ask_groq(
    request_id: str,
    prompt: str,
    model: str | None,
    temperature: float,
    max_tokens: int,
) -> dict:
    """Send one prompt to Groq and return the answer plus measurements."""
    model_name = model or DEFAULT_MODEL
    client = get_client()
    messages = [{"role": "user", "content": prompt}]

    # The generation becomes a child of the "chat-request" span opened in main.py
    with observation(
        "generation",
        "groq-chat",
        model=model_name,
        input=messages,
        model_parameters={"temperature": temperature, "max_tokens": max_tokens},
        metadata={"request_id": request_id},
    ) as generation:
        start = time.perf_counter()
        try:
            completion = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception as e:
            generation.update(level="ERROR", status_message=str(e))
            raise
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        # Token counts are reported by Groq itself, not estimated by us
        usage = completion.usage
        prompt_tokens = usage.prompt_tokens if usage else None
        completion_tokens = usage.completion_tokens if usage else None
        total_tokens = usage.total_tokens if usage else None

        answer = completion.choices[0].message.content or ""
        finish_reason = completion.choices[0].finish_reason

        update = {
            "output": answer,
            "metadata": {
                "request_id": request_id,
                "finish_reason": finish_reason,
                "latency_ms": latency_ms,
            },
        }
        if prompt_tokens is not None and completion_tokens is not None:
            update["usage_details"] = {
                "input": prompt_tokens,
                "output": completion_tokens,
                "total": total_tokens,
            }
        cost_breakdown = estimate_cost_breakdown(completion.model, prompt_tokens, completion_tokens)
        if cost_breakdown is not None:
            update["cost_details"] = cost_breakdown
        generation.update(**update)

    return {
        "request_id": request_id,
        "model": completion.model,
        "answer": answer,
        "finish_reason": finish_reason,
        "latency_ms": latency_ms,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "estimated_cost_usd": estimate_cost(completion.model, prompt_tokens, completion_tokens),
    }