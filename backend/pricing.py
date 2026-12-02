# USD per 1 million tokens: (input_price, output_price)
# Source: Groq's models/pricing page. Prices can change, so re-check
# https://console.groq.com/docs/models before trusting the cost numbers.
MODEL_PRICING = {
    "openai/gpt-oss-20b": (0.075, 0.30),
}


def estimate_cost_breakdown(
    model: str, prompt_tokens: int | None, completion_tokens: int | None
) -> dict | None:
    """Estimated USD cost split into input and output, or None if unknown."""
    price = MODEL_PRICING.get(model)
    if price is None or prompt_tokens is None or completion_tokens is None:
        return None
    input_price, output_price = price
    return {
        "input": prompt_tokens * input_price / 1_000_000,
        "output": completion_tokens * output_price / 1_000_000,
    }


def estimate_cost(
    model: str, prompt_tokens: int | None, completion_tokens: int | None
) -> float | None:
    """Estimated total cost in USD, or None if we don't know the price or token counts."""
    breakdown = estimate_cost_breakdown(model, prompt_tokens, completion_tokens)
    if breakdown is None:
        return None
    return round(breakdown["input"] + breakdown["output"], 8)