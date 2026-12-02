import json

from deepeval.models import DeepEvalBaseLLM
from groq import BadRequestError
from pydantic import ValidationError

from backend.config import JUDGE_MODEL
from backend.groq_client import get_client

JUDGE_TIMEOUT = 90      # seconds per judge call (reasoning models are slower)
JUDGE_MAX_TOKENS = 4096  # reasoning tokens count too, so keep this high
MAX_ATTEMPTS = 3


class GroqJudge(DeepEvalBaseLLM):
    """Lets DeepEval use a Groq model as the grader."""

    def __init__(self, model: str | None = None):
        self.model_name = model or JUDGE_MODEL

    def load_model(self):
        return get_client()

    def get_model_name(self) -> str:
        return self.model_name

    def _call(self, prompt: str, response_format: dict | None = None) -> str:
        kwargs = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": JUDGE_MAX_TOKENS,
            "timeout": JUDGE_TIMEOUT,
        }
        if response_format:
            kwargs["response_format"] = response_format
        completion = get_client().chat.completions.create(**kwargs)
        return completion.choices[0].message.content or ""

    def generate(self, prompt: str, schema=None):
        # No schema: plain text answer
        if schema is None:
            return self._call(prompt)

        # Schema given: must return an instance of that Pydantic class
        last_error = None
        for attempt in range(MAX_ATTEMPTS):
            try:
                if attempt < MAX_ATTEMPTS - 1:
                    text = self._call(
                        prompt,
                        {
                            "type": "json_schema",
                            "json_schema": {
                                "name": schema.__name__,
                                "schema": schema.model_json_schema(),
                            },
                        },
                    )
                else:
                    # Last resort: plain JSON mode with the schema written into the prompt
                    hint = (
                        prompt
                        + "\n\nReply with JSON only, matching this JSON schema:\n"
                        + json.dumps(schema.model_json_schema())
                    )
                    text = self._call(hint, {"type": "json_object"})
                return schema.model_validate_json(text)
            except (ValidationError, BadRequestError) as e:
                last_error = e
        raise RuntimeError(f"Judge could not return valid JSON: {last_error}")

    async def a_generate(self, prompt: str, schema=None):
        return self.generate(prompt, schema)