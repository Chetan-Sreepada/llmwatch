from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=8000)
    model: str | None = None  # if empty, we use the default from .env
    temperature: float = Field(0.7, ge=0, le=2)
    max_tokens: int = Field(512, ge=1, le=4096)

    @field_validator("prompt")
    @classmethod
    def prompt_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("prompt must not be blank")
        return value.strip()


class ChatResponse(BaseModel):
    request_id: str
    trace_id: str | None = None
    model: str
    answer: str
    finish_reason: str | None
    latency_ms: float
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    estimated_cost_usd: float | None


class RequestRecord(BaseModel):
    """One saved row from the database."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    request_id: str
    trace_id: str | None
    created_at: datetime
    model: str
    prompt: str
    response: str | None
    status: str
    error_message: str | None
    finish_reason: str | None
    temperature: float | None
    max_tokens: int | None
    latency_ms: float | None
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    estimated_cost_usd: float | None


class StatsResponse(BaseModel):
    total_requests: int
    successful_requests: int
    failed_requests: int
    error_rate_percent: float

    # Latency is measured over successful requests only
    avg_latency_ms: float | None
    min_latency_ms: float | None
    max_latency_ms: float | None
    p50_latency_ms: float | None
    p95_latency_ms: float | None

    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int
    estimated_cost_usd: float | None  # None if no request had a known price

    truncated_responses: int  # answers cut off because max_tokens was too low


class EvalResultRecord(BaseModel):
    """One metric score saved in the database."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    request_id: str
    created_at: datetime
    metric: str
    score: float | None
    passed: bool | None
    reason: str | None
    judge_model: str
    error_message: str | None


class EvaluationResponse(BaseModel):
    request_id: str
    judge_model: str
    results: list[EvalResultRecord]


# ---------- RAG ----------


class RagDocument(BaseModel):
    doc_id: str
    title: str
    text: str


class RagSource(RagDocument):
    score: float  # keyword-match score, higher = better match


class RagAskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(3, ge=1, le=5)  # how many chunks to retrieve
    model: str | None = None
    temperature: float = Field(0.2, ge=0, le=2)
    max_tokens: int = Field(1024, ge=1, le=4096)

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value.strip()


class RagAskResponse(BaseModel):
    request_id: str
    trace_id: str | None = None
    question: str
    model: str
    answer: str
    sources: list[RagSource]
    finish_reason: str | None
    latency_ms: float
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    estimated_cost_usd: float | None


class RagCheckRequest(BaseModel):
    """Score any question + answer + chunks you type in (nothing is saved)."""

    question: str = Field(..., min_length=1, max_length=2000)
    answer: str = Field(..., min_length=1, max_length=8000)
    contexts: list[str] = Field(..., min_length=1, max_length=10)


class MetricScore(BaseModel):
    metric: str
    score: float | None
    passed: bool | None
    reason: str | None
    error_message: str | None


class RagCheckResponse(BaseModel):
    judge_model: str
    results: list[MetricScore]