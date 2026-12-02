from datetime import datetime, timezone

from sqlalchemy import Boolean, Column, DateTime, Float, Integer, String, Text

from database.db import Base


class LLMRequest(Base):
    __tablename__ = "llm_requests"

    id = Column(Integer, primary_key=True, index=True)
    request_id = Column(String, unique=True, index=True, nullable=False)
    trace_id = Column(String, index=True, nullable=True)  # Langfuse trace ID
    created_at = Column(
        DateTime, default=lambda: datetime.now(timezone.utc), index=True, nullable=False
    )

    model = Column(String, nullable=False)
    prompt = Column(Text, nullable=False)
    response = Column(Text, nullable=True)

    status = Column(String, nullable=False)  # "success" or "error"
    error_message = Column(Text, nullable=True)
    finish_reason = Column(String, nullable=True)  # "stop" = finished, "length" = cut off

    temperature = Column(Float, nullable=True)
    max_tokens = Column(Integer, nullable=True)

    latency_ms = Column(Float, nullable=True)
    prompt_tokens = Column(Integer, nullable=True)
    completion_tokens = Column(Integer, nullable=True)
    total_tokens = Column(Integer, nullable=True)
    estimated_cost_usd = Column(Float, nullable=True)


class EvalResult(Base):
    """One quality score for one saved request (one row per metric per run)."""

    __tablename__ = "eval_results"

    id = Column(Integer, primary_key=True, index=True)
    request_id = Column(String, index=True, nullable=False)
    created_at = Column(
        DateTime, default=lambda: datetime.now(timezone.utc), index=True, nullable=False
    )

    metric = Column(String, nullable=False)  # e.g. "answer_relevancy", "rag_faithfulness"
    score = Column(Float, nullable=True)  # 0.0 to 1.0
    passed = Column(Boolean, nullable=True)
    reason = Column(Text, nullable=True)
    judge_model = Column(String, nullable=False)
    error_message = Column(Text, nullable=True)


class RagContext(Base):
    """The chunks that were retrieved for one /rag/ask request."""

    __tablename__ = "rag_contexts"

    id = Column(Integer, primary_key=True, index=True)
    request_id = Column(String, unique=True, index=True, nullable=False)
    created_at = Column(
        DateTime, default=lambda: datetime.now(timezone.utc), nullable=False
    )

    question = Column(Text, nullable=False)
    contexts_json = Column(Text, nullable=False)  # JSON list of retrieved chunks