import json
import logging
import time
import uuid
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query
from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    RateLimitError,
)
from sqlalchemy import func
from sqlalchemy.orm import Session

from backend.config import DEFAULT_MODEL, JUDGE_MODEL
from backend.evaluator import run_evaluation, run_rag_evaluation
from backend.groq_client import ask_groq
from backend.rag import build_prompt, list_documents, retrieve
from backend.schemas import (
    ChatRequest,
    ChatResponse,
    EvalResultRecord,
    EvaluationResponse,
    MetricScore,
    RagAskRequest,
    RagAskResponse,
    RagCheckRequest,
    RagCheckResponse,
    RagDocument,
    RequestRecord,
    StatsResponse,
)
from backend.tracing import check_connection, current_trace_id, flush_traces, observation
from database.db import Base, engine, get_db
from database.models import EvalResult, LLMRequest, RagContext

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("llmwatch")

# Create the tables if they don't exist yet (also adds new tables like rag_contexts)
Base.metadata.create_all(bind=engine)

DEEPEVAL_MISSING = "DeepEval is not installed. Run: python -m pip install deepeval"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once when the server starts
    if check_connection():
        logger.info("Langfuse connected: traces will be sent.")
    else:
        logger.warning("Langfuse is NOT connected. Check the keys and LANGFUSE_BASE_URL in .env.")
    yield
    # Runs when the server stops: send any traces still in the queue
    flush_traces()


app = FastAPI(
    title="LLMWATCH",
    description="LLM Observability and Evaluation Platform",
    version="1.0.0",
    lifespan=lifespan,
)


def map_error(e: Exception) -> tuple[int, str]:
    """Turn an exception into (HTTP status code, message)."""
    if isinstance(e, RuntimeError):  # e.g. missing API key
        return 500, str(e)
    if isinstance(e, AuthenticationError):
        return 502, "Groq rejected the API key."
    if isinstance(e, RateLimitError):
        return 429, "Groq rate limit reached. Try again shortly."
    if isinstance(e, APITimeoutError):  # must come before APIConnectionError
        return 504, "Groq request timed out."
    if isinstance(e, APIConnectionError):
        return 502, "Could not connect to Groq."
    if isinstance(e, APIStatusError):  # any other error Groq returns
        return 502, f"Groq error: {e.message}"
    return 500, "Unexpected server error."


def save_request(db: Session, **fields) -> None:
    """Save one row. If the database fails, log it but never break the API response."""
    try:
        db.add(LLMRequest(**fields))
        db.commit()
    except Exception:
        db.rollback()
        logger.exception("Failed to save request to the database")


def save_rag_context(db: Session, request_id: str, question: str, sources: list[dict]) -> None:
    """Remember which chunks were retrieved, so the answer can be evaluated later."""
    try:
        db.add(
            RagContext(
                request_id=request_id,
                question=question,
                contexts_json=json.dumps(sources),
            )
        )
        db.commit()
    except Exception:
        db.rollback()
        logger.exception("Failed to save RAG context")


def save_eval_rows(db: Session, request_id: str, results: list[dict]) -> list[EvalResult]:
    rows = [EvalResult(request_id=request_id, judge_model=JUDGE_MODEL, **r) for r in results]
    try:
        db.add_all(rows)
        db.commit()
        for row in rows:
            db.refresh(row)
    except Exception:
        db.rollback()
        logger.exception("Failed to save evaluation results")
        raise HTTPException(status_code=500, detail="Could not save evaluation results.")
    return rows


def get_evaluable_request(db: Session, request_id: str) -> LLMRequest:
    """Find a saved request and make sure it has an answer we can grade."""
    record = db.query(LLMRequest).filter(LLMRequest.request_id == request_id).first()
    if record is None:
        raise HTTPException(status_code=404, detail="Request not found.")
    if record.status != "success" or not (record.response or "").strip():
        raise HTTPException(
            status_code=400,
            detail="Only successful requests with a non-empty answer can be evaluated.",
        )
    return record


def round_or_none(value, digits: int = 2):
    return None if value is None else round(float(value), digits)


@app.get("/")
def home():
    return {"message": "Welcome to LLMWATCH!", "status": "Running"}


@app.get("/health")
def health_check():
    return {"status": "healthy", "application": "LLMWATCH"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, db: Session = Depends(get_db)):
    request_id = str(uuid.uuid4())
    start = time.perf_counter()

    # Root span: one trace per /chat call. The Groq generation nests inside it.
    with observation(
        "span",
        "chat-request",
        input=request.prompt,
        metadata={"request_id": request_id},
    ) as root:
        trace_id = current_trace_id()

        try:
            result = ask_groq(
                request_id=request_id,
                prompt=request.prompt,
                model=request.model,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
            )
        except Exception as e:
            status_code, detail = map_error(e)
            logger.error("request_id=%s failed: %s", request_id, detail)
            root.update(level="ERROR", status_message=detail)
            save_request(
                db,
                request_id=request_id,
                trace_id=trace_id,
                model=request.model or DEFAULT_MODEL,
                prompt=request.prompt,
                status="error",
                error_message=detail,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                latency_ms=round((time.perf_counter() - start) * 1000, 2),
            )
            raise HTTPException(status_code=status_code, detail=detail)

        root.update(output=result["answer"])
        save_request(
            db,
            request_id=request_id,
            trace_id=trace_id,
            model=result["model"],
            prompt=request.prompt,
            response=result["answer"],
            status="success",
            finish_reason=result["finish_reason"],
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            latency_ms=result["latency_ms"],
            prompt_tokens=result["prompt_tokens"],
            completion_tokens=result["completion_tokens"],
            total_tokens=result["total_tokens"],
            estimated_cost_usd=result["estimated_cost_usd"],
        )
        logger.info(
            "request_id=%s trace_id=%s model=%s latency_ms=%s tokens=%s finish=%s",
            request_id, trace_id, result["model"], result["latency_ms"],
            result["total_tokens"], result["finish_reason"],
        )
        result["trace_id"] = trace_id
        return result


@app.get("/requests", response_model=list[RequestRecord])
def list_requests(
    limit: int = Query(20, ge=1, le=200),
    offset: int = Query(0, ge=0),
    status: str | None = Query(None, pattern="^(success|error)$"),
    db: Session = Depends(get_db),
):
    """Newest requests first. Optional filter: ?status=success or ?status=error"""
    query = db.query(LLMRequest)
    if status:
        query = query.filter(LLMRequest.status == status)
    return query.order_by(LLMRequest.created_at.desc()).offset(offset).limit(limit).all()


@app.get("/requests/{request_id}", response_model=RequestRecord)
def get_request(request_id: str, db: Session = Depends(get_db)):
    record = db.query(LLMRequest).filter(LLMRequest.request_id == request_id).first()
    if record is None:
        raise HTTPException(status_code=404, detail="Request not found.")
    return record


@app.get("/stats", response_model=StatsResponse)
def get_stats(db: Session = Depends(get_db)):
    """Summary numbers calculated from everything stored in the database."""
    total = db.query(func.count(LLMRequest.id)).scalar() or 0
    failed = (
        db.query(func.count(LLMRequest.id)).filter(LLMRequest.status == "error").scalar() or 0
    )
    successful = total - failed

    # Token and cost totals (successful requests only)
    prompt_sum, completion_sum, token_sum, cost_sum = (
        db.query(
            func.coalesce(func.sum(LLMRequest.prompt_tokens), 0),
            func.coalesce(func.sum(LLMRequest.completion_tokens), 0),
            func.coalesce(func.sum(LLMRequest.total_tokens), 0),
            func.sum(LLMRequest.estimated_cost_usd),  # stays None if no prices known
        )
        .filter(LLMRequest.status == "success")
        .one()
    )

    truncated = (
        db.query(func.count(LLMRequest.id))
        .filter(LLMRequest.finish_reason == "length")
        .scalar()
        or 0
    )

    # Latency statistics (successful requests only)
    latencies = [
        row[0]
        for row in db.query(LLMRequest.latency_ms)
        .filter(LLMRequest.status == "success", LLMRequest.latency_ms.isnot(None))
        .all()
    ]
    series = pd.Series(latencies, dtype="float64")
    has_latency = not series.empty

    return StatsResponse(
        total_requests=total,
        successful_requests=successful,
        failed_requests=failed,
        error_rate_percent=round(failed / total * 100, 2) if total else 0.0,
        avg_latency_ms=round_or_none(series.mean()) if has_latency else None,
        min_latency_ms=round_or_none(series.min()) if has_latency else None,
        max_latency_ms=round_or_none(series.max()) if has_latency else None,
        p50_latency_ms=round_or_none(series.quantile(0.50)) if has_latency else None,
        p95_latency_ms=round_or_none(series.quantile(0.95)) if has_latency else None,
        total_prompt_tokens=int(prompt_sum),
        total_completion_tokens=int(completion_sum),
        total_tokens=int(token_sum),
        estimated_cost_usd=round_or_none(cost_sum, 8),
        truncated_responses=truncated,
    )


@app.post("/evaluate/{request_id}", response_model=EvaluationResponse)
def evaluate_request(request_id: str, db: Session = Depends(get_db)):
    """Grade one saved answer with DeepEval. Takes roughly 10 to 40 seconds."""
    record = get_evaluable_request(db, request_id)

    try:
        results = run_evaluation(record.prompt, record.response)
    except ImportError:
        raise HTTPException(status_code=500, detail=DEEPEVAL_MISSING)

    rows = save_eval_rows(db, request_id, results)
    logger.info(
        "evaluated request_id=%s scores=%s",
        request_id, {r["metric"]: r["score"] for r in results},
    )
    return EvaluationResponse(
        request_id=request_id,
        judge_model=JUDGE_MODEL,
        results=[EvalResultRecord.model_validate(row) for row in rows],
    )


@app.get("/evaluations", response_model=list[EvalResultRecord])
def list_evaluations(
    request_id: str | None = Query(None),
    limit: int = Query(20, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
):
    """Newest scores first. Optional filter: ?request_id=..."""
    query = db.query(EvalResult)
    if request_id:
        query = query.filter(EvalResult.request_id == request_id)
    return query.order_by(EvalResult.created_at.desc()).offset(offset).limit(limit).all()


# ---------- RAG ----------


@app.get("/rag/documents", response_model=list[RagDocument])
def rag_documents():
    """The built-in knowledge base, so you know what questions to ask."""
    return list_documents()


@app.post("/rag/ask", response_model=RagAskResponse)
def rag_ask(request: RagAskRequest, db: Session = Depends(get_db)):
    request_id = str(uuid.uuid4())
    start = time.perf_counter()

    with observation(
        "span",
        "rag-request",
        input=request.question,
        metadata={"request_id": request_id, "top_k": request.top_k},
    ) as root:
        trace_id = current_trace_id()

        # Step 1: retrieval (its own span, so you can see it in Langfuse)
        with observation("span", "retrieve", input=request.question) as step:
            sources = retrieve(request.question, request.top_k)
            step.update(output=[{"doc_id": s["doc_id"], "score": s["score"]} for s in sources])

        # Step 2: answer from the retrieved chunks
        try:
            result = ask_groq(
                request_id=request_id,
                prompt=build_prompt(request.question, sources),
                model=request.model,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
            )
        except Exception as e:
            status_code, detail = map_error(e)
            logger.error("rag request_id=%s failed: %s", request_id, detail)
            root.update(level="ERROR", status_message=detail)
            save_request(
                db,
                request_id=request_id,
                trace_id=trace_id,
                model=request.model or DEFAULT_MODEL,
                prompt=request.question,
                status="error",
                error_message=detail,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                latency_ms=round((time.perf_counter() - start) * 1000, 2),
            )
            raise HTTPException(status_code=status_code, detail=detail)

        root.update(output=result["answer"])
        # We store the plain question as the prompt; the retrieved chunks go in rag_contexts
        save_request(
            db,
            request_id=request_id,
            trace_id=trace_id,
            model=result["model"],
            prompt=request.question,
            response=result["answer"],
            status="success",
            finish_reason=result["finish_reason"],
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            latency_ms=result["latency_ms"],
            prompt_tokens=result["prompt_tokens"],
            completion_tokens=result["completion_tokens"],
            total_tokens=result["total_tokens"],
            estimated_cost_usd=result["estimated_cost_usd"],
        )
        save_rag_context(db, request_id, request.question, sources)
        logger.info(
            "rag request_id=%s trace_id=%s sources=%s finish=%s",
            request_id, trace_id, [s["doc_id"] for s in sources], result["finish_reason"],
        )
        return {
            **result,
            "trace_id": trace_id,
            "question": request.question,
            "sources": sources,
        }


@app.post("/rag/evaluate/{request_id}", response_model=EvaluationResponse)
def rag_evaluate(request_id: str, db: Session = Depends(get_db)):
    """Score a saved /rag/ask answer on the RAG triad. Takes roughly 30 to 90 seconds."""
    record = get_evaluable_request(db, request_id)

    rag = db.query(RagContext).filter(RagContext.request_id == request_id).first()
    if rag is None:
        raise HTTPException(
            status_code=400,
            detail="This request did not come from /rag/ask, so it has no retrieved chunks. "
            "Use POST /evaluate/{request_id} instead.",
        )
    contexts = [c["text"] for c in json.loads(rag.contexts_json)]
    if not contexts:
        raise HTTPException(
            status_code=400,
            detail="No documents were retrieved for this question, so there is nothing "
            "to compare the answer against.",
        )

    try:
        results = run_rag_evaluation(rag.question, record.response, contexts)
    except ImportError:
        raise HTTPException(status_code=500, detail=DEEPEVAL_MISSING)

    rows = save_eval_rows(db, request_id, results)
    logger.info(
        "rag evaluated request_id=%s scores=%s",
        request_id, {r["metric"]: r["score"] for r in results},
    )
    return EvaluationResponse(
        request_id=request_id,
        judge_model=JUDGE_MODEL,
        results=[EvalResultRecord.model_validate(row) for row in rows],
    )


@app.post("/rag/check", response_model=RagCheckResponse)
def rag_check(request: RagCheckRequest):
    """Score any question + answer + chunks you provide. Nothing is saved."""
    try:
        results = run_rag_evaluation(request.question, request.answer, request.contexts)
    except ImportError:
        raise HTTPException(status_code=500, detail=DEEPEVAL_MISSING)
    return RagCheckResponse(
        judge_model=JUDGE_MODEL,
        results=[MetricScore(**r) for r in results],
    )