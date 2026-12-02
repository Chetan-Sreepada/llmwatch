import os
import shutil
import tempfile
import uuid
from contextlib import contextmanager
from types import SimpleNamespace

# These must be set BEFORE any backend or database module is imported.
_TEST_DIR = tempfile.mkdtemp(prefix="llmwatch_test_")
os.environ["LLMWATCH_DB_PATH"] = os.path.join(_TEST_DIR, "test.db")
os.environ["LANGFUSE_PUBLIC_KEY"] = ""
os.environ["LANGFUSE_SECRET_KEY"] = ""
os.environ["GROQ_API_KEY"] = "test-key-not-real"
os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "YES"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from backend import groq_client, main  # noqa: E402
from database.db import Base, SessionLocal, engine  # noqa: E402
from database.models import LLMRequest  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def cleanup_temp_dir():
    yield
    engine.dispose()
    shutil.rmtree(_TEST_DIR, ignore_errors=True)


@pytest.fixture(autouse=True)
def fresh_database():
    """Every test starts with empty tables."""
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield


@pytest.fixture(autouse=True)
def no_tracing(monkeypatch):
    """Replace Langfuse tracing with do-nothing versions."""

    class _Span:
        def update(self, **kwargs):
            pass

    @contextmanager
    def fake_observation(*args, **kwargs):
        yield _Span()

    monkeypatch.setattr(main, "observation", fake_observation)
    monkeypatch.setattr(groq_client, "observation", fake_observation)
    monkeypatch.setattr(main, "current_trace_id", lambda: "test-trace-id")
    monkeypatch.setattr(main, "check_connection", lambda: False)
    monkeypatch.setattr(main, "flush_traces", lambda: None)


class FakeGroq:
    """Stands in for the Groq client. Tests can change .reply or set .error."""

    def __init__(self):
        self.calls = []  # every set of arguments sent to "Groq"
        self.error = None  # set to an exception to make the next call fail
        self.reply = {
            "content": "Fake answer.",
            "finish_reason": "stop",
            "prompt_tokens": 80,
            "completion_tokens": 76,
            "model": "openai/gpt-oss-20b",
        }
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        r = self.reply
        return SimpleNamespace(
            model=r["model"],
            usage=SimpleNamespace(
                prompt_tokens=r["prompt_tokens"],
                completion_tokens=r["completion_tokens"],
                total_tokens=r["prompt_tokens"] + r["completion_tokens"],
            ),
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=r["content"]),
                    finish_reason=r["finish_reason"],
                )
            ],
        )


@pytest.fixture(autouse=True)
def fake_groq(monkeypatch):
    fake = FakeGroq()
    monkeypatch.setattr(groq_client, "get_client", lambda: fake)
    return fake


@pytest.fixture
def client():
    return TestClient(main.app)


@pytest.fixture
def seed():
    """Insert one row straight into the test database. Returns its request_id."""

    def _seed(**overrides):
        fields = {
            "request_id": str(uuid.uuid4()),
            "model": "openai/gpt-oss-20b",
            "prompt": "Hello?",
            "response": "Hi there.",
            "status": "success",
            "finish_reason": "stop",
            "temperature": 0.7,
            "max_tokens": 512,
            "latency_ms": 100.0,
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "total_tokens": 30,
            "estimated_cost_usd": 0.00001,
        }
        fields.update(overrides)
        with SessionLocal() as db:
            db.add(LLMRequest(**fields))
            db.commit()
        return fields["request_id"]

    return _seed