import logging
from contextlib import contextmanager

from backend.config import LANGFUSE_ENABLED

logger = logging.getLogger("llmwatch")

_langfuse = None

if LANGFUSE_ENABLED:
    try:
        from langfuse import get_client

        _langfuse = get_client()
    except Exception:
        logger.warning("Could not start Langfuse. Tracing is disabled.", exc_info=True)
else:
    logger.warning("Langfuse keys are missing in .env. Tracing is disabled.")


class _NoopObservation:
    """Stand-in used when Langfuse is off, so the rest of the code doesn't care."""

    def update(self, **kwargs):
        pass


@contextmanager
def observation(as_type: str, name: str, **kwargs):
    """Open a Langfuse span/generation. Works as 'with observation(...) as obs:'."""
    if _langfuse is None:
        yield _NoopObservation()
        return
    with _langfuse.start_as_current_observation(as_type=as_type, name=name, **kwargs) as obs:
        yield obs


def current_trace_id() -> str | None:
    """ID of the trace we are currently inside (None if tracing is off)."""
    if _langfuse is None:
        return None
    try:
        return _langfuse.get_current_trace_id()
    except Exception:
        return None


def check_connection() -> bool:
    """True if Langfuse accepts our keys and base URL."""
    if _langfuse is None:
        return False
    try:
        return bool(_langfuse.auth_check())
    except Exception as e:
        logger.warning("Langfuse authentication failed: %s", e)
        return False


def flush_traces() -> None:
    """Send any traces still waiting in the background queue."""
    if _langfuse is not None:
        try:
            _langfuse.flush()
        except Exception:
            logger.warning("Could not flush Langfuse traces", exc_info=True)