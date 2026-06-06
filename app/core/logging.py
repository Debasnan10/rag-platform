"""
Structured logging with correlation IDs.

Every HTTP request gets a unique correlation_id (a short UUID).
This ID is attached to every log line produced while handling that request.
When something goes wrong, you filter logs by correlation_id and see the
exact sequence of events for that single request — retrieval, reranking,
LLM call, everything.

Usage:
    # At app startup (once):
    setup_logging(settings.log_level)

    # In any module:
    from app.core.logging import get_logger
    logger = get_logger(__name__)
    logger.info("Something happened", extra={"key": "value"})

    # In FastAPI middleware, set the correlation ID per request:
    set_correlation_id(str(uuid.uuid4())[:8])
"""

import logging
import sys
import uuid
from contextvars import ContextVar
from typing import Optional

# ContextVar holds the correlation ID for the current async context (one per request).
# Unlike a global variable, ContextVar is safe in async code — each request
# gets its own isolated copy of this variable.
_correlation_id_var: ContextVar[Optional[str]] = ContextVar(
    "correlation_id", default=None
)


def set_correlation_id(cid: str) -> None:
    """Set the correlation ID for the current request context."""
    _correlation_id_var.set(cid)


def get_correlation_id() -> str:
    """
    Get the current correlation ID.
    Generates a new one if none has been set (e.g. in tests or CLI scripts).
    """
    cid = _correlation_id_var.get()
    if cid is None:
        cid = str(uuid.uuid4())[:8]
        _correlation_id_var.set(cid)
    return cid


class _CorrelationIdFilter(logging.Filter):
    """
    Injects correlation_id into every LogRecord so the formatter can use it.
    Without this filter, %(correlation_id)s in the format string would crash.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        record.correlation_id = get_correlation_id()
        return True


def setup_logging(level: str = "INFO") -> None:
    """
    Configure the root logger once at application startup.
    All subsequent get_logger() calls inherit this configuration.
    """
    log_level = getattr(logging, level.upper(), logging.INFO)

    # Format: timestamp | level | correlation_id | module | message
    fmt = "%(asctime)s | %(levelname)-8s | %(correlation_id)s | %(name)-30s | %(message)s"
    formatter = logging.Formatter(fmt, datefmt="%Y-%m-%dT%H:%M:%SZ")

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    handler.addFilter(_CorrelationIdFilter())

    root = logging.getLogger()
    root.setLevel(log_level)
    root.handlers.clear()
    root.addHandler(handler)

    # Quieten noisy third-party libraries
    for noisy in ("httpx", "httpcore", "chromadb", "sentence_transformers", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """
    Return a named logger. Call setup_logging() once at startup first.

    Example:
        logger = get_logger(__name__)
        logger.info("Retrieving chunks | query_len=%d", len(query))
    """
    return logging.getLogger(name)
