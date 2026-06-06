"""
FastAPI application factory.

Phase 1: minimal skeleton with a /health endpoint.
Phases 2-5 will add /ingest, /query, metrics middleware, and more.
"""

import logging
import uuid

from fastapi import FastAPI, Request

from app.core.config import settings
from app.core.logging import setup_logging, set_correlation_id, get_logger
from app.llm.ollama import OllamaProvider

# Configure logging once at startup
setup_logging(settings.log_level)
logger = get_logger(__name__)

app = FastAPI(
    title="RAG Platform",
    description="Enterprise Retrieval-Augmented Generation API",
    version="0.1.0",
    docs_url="/docs",    # Swagger UI  → http://localhost:8000/docs
    redoc_url="/redoc",  # ReDoc UI    → http://localhost:8000/redoc
)


@app.middleware("http")
async def correlation_id_middleware(request: Request, call_next):
    """
    Assign a unique correlation_id to every incoming request.
    This ID will appear in every log line for this request.
    It is also returned in the response header so callers can trace errors.
    """
    cid = str(uuid.uuid4())[:8]
    set_correlation_id(cid)
    response = await call_next(request)
    response.headers["X-Correlation-ID"] = cid
    return response


@app.get("/health", tags=["System"])
def health():
    """
    Liveness check. Returns service status and whether Ollama is reachable.
    Used by Docker Compose, load balancers, and monitoring tools.
    """
    provider = OllamaProvider(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        timeout=5,
    )
    ollama_ok = provider.health_check()

    logger.info("Health check | ollama=%s", "ok" if ollama_ok else "unreachable")

    return {
        "status": "ok",
        "environment": settings.environment,
        "ollama": "ok" if ollama_ok else "unreachable",
        "model": settings.ollama_model,
    }
