"""
Custom exception hierarchy for the RAG Platform.

Why a custom hierarchy?
  - Catching RAGBaseException catches every RAG-specific error in one place.
  - Catching LLMError catches only LLM-related errors without touching
    retrieval or parsing errors.
  - FastAPI error handlers can map these to specific HTTP status codes.
  - Log messages become more descriptive than generic Python exceptions.
"""


class RAGBaseException(Exception):
    """Base class for all RAG Platform exceptions."""


# ── Ingestion ─────────────────────────────────────────────────────────────────

class DocumentParseError(RAGBaseException):
    """Raised when a document file cannot be parsed (corrupt, wrong format, etc.)."""


class UnsupportedFileTypeError(RAGBaseException):
    """Raised when a file with an unsupported extension is submitted for ingestion."""

    def __init__(self, file_type: str) -> None:
        self.file_type = file_type
        super().__init__(
            f"Unsupported file type: '{file_type}'. "
            f"Supported types: pdf, docx, html, md"
        )


class ChunkingError(RAGBaseException):
    """Raised when the text chunking step fails."""


# ── Embeddings ────────────────────────────────────────────────────────────────

class EmbeddingError(RAGBaseException):
    """Raised when embedding generation fails."""


# ── Vector Store ──────────────────────────────────────────────────────────────

class VectorStoreError(RAGBaseException):
    """Raised when a ChromaDB operation (store, retrieve, delete) fails."""


# ── Retrieval ─────────────────────────────────────────────────────────────────

class RetrievalError(RAGBaseException):
    """Raised when the retrieval pipeline fails to return results."""


# ── LLM ───────────────────────────────────────────────────────────────────────

class LLMError(RAGBaseException):
    """Base class for LLM-related errors."""


class LLMTimeoutError(LLMError):
    """Raised when the LLM does not respond within the configured timeout."""


class LLMConnectionError(LLMError):
    """Raised when the LLM server cannot be reached (not running, wrong URL)."""


class LLMResponseError(LLMError):
    """Raised when the LLM returns an unexpected or malformed response."""
