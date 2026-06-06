from typing import Literal
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    All configuration for the RAG Platform, loaded from environment variables
    or a .env file. Pydantic validates every value at startup — if something
    is wrong or missing, the app fails immediately with a clear error message
    instead of crashing mysteriously later.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",  # silently ignore unknown env vars
    )

    # ── LLM ──────────────────────────────────────────────────────────────────
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="URL of the running Ollama server.",
    )
    ollama_model: str = Field(
        default="llama3.2:3b",
        description="Ollama model name. Pull it first: ollama pull llama3.2:3b",
    )
    ollama_timeout: int = Field(
        default=120,
        description="Seconds before an Ollama request is considered timed out.",
    )

    # ── Embeddings ────────────────────────────────────────────────────────────
    embedding_model: str = Field(
        default="all-MiniLM-L6-v2",
        description="sentence-transformers model name. Downloads automatically on first use.",
    )
    embedding_batch_size: int = Field(
        default=32,
        description="Number of chunks to embed in one batch.",
    )

    # ── Chunking ──────────────────────────────────────────────────────────────
    chunk_size: int = Field(
        default=500,
        description="Target chunk size in tokens.",
    )
    chunk_overlap: int = Field(
        default=50,
        description="Token overlap between adjacent chunks to preserve boundary context.",
    )

    # ── ChromaDB ─────────────────────────────────────────────────────────────
    chroma_host: str = Field(default="localhost")
    chroma_port: int = Field(default=8001)
    chroma_collection: str = Field(
        default="rag_documents",
        description="Default ChromaDB collection name.",
    )

    # ── API ───────────────────────────────────────────────────────────────────
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    log_level: str = Field(default="INFO")
    environment: Literal["development", "production"] = Field(default="development")

    # ── Retrieval ─────────────────────────────────────────────────────────────
    retrieval_top_k: int = Field(
        default=10,
        description="Chunks fetched from the vector store before reranking.",
    )
    rerank_top_k: int = Field(
        default=4,
        description="Chunks kept after reranking — these become the LLM context.",
    )


# Single shared instance — import this everywhere: from app.core.config import settings
settings = Settings()
