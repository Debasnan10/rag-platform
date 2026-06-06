"""
Phase 1 Smoke Tests

These tests verify that the project foundation works correctly
WITHOUT needing Ollama running or any external services.

Run with:  pytest tests/test_smoke.py -v
"""

import pytest
from unittest.mock import patch, MagicMock

from app.core.config import settings
from app.core.logging import setup_logging, get_logger, set_correlation_id, get_correlation_id
from app.core.exceptions import (
    RAGBaseException, LLMError, LLMTimeoutError,
    LLMConnectionError, UnsupportedFileTypeError,
)
from app.llm.base import LLMProvider, LLMResponse
from app.llm.ollama import OllamaProvider
from app.llm.prompt import build_rag_prompt, RAG_SYSTEM_PROMPT


# ── Config ────────────────────────────────────────────────────────────────────

class TestSettings:
    def test_settings_load_with_defaults(self):
        """Settings should load successfully using default values."""
        assert settings.ollama_model is not None
        assert settings.chunk_size > 0
        assert settings.chunk_overlap < settings.chunk_size
        assert settings.retrieval_top_k > settings.rerank_top_k

    def test_settings_types(self):
        """All settings should have correct Python types."""
        assert isinstance(settings.ollama_base_url, str)
        assert isinstance(settings.ollama_timeout, int)
        assert isinstance(settings.chunk_size, int)
        assert isinstance(settings.embedding_batch_size, int)


# ── Logging ───────────────────────────────────────────────────────────────────

class TestLogging:
    def test_setup_logging_does_not_raise(self):
        """Logging setup should configure the root logger without errors."""
        setup_logging("INFO")
        setup_logging("DEBUG")  # calling twice should be safe

    def test_get_logger_returns_logger(self):
        """get_logger should return a usable Logger instance."""
        setup_logging("INFO")
        logger = get_logger("test.module")
        assert logger.name == "test.module"

    def test_correlation_id_generated_if_missing(self):
        """get_correlation_id() should generate a value even when none is set."""
        # Reset by setting None equivalent — create a fresh context
        cid = get_correlation_id()
        assert cid is not None
        assert len(cid) > 0

    def test_correlation_id_set_and_get(self):
        """set_correlation_id() should persist and be retrievable."""
        set_correlation_id("test-abc")
        assert get_correlation_id() == "test-abc"

    def test_logger_can_log_messages(self, capsys):
        """Logger should write messages without crashing."""
        setup_logging("DEBUG")
        logger = get_logger("test.smoke")
        logger.info("This is a smoke test log line")
        # No assertion on output content — just check it doesn't raise


# ── Exceptions ────────────────────────────────────────────────────────────────

class TestExceptions:
    def test_exception_hierarchy(self):
        """All custom exceptions should be subclasses of RAGBaseException."""
        assert issubclass(LLMError, RAGBaseException)
        assert issubclass(LLMTimeoutError, LLMError)
        assert issubclass(LLMConnectionError, LLMError)

    def test_unsupported_file_type_error_message(self):
        """UnsupportedFileTypeError should include the file type in the message."""
        exc = UnsupportedFileTypeError(".xyz")
        assert ".xyz" in str(exc)
        assert exc.file_type == ".xyz"

    def test_catching_base_exception_catches_all(self):
        """Catching RAGBaseException should catch any RAG-specific error."""
        with pytest.raises(RAGBaseException):
            raise LLMTimeoutError("Timed out")


# ── LLM Provider Interface ────────────────────────────────────────────────────

class TestLLMProviderInterface:
    def test_cannot_instantiate_abstract_class(self):
        """LLMProvider is abstract — instantiating it directly should raise TypeError."""
        with pytest.raises(TypeError):
            LLMProvider()

    def test_llm_response_total_tokens(self):
        """LLMResponse.total_tokens should sum prompt and completion tokens."""
        resp = LLMResponse(
            answer="42",
            model="test-model",
            prompt_tokens=100,
            completion_tokens=20,
            latency_ms=500.0,
        )
        assert resp.total_tokens == 120


# ── Prompt Builder ────────────────────────────────────────────────────────────

class TestPromptBuilder:
    def test_prompt_contains_question(self):
        """The built prompt must contain the original question."""
        prompt = build_rag_prompt("What is the refund policy?", ["30-day returns accepted."])
        assert "What is the refund policy?" in prompt

    def test_prompt_contains_all_chunks(self):
        """All provided context chunks must appear in the prompt."""
        chunks = ["The sky is blue.", "Water boils at 100C.", "Paris is the capital of France."]
        prompt = build_rag_prompt("What color is the sky?", chunks)
        for chunk in chunks:
            assert chunk in prompt

    def test_prompt_numbers_excerpts(self):
        """Chunks should be numbered as [Excerpt 1], [Excerpt 2], etc."""
        chunks = ["First chunk.", "Second chunk."]
        prompt = build_rag_prompt("question", chunks)
        assert "[Excerpt 1]" in prompt
        assert "[Excerpt 2]" in prompt

    def test_empty_chunks_handled_gracefully(self):
        """Empty context list should not crash — produces a fallback message."""
        prompt = build_rag_prompt("question with no context", [])
        assert "No relevant excerpts" in prompt

    def test_system_prompt_is_non_empty(self):
        """The system prompt constant should exist and be meaningful."""
        assert len(RAG_SYSTEM_PROMPT.strip()) > 50


# ── Ollama Provider ───────────────────────────────────────────────────────────

class TestOllamaProvider:
    def test_health_check_returns_false_when_server_not_running(self):
        """health_check() must return False (not raise) when Ollama is not running."""
        provider = OllamaProvider(
            base_url="http://localhost:19999",  # nothing running here
            model="llama3.2:3b",
            timeout=2,
        )
        result = provider.health_check()
        assert result is False

    @patch("app.llm.ollama.httpx.post")
    def test_generate_parses_successful_response(self, mock_post):
        """generate() should correctly parse a well-formed Ollama API response."""
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "message": {"role": "assistant", "content": "The sky is blue."},
            "usage": {"prompt_tokens": 80, "completion_tokens": 15},
        }
        mock_resp.raise_for_status = MagicMock()
        mock_post.return_value = mock_resp

        provider = OllamaProvider(base_url="http://localhost:11434", model="llama3.2:3b")
        result = provider.generate(
            question="What color is the sky?",
            context_chunks=["Clear skies appear blue due to Rayleigh scattering."],
        )

        assert result.answer == "The sky is blue."
        assert result.model == "llama3.2:3b"
        assert result.prompt_tokens == 80
        assert result.completion_tokens == 15
        assert result.total_tokens == 95
        assert result.latency_ms >= 0

    @patch("app.llm.ollama.httpx.post")
    def test_generate_raises_on_timeout(self, mock_post):
        """generate() should raise LLMTimeoutError when httpx times out."""
        import httpx as httpx_lib
        mock_post.side_effect = httpx_lib.TimeoutException("timed out")

        provider = OllamaProvider(base_url="http://localhost:11434", model="llama3.2:3b")
        with pytest.raises(LLMTimeoutError):
            provider.generate("question", ["context"])

    @patch("app.llm.ollama.httpx.post")
    def test_generate_raises_on_connection_error(self, mock_post):
        """generate() should raise LLMConnectionError when Ollama is unreachable."""
        import httpx as httpx_lib
        mock_post.side_effect = httpx_lib.ConnectError("connection refused")

        provider = OllamaProvider(base_url="http://localhost:11434", model="llama3.2:3b")
        with pytest.raises(LLMConnectionError):
            provider.generate("question", ["context"])
