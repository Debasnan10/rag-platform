"""
Ollama LLM Provider — concrete implementation of LLMProvider.

Ollama (https://ollama.com) runs large language models locally on your
machine. No API key, no internet required, no per-token cost.

How Ollama works:
  - You run: ollama pull llama3.2:3b   (downloads the model once)
  - Ollama starts an HTTP server at http://localhost:11434
  - We POST to /api/chat with messages (system + user), get back a response.

This class only knows how to talk to Ollama.
The rest of the codebase only knows about LLMProvider.
"""

import time
import logging

import httpx

from app.llm.base import LLMProvider, LLMResponse
from app.llm.prompt import build_rag_prompt, RAG_SYSTEM_PROMPT
from app.core.exceptions import LLMError, LLMTimeoutError, LLMConnectionError, LLMResponseError

logger = logging.getLogger(__name__)


class OllamaProvider(LLMProvider):
    """
    LLM provider backed by a locally running Ollama instance.

    Usage:
        provider = OllamaProvider(
            base_url="http://localhost:11434",
            model="llama3.2:3b",
        )
        response = provider.generate("What is the return policy?", ["Returns within 30 days."])
        print(response.answer)
    """

    def __init__(self, base_url: str, model: str, timeout: int = 120) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        logger.info("OllamaProvider ready | model=%s | url=%s", model, base_url)

    def generate(self, question: str, context_chunks: list[str]) -> LLMResponse:
        """
        Build a RAG prompt, POST it to Ollama /api/chat, parse the response.

        The /api/chat endpoint accepts an OpenAI-style messages array:
          [ {"role": "system", "content": "..."}, {"role": "user", "content": "..."} ]
        and returns:
          { "message": {"role": "assistant", "content": "..."}, "usage": {...} }
        """
        user_prompt = build_rag_prompt(question, context_chunks)

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": RAG_SYSTEM_PROMPT},
                {"role": "user",   "content": user_prompt},
            ],
            "stream": False,  # wait for the full response before returning
        }

        logger.debug(
            "Calling Ollama | model=%s | chunks=%d | question_len=%d",
            self.model, len(context_chunks), len(question),
        )

        start = time.perf_counter()

        try:
            resp = httpx.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()

        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(
                f"Ollama timed out after {self.timeout}s. "
                f"Try a smaller model or increase OLLAMA_TIMEOUT."
            ) from exc

        except httpx.ConnectError as exc:
            raise LLMConnectionError(
                f"Cannot connect to Ollama at {self.base_url}. "
                f"Is Ollama running? Start it with: ollama serve"
            ) from exc

        except httpx.HTTPStatusError as exc:
            raise LLMError(
                f"Ollama returned HTTP {exc.response.status_code}: {exc.response.text}"
            ) from exc

        latency_ms = (time.perf_counter() - start) * 1000

        data = resp.json()

        # Parse the response
        try:
            answer = data["message"]["content"]
        except KeyError as exc:
            raise LLMResponseError(
                f"Unexpected Ollama response format: {data}"
            ) from exc

        # Token usage — Ollama includes this in the response
        usage = data.get("usage") or {}
        prompt_tokens     = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)

        logger.info(
            "Ollama done | latency_ms=%.0f | tokens=%d",
            latency_ms, prompt_tokens + completion_tokens,
        )

        return LLMResponse(
            answer=answer,
            model=self.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
        )

    def health_check(self) -> bool:
        """
        Verify Ollama is running AND the configured model is available.
        Logs a helpful warning if the model hasn't been pulled yet.
        """
        try:
            resp = httpx.get(f"{self.base_url}/api/tags", timeout=5)
            resp.raise_for_status()

            models = [m["name"] for m in resp.json().get("models", [])]
            model_available = any(self.model in m for m in models)

            if not model_available:
                logger.warning(
                    "Ollama is running but model '%s' is not available. "
                    "Pull it with: ollama pull %s",
                    self.model, self.model,
                )
            return True

        except Exception as exc:  # noqa: BLE001
            logger.warning("Ollama health check failed: %s", exc)
            return False
