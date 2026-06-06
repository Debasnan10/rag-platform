"""
LLM Provider abstraction layer.

The LLMProvider abstract class defines a CONTRACT — it says:
  "Any LLM this system uses MUST be able to do these two things."

The rest of the codebase (QueryService, API routes, tests) only ever
talks to LLMProvider. They have no idea whether the actual LLM is
Ollama, OpenAI, Groq, or a mock in a test.

This means:
  - Swapping Ollama for OpenAI = write one new class, change one config line.
  - Testing the query pipeline = pass in a FakeLLMProvider, no real LLM needed.
  - Adding a second provider = zero changes to existing code.

This pattern is called the "Strategy Pattern" or "Dependency Inversion".
It is one of the most important design decisions in this project.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class LLMResponse:
    """
    Structured, typed return value from any LLM provider.

    Using a dataclass instead of a raw dict means:
      - You get IDE autocomplete on result.answer
      - You get a TypeError if a field is missing
      - The caller never has to know which provider was used
    """

    answer: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LLMProvider(ABC):
    """
    Abstract base class (interface) for LLM providers.

    To add a new provider:
      1. Create a file like app/llm/openai.py
      2. Define class OpenAIProvider(LLMProvider)
      3. Implement generate() and health_check()
      4. That's it. Nothing else in the codebase changes.
    """

    @abstractmethod
    def generate(self, question: str, context_chunks: list[str]) -> LLMResponse:
        """
        Generate an answer grounded in the provided context chunks.

        Args:
            question:       The user's natural language question.
            context_chunks: Relevant document excerpts retrieved for this question.
                            The LLM must answer using ONLY these excerpts.

        Returns:
            LLMResponse containing the answer and token usage metadata.

        Raises:
            LLMTimeoutError:    If the LLM does not respond in time.
            LLMConnectionError: If the LLM server is unreachable.
            LLMError:           For all other LLM failures.
        """
        ...

    @abstractmethod
    def health_check(self) -> bool:
        """
        Check whether this LLM provider is reachable and ready.

        Returns:
            True if the provider can accept requests, False otherwise.
            Should never raise — catch all exceptions and return False.
        """
        ...
