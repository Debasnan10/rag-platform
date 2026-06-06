"""
Prompt templates for the RAG pipeline.

A prompt has two parts:
  - SYSTEM prompt: tells the LLM its role and rules. Sent once per conversation.
  - USER prompt:   the actual question + retrieved context. Sent per query.

Why keep prompts in a separate file?
  Prompts are the most frequently tweaked part of a RAG system. Keeping them
  here means you change the prompt without touching the LLM provider logic.
  You can also write tests that verify the prompt format independently.
"""

RAG_SYSTEM_PROMPT = """You are a precise question-answering assistant.
Your job is to answer questions using ONLY the provided context excerpts.

Rules:
- Base your answer entirely on the provided context. Do not use outside knowledge.
- If the context does not contain enough information, say exactly:
  "I don't have enough information in the provided documents to answer this question."
- Be concise and direct.
- When possible, reference which excerpt supports your answer (e.g. "According to Excerpt 2...").
- Do not speculate or make up information."""


RAG_USER_TEMPLATE = """Context excerpts retrieved from documents:

{context}

---
Question: {question}

Answer:"""


def build_rag_prompt(question: str, context_chunks: list[str]) -> str:
    """
    Assemble the user-turn prompt from a question and retrieved chunks.

    Each chunk is numbered so the LLM can reference it in its answer,
    and so you can trace which chunks contributed to the response.

    Args:
        question:       The user's question.
        context_chunks: Ordered list of text chunks (most relevant first).

    Returns:
        Formatted string ready to send as the user message to the LLM.

    Example:
        >>> prompt = build_rag_prompt("What is the return policy?", ["Returns are accepted within 30 days."])
        >>> "[Excerpt 1]" in prompt
        True
        >>> "What is the return policy?" in prompt
        True
    """
    if not context_chunks:
        # Edge case: retrieval returned nothing. The LLM will say it doesn't know.
        numbered_context = "[No relevant excerpts found in the document store.]"
    else:
        numbered_context = "\n\n".join(
            f"[Excerpt {i + 1}]\n{chunk.strip()}"
            for i, chunk in enumerate(context_chunks)
        )

    return RAG_USER_TEMPLATE.format(
        context=numbered_context,
        question=question.strip(),
    )
