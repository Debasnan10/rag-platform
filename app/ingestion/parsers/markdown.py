"""
Markdown Parser.

Markdown is already human-readable plain text with light syntax markers.
Modern embedding models (trained on web data) handle raw Markdown well.

Our strategy: clean up the noisiest syntax markers while keeping the
content structure intact. We do NOT convert to HTML first because
that would require an extra library and would lose heading structure.

What we strip:
- Heading markers (# ## ###) — but keep the heading text
- Bold/italic markers (** * __)
- Inline code backticks (`)
- Horizontal rules (--- ***)
- HTML tags that sometimes appear in Markdown files
- Image syntax ![alt](url) — no text value
- Link syntax [text](url) — keep the link text

What we keep:
- All content text
- Table content (| col | col | → readable as-is)
- Code block content (the actual code text is meaningful)
- List markers replaced with clean bullets
"""

import logging
import re
from pathlib import Path

from app.ingestion.models import ParsedDocument
from app.core.exceptions import DocumentParseError

logger = logging.getLogger(__name__)


def parse_markdown(file_path: Path) -> ParsedDocument:
    """
    Extract clean text from a Markdown file.

    Args:
        file_path: Path to the .md file.

    Returns:
        ParsedDocument with cleaned text.

    Raises:
        DocumentParseError: If the file cannot be read.
    """
    logger.info("Parsing Markdown | file=%s", file_path.name)

    try:
        raw_text = file_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise DocumentParseError(
            f"Cannot read Markdown file '{file_path.name}': {exc}"
        ) from exc

    cleaned = _clean_markdown(raw_text)

    if not cleaned.strip():
        raise DocumentParseError(
            f"No text could be extracted from '{file_path.name}'."
        )

    # Count headings for metadata
    heading_count = len(re.findall(r"^#{1,6}\s", raw_text, re.MULTILINE))

    logger.info(
        "Markdown parsed | file=%s | headings=%d | chars=%d | words=%d",
        file_path.name, heading_count, len(cleaned), len(cleaned.split()),
    )

    return ParsedDocument(
        text=cleaned,
        source_file=file_path.name,
        file_type="markdown",
        metadata={"num_headings": heading_count},
    )


def _clean_markdown(text: str) -> str:
    """
    Strip Markdown syntax markers, returning clean readable text.
    Preserves structure through blank lines and natural paragraph breaks.
    """

    # ── Remove fenced code blocks (keep the code content) ────────────────────
    # ```python\ncode here\n``` → code here
    text = re.sub(r"```[^\n]*\n(.*?)```", r"\1", text, flags=re.DOTALL)

    # ── Remove inline HTML tags ───────────────────────────────────────────────
    # Convert <br> / <br /> to newlines first so table cell content is preserved
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    # Only strip proper HTML tags (start with a letter) — avoids eating
    # comparison operators like "< 30 minutes" or LaTeX expressions
    text = re.sub(r"</?[a-zA-Z][a-zA-Z0-9]*[^>]*>", "", text)

    # ── Strip image syntax entirely (no text value) ───────────────────────────
    # ![alt text](url) → (removed)
    text = re.sub(r"!\[.*?\]\(.*?\)", "", text)

    # ── Convert link syntax to just the link text ─────────────────────────────
    # [link text](url) → link text
    text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", text)

    # ── Strip heading markers (keep the heading text) ─────────────────────────
    # "## Section Title" → "Section Title"
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)

    # ── Strip bold and italic markers ─────────────────────────────────────────
    # **bold** → bold, *italic* → italic, __bold__ → bold, _italic_ → italic
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"\*(.+?)\*", r"\1", text)
    text = re.sub(r"__(.+?)__", r"\1", text)
    text = re.sub(r"_(.+?)_", r"\1", text)

    # ── Strip inline code backticks (keep the code text) ─────────────────────
    # `code` → code
    text = re.sub(r"`([^`]+)`", r"\1", text)

    # ── Remove horizontal rules ───────────────────────────────────────────────
    text = re.sub(r"^[-*_]{3,}\s*$", "", text, flags=re.MULTILINE)

    # ── Clean up list markers ─────────────────────────────────────────────────
    # "- item" → "item",  "* item" → "item"
    text = re.sub(r"^[\-\*\+]\s+", "", text, flags=re.MULTILINE)

    # ── Clean up blockquotes ──────────────────────────────────────────────────
    text = re.sub(r"^>\s*", "", text, flags=re.MULTILINE)

    # ── Final pass: remove any leftover bare ** markers ──────────────────────
    # Catches unclosed bold markers in table cells after regex pass
    text = text.replace("**", "")

    # ── Normalise whitespace ──────────────────────────────────────────────────
    # Collapse 3+ blank lines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()
