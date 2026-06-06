"""
HTML Parser using BeautifulSoup4.

HTML files contain a mix of content and structure (tags, CSS, JS).
We only want the readable text — not the HTML scaffolding.

BeautifulSoup parses the HTML tree and lets us navigate and extract
specific elements, or strip all tags and get the raw text.

Strategy:
1. Remove noise elements: <script>, <style>, <nav>, <header>, <footer>
2. Try to find the main content area (<main>, <article>, <body>)
3. Extract clean text with whitespace normalisation
"""

import logging
import re
from pathlib import Path

from bs4 import BeautifulSoup

from app.ingestion.models import ParsedDocument
from app.core.exceptions import DocumentParseError

logger = logging.getLogger(__name__)

# Tags that contain no useful readable content
_NOISE_TAGS = ["script", "style", "nav", "header", "footer", "aside", "noscript"]

# Preferred content container tags (tried in order)
_CONTENT_TAGS = ["main", "article", "section", "div[role=main]"]


def parse_html(file_path: Path) -> ParsedDocument:
    """
    Extract clean readable text from an HTML file.

    Args:
        file_path: Path to the .html file.

    Returns:
        ParsedDocument with extracted text and page title.

    Raises:
        DocumentParseError: If the file cannot be read or parsed.
    """
    logger.info("Parsing HTML | file=%s", file_path.name)

    try:
        raw_html = file_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise DocumentParseError(
            f"Cannot read HTML file '{file_path.name}': {exc}"
        ) from exc

    soup = BeautifulSoup(raw_html, "html.parser")

    # ── Extract page title ────────────────────────────────────────────────────
    title_tag = soup.find("title")
    page_title = title_tag.get_text(strip=True) if title_tag else file_path.stem

    # ── Remove noise elements ─────────────────────────────────────────────────
    # Decompose() removes the tag AND its contents from the tree entirely.
    for tag_name in _NOISE_TAGS:
        for tag in soup.find_all(tag_name):
            tag.decompose()

    # ── Find the main content area ────────────────────────────────────────────
    # Some HTML pages have a clear main content area (<main> or <article>).
    # Using that avoids extracting repeated navigation text.
    # If none found, fall back to <body>, then the full document.
    content_root = (
        soup.find("main")
        or soup.find("article")
        or soup.find("body")
        or soup
    )

    # ── Extract and clean text ────────────────────────────────────────────────
    # get_text(separator=" ") replaces each tag boundary with a space,
    # so "Hello<br>World" becomes "Hello World" instead of "HelloWorld".
    raw_text = content_root.get_text(separator="\n", strip=True)

    # Normalise whitespace:
    # - Replace 3+ consecutive newlines with 2 (paragraph breaks are enough)
    # - Strip leading/trailing whitespace from each line
    lines = [line.strip() for line in raw_text.splitlines()]
    lines = [line for line in lines if line]  # remove blank lines
    cleaned_text = "\n".join(lines)

    # Collapse excessive blank lines
    cleaned_text = re.sub(r"\n{3,}", "\n\n", cleaned_text)

    if not cleaned_text.strip():
        raise DocumentParseError(
            f"No text could be extracted from '{file_path.name}'."
        )

    logger.info(
        "HTML parsed | file=%s | title=%s | chars=%d | words=%d",
        file_path.name, page_title[:50], len(cleaned_text), len(cleaned_text.split()),
    )

    return ParsedDocument(
        text=cleaned_text,
        source_file=file_path.name,
        file_type="html",
        metadata={"title": page_title},
    )
