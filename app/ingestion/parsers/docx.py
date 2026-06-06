"""
DOCX Parser using python-docx.

python-docx understands the internal XML structure of .docx files.
A .docx file is actually a ZIP archive containing XML files — python-docx
unpacks and parses them for you.

What we extract:
- Paragraphs (the main text body)
- Table cell text (tables in Word documents)

What we skip:
- Headers/footers (usually contain page numbers, document title)
- Comments and track changes
- Images (no text content)
"""

import logging
from pathlib import Path

from docx import Document
from docx.opc.exceptions import PackageNotFoundError

from app.ingestion.models import ParsedDocument
from app.core.exceptions import DocumentParseError

logger = logging.getLogger(__name__)


def parse_docx(file_path: Path) -> ParsedDocument:
    """
    Extract all text from a .docx Word document.

    Strategy:
    - Extract all non-empty paragraphs in reading order
    - Extract text from all table cells
    - Join with newlines

    Args:
        file_path: Path to the .docx file.

    Returns:
        ParsedDocument with full extracted text.

    Raises:
        DocumentParseError: If the file is corrupt or not a valid .docx.
    """
    logger.info("Parsing DOCX | file=%s", file_path.name)

    try:
        doc = Document(str(file_path))
    except (PackageNotFoundError, Exception) as exc:
        raise DocumentParseError(
            f"Cannot read DOCX '{file_path.name}': {exc}"
        ) from exc

    text_parts = []

    # ── Extract paragraphs ────────────────────────────────────────────────────
    # doc.paragraphs gives every paragraph in the document in reading order.
    # An empty paragraph (just a newline in Word) has text == "" — we skip those.
    paragraph_count = 0
    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            text_parts.append(text)
            paragraph_count += 1

    # ── Extract table content ─────────────────────────────────────────────────
    # Tables in Word are separate from paragraphs.
    # We iterate each table → each row → each cell → extract text.
    table_count = 0
    for table in doc.tables:
        for row in table.rows:
            row_texts = []
            for cell in row.cells:
                cell_text = cell.text.strip()
                if cell_text:
                    row_texts.append(cell_text)
            if row_texts:
                # Join cells with " | " to make table rows readable as text
                text_parts.append(" | ".join(row_texts))
        table_count += 1

    if not text_parts:
        raise DocumentParseError(
            f"No text could be extracted from '{file_path.name}'."
        )

    full_text = "\n".join(text_parts)

    logger.info(
        "DOCX parsed | file=%s | paragraphs=%d | tables=%d | chars=%d | words=%d",
        file_path.name, paragraph_count, table_count,
        len(full_text), len(full_text.split()),
    )

    return ParsedDocument(
        text=full_text,
        source_file=file_path.name,
        file_type="docx",
        metadata={
            "num_paragraphs": paragraph_count,
            "num_tables": table_count,
        },
    )
