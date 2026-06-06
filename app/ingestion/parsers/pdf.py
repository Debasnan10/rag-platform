"""
PDF Parser using pypdf.

pypdf reads PDF files in pure Python — no external binaries needed.
It extracts text page by page, which lets us track page numbers.

Limitation: pypdf cannot extract text from scanned/image PDFs
(those require OCR tools like tesseract). Our fixture PDF is
text-based so this is fine.
"""

import logging
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.ingestion.models import ParsedDocument
from app.core.exceptions import DocumentParseError

logger = logging.getLogger(__name__)


def parse_pdf(file_path: Path) -> ParsedDocument:
    """
    Extract all text from a PDF file, preserving page structure.

    Strategy:
    - Read each page individually (preserves page number info)
    - Join pages with double newline (acts as a natural paragraph break)
    - Attach page count to metadata

    Args:
        file_path: Path to the .pdf file.

    Returns:
        ParsedDocument with full extracted text.

    Raises:
        DocumentParseError: If the file is corrupt, encrypted, or unreadable.
    """
    logger.info("Parsing PDF | file=%s", file_path.name)

    try:
        reader = PdfReader(str(file_path))
    except PdfReadError as exc:
        raise DocumentParseError(
            f"Cannot read PDF '{file_path.name}': {exc}"
        ) from exc

    if reader.is_encrypted:
        raise DocumentParseError(
            f"PDF '{file_path.name}' is encrypted. "
            f"Please provide an unencrypted version."
        )

    page_texts = []
    for page_num, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
            text = text.strip()
            if text:
                page_texts.append(text)
                logger.debug("  Page %d: %d chars extracted", page_num, len(text))
            else:
                logger.warning("  Page %d: no text extracted (possibly scanned)", page_num)
        except Exception as exc:  # noqa: BLE001
            logger.warning("  Page %d: extraction error — %s", page_num, exc)

    if not page_texts:
        raise DocumentParseError(
            f"No text could be extracted from '{file_path.name}'. "
            f"The PDF may be scanned or image-based."
        )

    full_text = "\n\n".join(page_texts)
    num_pages = len(reader.pages)

    logger.info(
        "PDF parsed | file=%s | pages=%d | chars=%d | words=%d",
        file_path.name, num_pages, len(full_text), len(full_text.split()),
    )

    return ParsedDocument(
        text=full_text,
        source_file=file_path.name,
        file_type="pdf",
        metadata={"num_pages": num_pages},
    )
