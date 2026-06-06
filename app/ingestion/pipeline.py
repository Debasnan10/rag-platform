"""
Ingestion Pipeline — orchestrates parse → chunk → return chunks.

This is the single public API for Phase 2. Everything above this
(Phase 3 embeddings, Phase 5 API routes) calls IngestPipeline.run().

Flow:
    file_path
        │
        ▼
    parse_file()          ← detects type, calls correct parser
        │
        ▼
    ParsedDocument        ← full text + metadata
        │
        ▼
    RecursiveTextSplitter ← splits into chunks with overlap
        │
        ▼
    list[Chunk]           ← ready for embedding in Phase 3
"""

import logging
from pathlib import Path

from app.ingestion.models import ParsedDocument, Chunk
from app.ingestion.parsers import parse_file
from app.ingestion.chunker import RecursiveTextSplitter
from app.core.config import settings
from app.core.exceptions import DocumentParseError

logger = logging.getLogger(__name__)


class IngestPipeline:
    """
    Orchestrates the full ingestion flow for a single document.

    Usage:
        pipeline = IngestPipeline()
        chunks = pipeline.run(Path("tests/fixtures/medication_reference.pdf"))
        print(f"Got {len(chunks)} chunks")
        print(chunks[0].text)
        print(chunks[0].source_file)
    """

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> None:
        """
        Args:
            chunk_size:    Override config chunk size (tokens). Default: settings.chunk_size
            chunk_overlap: Override config overlap (tokens). Default: settings.chunk_overlap
        """
        self._splitter = RecursiveTextSplitter(
            chunk_size=chunk_size or settings.chunk_size,
            chunk_overlap=chunk_overlap or settings.chunk_overlap,
        )

    def run(self, file_path: Path) -> list[Chunk]:
        """
        Parse a document file and return its text chunks.

        Args:
            file_path: Absolute or relative path to the document.

        Returns:
            List of Chunk objects, ordered as they appear in the document.
            Empty list if the document has no extractable text.

        Raises:
            UnsupportedFileTypeError: For unsupported file extensions.
            DocumentParseError:       If the file cannot be parsed.
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise DocumentParseError(f"File not found: {file_path}")

        logger.info("Ingestion started | file=%s | size=%d bytes",
                    file_path.name, file_path.stat().st_size)

        # ── Step 1: Parse ─────────────────────────────────────────────────────
        parsed_doc: ParsedDocument = parse_file(file_path)

        # ── Step 2: Split into chunks ─────────────────────────────────────────
        slices = self._splitter.split(parsed_doc.text)

        if not slices:
            logger.warning("No chunks produced for %s", file_path.name)
            return []

        # ── Step 3: Build Chunk objects with metadata ─────────────────────────
        chunks: list[Chunk] = []
        for idx, sl in enumerate(slices):
            chunk = Chunk(
                text=sl.text,
                source_file=parsed_doc.source_file,
                file_type=parsed_doc.file_type,
                chunk_index=idx,
                char_start=sl.char_start,
                char_end=sl.char_end,
                page_number=self._estimate_page(
                    sl.char_start, parsed_doc
                ),
            )
            chunks.append(chunk)

        logger.info(
            "Ingestion complete | file=%s | chunks=%d | avg_words=%.0f",
            file_path.name,
            len(chunks),
            sum(c.word_count for c in chunks) / len(chunks),
        )

        return chunks

    def _estimate_page(
        self, char_start: int, doc: ParsedDocument
    ) -> int | None:
        """
        Estimate which page a character position falls on.
        Only meaningful for PDFs (returns None for other formats).

        Uses a simple proportion: if char_start is 30% through the text
        and there are 6 pages, the chunk is probably on page 2.
        """
        if doc.file_type != "pdf":
            return None

        num_pages = doc.metadata.get("num_pages", 1)
        if num_pages <= 1 or doc.char_count == 0:
            return 1

        proportion = char_start / doc.char_count
        estimated_page = int(proportion * num_pages) + 1
        return min(estimated_page, num_pages)
