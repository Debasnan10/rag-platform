"""
Data models for the ingestion pipeline.

Two things flow through the pipeline:

  ParsedDocument  →  comes OUT of a parser  (raw text from a file)
  Chunk           →  comes OUT of the chunker (a slice of that text)

Using dataclasses means we get typed, readable objects instead of raw
dictionaries. IDE autocomplete works, and missing fields raise errors
at construction time instead of at runtime.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ParsedDocument:
    """
    The result of parsing a single file.
    Contains the full extracted text plus metadata about the source.

    Produced by: app/ingestion/parsers/*.py
    Consumed by: app/ingestion/chunker.py
    """

    text: str
    """Full plain text extracted from the file. All formatting stripped."""

    source_file: str
    """Just the filename (e.g. 'medication_reference.pdf'), not the full path."""

    file_type: str
    """One of: 'pdf', 'docx', 'html', 'markdown'"""

    metadata: dict = field(default_factory=dict)
    """
    Extra info about the source document.
    PDF:      {"num_pages": 6}
    DOCX:     {"num_paragraphs": 87}
    HTML:     {"title": "Clinical Guidelines..."}
    Markdown: {"num_headings": 21}
    """

    @property
    def word_count(self) -> int:
        return len(self.text.split())

    @property
    def char_count(self) -> int:
        return len(self.text)


@dataclass
class Chunk:
    """
    A single text chunk — a slice of a ParsedDocument ready to be embedded.

    Produced by: app/ingestion/chunker.py
    Consumed by: app/embeddings/service.py (Phase 3)

    Every chunk carries metadata so that when the RAG system retrieves it,
    the API response can tell the user exactly WHERE the answer came from.
    """

    text: str
    """The actual text content of this chunk (400-600 tokens worth)."""

    source_file: str
    """Filename this chunk came from. Used in source citations."""

    file_type: str
    """'pdf', 'docx', 'html', or 'markdown'"""

    chunk_index: int
    """0-based position of this chunk within the document. Chunk 0 is first."""

    char_start: int
    """Approximate character offset in the original document text."""

    char_end: int
    """Approximate end character offset."""

    page_number: Optional[int] = None
    """
    Approximate page number for PDFs. None for other formats.
    Approximate because chunks can span page boundaries.
    """

    @property
    def word_count(self) -> int:
        return len(self.text.split())

    @property
    def approx_tokens(self) -> int:
        """Rough token estimate: 1 token ≈ 4 characters."""
        return len(self.text) // 4

    def to_metadata_dict(self) -> dict:
        """
        Serialise metadata fields for storage in ChromaDB.
        ChromaDB stores metadata as flat dicts alongside vectors.
        """
        return {
            "source_file": self.source_file,
            "file_type": self.file_type,
            "chunk_index": self.chunk_index,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "page_number": self.page_number or 0,
            "word_count": self.word_count,
        }
