"""
Parser registry and file type detector.

This is the single entry point for all parsing.
Callers do:
    from app.ingestion.parsers import parse_file
    doc = parse_file(Path("medication_reference.pdf"))

They never need to import the individual parsers directly.
Adding a new format means: write a parser + add one line here.
"""

from pathlib import Path

from app.ingestion.models import ParsedDocument
from app.core.exceptions import UnsupportedFileTypeError

from .pdf import parse_pdf
from .docx import parse_docx
from .html import parse_html
from .markdown import parse_markdown

# Maps file extension → parser function
# Adding a new format: add the extension here and write a parser module.
_PARSER_REGISTRY: dict = {
    ".pdf":      parse_pdf,
    ".docx":     parse_docx,
    ".html":     parse_html,
    ".htm":      parse_html,
    ".md":       parse_markdown,
    ".markdown": parse_markdown,
}

SUPPORTED_EXTENSIONS = list(_PARSER_REGISTRY.keys())


def parse_file(file_path: Path) -> ParsedDocument:
    """
    Detect the file type and route to the correct parser.

    Args:
        file_path: Path to any supported document file.

    Returns:
        ParsedDocument with extracted text and metadata.

    Raises:
        UnsupportedFileTypeError: If the file extension is not supported.
        DocumentParseError:       If parsing fails (corrupt file, etc.).
    """
    ext = file_path.suffix.lower()
    parser = _PARSER_REGISTRY.get(ext)

    if parser is None:
        raise UnsupportedFileTypeError(ext)

    return parser(file_path)
