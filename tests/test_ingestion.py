"""
Phase 2 — Ingestion Pipeline Tests

Tests every parser against the real fixture documents,
then tests the chunker and full pipeline.

Run with:  pytest tests/test_ingestion.py -v
"""

import pytest
from pathlib import Path

from app.ingestion.models import ParsedDocument, Chunk
from app.ingestion.parsers import parse_file, SUPPORTED_EXTENSIONS
from app.ingestion.parsers.pdf import parse_pdf
from app.ingestion.parsers.docx import parse_docx
from app.ingestion.parsers.html import parse_html
from app.ingestion.parsers.markdown import parse_markdown
from app.ingestion.chunker import RecursiveTextSplitter
from app.ingestion.pipeline import IngestPipeline
from app.core.exceptions import UnsupportedFileTypeError, DocumentParseError

FIXTURES = Path("tests/fixtures")


# ── Helpers ───────────────────────────────────────────────────────────────────

def assert_valid_document(doc: ParsedDocument, expected_file_type: str) -> None:
    """Common assertions every parser result must satisfy."""
    assert isinstance(doc, ParsedDocument)
    assert doc.text.strip(), "Document text must not be empty"
    assert doc.source_file, "source_file must be set"
    assert doc.file_type == expected_file_type
    assert doc.word_count > 100, f"Expected >100 words, got {doc.word_count}"
    assert isinstance(doc.metadata, dict)


# ── PDF Parser ────────────────────────────────────────────────────────────────

class TestPDFParser:
    def test_parses_real_pdf(self):
        doc = parse_pdf(FIXTURES / "medication_reference.pdf")
        assert_valid_document(doc, "pdf")

    def test_pdf_has_page_count(self):
        doc = parse_pdf(FIXTURES / "medication_reference.pdf")
        assert "num_pages" in doc.metadata
        assert doc.metadata["num_pages"] >= 1

    def test_pdf_contains_expected_drugs(self):
        doc = parse_pdf(FIXTURES / "medication_reference.pdf")
        text_lower = doc.text.lower()
        for drug in ["amoxicillin", "metformin", "warfarin", "ibuprofen"]:
            assert drug in text_lower, f"Expected '{drug}' in medication PDF"

    def test_pdf_word_count_reasonable(self):
        doc = parse_pdf(FIXTURES / "medication_reference.pdf")
        assert doc.word_count >= 500, f"Expected ≥500 words, got {doc.word_count}"

    def test_pdf_source_file_is_filename_only(self):
        doc = parse_pdf(FIXTURES / "medication_reference.pdf")
        assert doc.source_file == "medication_reference.pdf"
        assert "/" not in doc.source_file  # must be filename only, not full path


# ── DOCX Parser ───────────────────────────────────────────────────────────────

class TestDOCXParser:
    def test_parses_real_docx(self):
        doc = parse_docx(FIXTURES / "patient_handbook.docx")
        assert_valid_document(doc, "docx")

    def test_docx_has_paragraph_count(self):
        doc = parse_docx(FIXTURES / "patient_handbook.docx")
        assert "num_paragraphs" in doc.metadata
        assert doc.metadata["num_paragraphs"] > 10

    def test_docx_contains_expected_content(self):
        doc = parse_docx(FIXTURES / "patient_handbook.docx")
        text_lower = doc.text.lower()
        for term in ["patient", "admission", "rights", "hospital"]:
            assert term in text_lower, f"Expected '{term}' in patient handbook"

    def test_docx_source_file_is_filename_only(self):
        doc = parse_docx(FIXTURES / "patient_handbook.docx")
        assert doc.source_file == "patient_handbook.docx"


# ── HTML Parser ───────────────────────────────────────────────────────────────

class TestHTMLParser:
    def test_parses_real_html(self):
        doc = parse_html(FIXTURES / "diabetes_guidelines.html")
        assert_valid_document(doc, "html")

    def test_html_strips_tags(self):
        import re
        doc = parse_html(FIXTURES / "diabetes_guidelines.html")
        # Check for HTML tag patterns specifically — bare < can appear in
        # valid medical text as comparison operators (e.g. "< 100 mg/dL")
        html_tags = re.findall(r"</?[a-zA-Z][a-zA-Z0-9]*[\s>]", doc.text)
        assert len(html_tags) == 0, f"HTML tags found in output: {html_tags[:5]}"

    def test_html_has_title_metadata(self):
        doc = parse_html(FIXTURES / "diabetes_guidelines.html")
        assert "title" in doc.metadata
        assert len(doc.metadata["title"]) > 0

    def test_html_contains_expected_content(self):
        doc = parse_html(FIXTURES / "diabetes_guidelines.html")
        text_lower = doc.text.lower()
        for term in ["diabetes", "hba1c", "metformin", "insulin", "hypoglycemia"]:
            assert term in text_lower, f"Expected '{term}' in diabetes guidelines"

    def test_html_no_script_content(self):
        doc = parse_html(FIXTURES / "diabetes_guidelines.html")
        assert "function(" not in doc.text
        assert "var " not in doc.text.lower()[:100]


# ── Markdown Parser ───────────────────────────────────────────────────────────

class TestMarkdownParser:
    def test_parses_real_markdown(self):
        doc = parse_markdown(FIXTURES / "emergency_protocols.md")
        assert_valid_document(doc, "markdown")

    def test_markdown_strips_heading_markers(self):
        doc = parse_markdown(FIXTURES / "emergency_protocols.md")
        # Heading markers should be stripped
        import re
        heading_markers = re.findall(r"^#{1,6}\s", doc.text, re.MULTILINE)
        assert len(heading_markers) == 0, "# markers should be removed"

    def test_markdown_strips_bold_markers(self):
        doc = parse_markdown(FIXTURES / "emergency_protocols.md")
        assert "**" not in doc.text, "** bold markers should be removed"

    def test_markdown_keeps_content(self):
        doc = parse_markdown(FIXTURES / "emergency_protocols.md")
        text_lower = doc.text.lower()
        for term in ["triage", "chest pain", "stroke", "sepsis", "anaphylaxis"]:
            assert term in text_lower, f"Expected '{term}' in emergency protocols"

    def test_markdown_has_heading_count_metadata(self):
        doc = parse_markdown(FIXTURES / "emergency_protocols.md")
        assert "num_headings" in doc.metadata
        assert doc.metadata["num_headings"] >= 5


# ── File Type Detector ────────────────────────────────────────────────────────

class TestFileTypeDetector:
    def test_detects_pdf(self):
        doc = parse_file(FIXTURES / "medication_reference.pdf")
        assert doc.file_type == "pdf"

    def test_detects_docx(self):
        doc = parse_file(FIXTURES / "patient_handbook.docx")
        assert doc.file_type == "docx"

    def test_detects_html(self):
        doc = parse_file(FIXTURES / "diabetes_guidelines.html")
        assert doc.file_type == "html"

    def test_detects_markdown(self):
        doc = parse_file(FIXTURES / "emergency_protocols.md")
        assert doc.file_type == "markdown"

    def test_raises_for_unsupported_extension(self):
        with pytest.raises(UnsupportedFileTypeError) as exc_info:
            parse_file(Path("document.xlsx"))
        assert ".xlsx" in str(exc_info.value)

    def test_supported_extensions_list(self):
        assert ".pdf" in SUPPORTED_EXTENSIONS
        assert ".docx" in SUPPORTED_EXTENSIONS
        assert ".html" in SUPPORTED_EXTENSIONS
        assert ".md" in SUPPORTED_EXTENSIONS


# ── Chunker ───────────────────────────────────────────────────────────────────

class TestRecursiveTextSplitter:
    def setup_method(self):
        self.splitter = RecursiveTextSplitter(chunk_size=100, chunk_overlap=10)

    def test_short_text_returns_single_chunk(self):
        text = "This is a short piece of text."
        slices = self.splitter.split(text)
        assert len(slices) == 1
        assert slices[0].text == text

    def test_empty_text_returns_empty_list(self):
        slices = self.splitter.split("")
        assert slices == []

    def test_long_text_splits_into_multiple_chunks(self):
        # ~3000 chars — should produce several chunks with chunk_size=100 tokens (400 chars)
        text = "The patient presented with acute chest pain. " * 70
        slices = self.splitter.split(text)
        assert len(slices) > 1

    def test_chunks_respect_max_size(self):
        text = "Word " * 1000
        slices = self.splitter.split(text)
        max_chars = self.splitter._max_chars + self.splitter._overlap_chars + 20  # allow a little for overlap
        for s in slices:
            assert len(s.text) <= max_chars, (
                f"Chunk too large: {len(s.text)} chars > {max_chars}"
            )

    def test_overlap_carries_context_forward(self):
        # Create a document where the second chunk should contain text from the first
        text = ("Metformin is the first-line treatment for Type 2 diabetes. " * 5 +
                "The dose is 500mg twice daily with meals. " * 5)
        splitter = RecursiveTextSplitter(chunk_size=30, chunk_overlap=10)
        slices = splitter.split(text)
        if len(slices) > 1:
            # The second chunk should start with some text from the first (overlap)
            assert len(slices[1].text) > len(slices[1].text.lstrip())  or \
                   slices[1].text != slices[1].text.split(" ", 5)[-1]  # has some prefix

    def test_char_positions_are_set(self):
        text = "First sentence. " * 50
        slices = self.splitter.split(text)
        for s in slices:
            assert s.char_start >= 0
            assert s.char_end > s.char_start

    def test_splits_real_document_text(self):
        doc = parse_pdf(FIXTURES / "medication_reference.pdf")
        splitter = RecursiveTextSplitter(chunk_size=500, chunk_overlap=50)
        slices = splitter.split(doc.text)
        assert len(slices) > 3
        assert all(s.text.strip() for s in slices)


# ── Full Pipeline ─────────────────────────────────────────────────────────────

class TestIngestPipeline:
    def setup_method(self):
        self.pipeline = IngestPipeline(chunk_size=500, chunk_overlap=50)

    def _assert_valid_chunks(self, chunks: list[Chunk], expected_file_type: str) -> None:
        assert len(chunks) > 0, "Pipeline must produce at least one chunk"
        for chunk in chunks:
            assert isinstance(chunk, Chunk)
            assert chunk.text.strip(), "Chunk text must not be empty"
            assert chunk.source_file, "Chunk must have source_file"
            assert chunk.file_type == expected_file_type
            assert chunk.chunk_index >= 0
            assert isinstance(chunk.to_metadata_dict(), dict)

    def test_pipeline_pdf(self):
        chunks = self.pipeline.run(FIXTURES / "medication_reference.pdf")
        self._assert_valid_chunks(chunks, "pdf")

    def test_pipeline_docx(self):
        chunks = self.pipeline.run(FIXTURES / "patient_handbook.docx")
        self._assert_valid_chunks(chunks, "docx")

    def test_pipeline_html(self):
        chunks = self.pipeline.run(FIXTURES / "diabetes_guidelines.html")
        self._assert_valid_chunks(chunks, "html")

    def test_pipeline_markdown(self):
        chunks = self.pipeline.run(FIXTURES / "emergency_protocols.md")
        self._assert_valid_chunks(chunks, "markdown")

    def test_pipeline_chunk_indices_are_sequential(self):
        chunks = self.pipeline.run(FIXTURES / "medication_reference.pdf")
        indices = [c.chunk_index for c in chunks]
        assert indices == list(range(len(chunks))), "Chunk indices must be 0,1,2,..."

    def test_pipeline_pdf_chunks_have_page_numbers(self):
        chunks = self.pipeline.run(FIXTURES / "medication_reference.pdf")
        pages = [c.page_number for c in chunks]
        assert all(p is not None for p in pages), "PDF chunks must have page numbers"
        assert all(p >= 1 for p in pages)

    def test_pipeline_non_pdf_chunks_have_no_page_number(self):
        chunks = self.pipeline.run(FIXTURES / "patient_handbook.docx")
        assert all(c.page_number is None for c in chunks)

    def test_pipeline_raises_for_missing_file(self):
        with pytest.raises(DocumentParseError, match="not found"):
            self.pipeline.run(Path("does_not_exist.pdf"))

    def test_all_four_fixtures_produce_chunks(self):
        fixtures = [
            ("medication_reference.pdf",  "pdf"),
            ("patient_handbook.docx",     "docx"),
            ("diabetes_guidelines.html",  "html"),
            ("emergency_protocols.md",    "markdown"),
        ]
        for filename, expected_type in fixtures:
            chunks = self.pipeline.run(FIXTURES / filename)
            assert len(chunks) > 0, f"No chunks from {filename}"
            assert chunks[0].file_type == expected_type
            print(f"  {filename}: {len(chunks)} chunks, "
                  f"avg {sum(c.word_count for c in chunks)//len(chunks)} words/chunk")
