"""
Recursive Text Splitter.

This is the most important piece of the ingestion pipeline.
The quality of chunking directly determines the quality of retrieval.

Algorithm:
    1. Try to split on paragraph breaks (\n\n) first
    2. If any piece is still too large, split on line breaks (\n)
    3. If still too large, split on sentence boundaries (". ")
    4. If still too large, split on word boundaries (" ")
    5. Last resort: hard character split

After splitting into raw pieces, we MERGE adjacent small pieces back
together up to max_chars. This ensures we have chunks that are as large
as possible (more context per chunk) without exceeding the limit.

Finally we add OVERLAP: the last N characters of chunk[i] are prepended
to chunk[i+1]. This ensures that information at a boundary isn't lost.

Example:
    Text: "Metformin is used for diabetes. The dose is 500mg twice daily.
           Side effects include nausea."

    Without overlap, chunk 1 might end at "twice daily" and chunk 2 starts
    at "Side effects". If a question asks "what are the side effects of
    metformin?", the LLM needs to know from context that we're talking about
    metformin — which is in chunk 1. Overlap carries that context forward.
"""

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Separators tried in order — from coarsest to finest grain
_SEPARATORS = ["\n\n", "\n", ". ", "! ", "? ", "; ", " ", ""]


@dataclass
class ChunkSlice:
    """A raw text slice with its approximate position in the original text."""
    text: str
    char_start: int
    char_end: int


class RecursiveTextSplitter:
    """
    Splits text into chunks using recursive separator strategy with overlap.

    Usage:
        splitter = RecursiveTextSplitter(chunk_size=500, chunk_overlap=50)
        slices = splitter.split(document_text)
        for s in slices:
            print(s.text, s.char_start, s.char_end)
    """

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50) -> None:
        """
        Args:
            chunk_size:    Target chunk size in TOKENS. 1 token ≈ 4 characters.
            chunk_overlap: Overlap size in TOKENS between adjacent chunks.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        # Convert to characters for actual splitting
        self._max_chars = chunk_size * 4
        self._overlap_chars = chunk_overlap * 4

    def split(self, text: str) -> list[ChunkSlice]:
        """
        Split text into overlapping chunks.

        Args:
            text: Full document text to split.

        Returns:
            List of ChunkSlice objects (text + approximate positions).
        """
        if not text.strip():
            return []

        # Step 1: Recursively split into raw pieces
        raw_chunks = self._recursive_split(text, _SEPARATORS)

        # Step 2: Add overlap between adjacent chunks
        overlapped = self._add_overlap(raw_chunks)

        # Step 3: Compute approximate character positions
        slices = self._compute_positions(text, overlapped)

        logger.debug(
            "Chunker | input_chars=%d | raw_chunks=%d | final_chunks=%d",
            len(text), len(raw_chunks), len(slices),
        )

        return slices

    # ── Private helpers ───────────────────────────────────────────────────────

    def _recursive_split(self, text: str, separators: list[str]) -> list[str]:
        """
        Recursively split text using the first separator that produces
        pieces small enough, falling back to finer separators as needed.
        """
        # Base case: text is already small enough
        if len(text) <= self._max_chars:
            return [text] if text.strip() else []

        # Find the first separator that exists in this text
        chosen_sep = ""
        remaining_seps = []
        for i, sep in enumerate(separators):
            if sep == "" or sep in text:
                chosen_sep = sep
                remaining_seps = separators[i + 1:]
                break

        # Split on chosen separator
        if chosen_sep == "":
            # Hard character split as last resort
            return [
                text[i: i + self._max_chars]
                for i in range(0, len(text), self._max_chars)
            ]

        raw_pieces = text.split(chosen_sep)

        # Merge small adjacent pieces back together, recurse on large ones
        good_pieces: list[str] = []
        final_chunks: list[str] = []

        for piece in raw_pieces:
            piece = piece.strip()
            if not piece:
                continue

            if len(piece) <= self._max_chars:
                good_pieces.append(piece)
            else:
                # Flush accumulated good pieces first
                if good_pieces:
                    final_chunks.extend(
                        self._merge_pieces(good_pieces, chosen_sep)
                    )
                    good_pieces = []
                # Recurse on this oversized piece with finer separators
                if remaining_seps:
                    sub = self._recursive_split(piece, remaining_seps)
                    final_chunks.extend(sub)
                else:
                    # No finer separator available — hard split
                    final_chunks.extend(
                        piece[i: i + self._max_chars]
                        for i in range(0, len(piece), self._max_chars)
                    )

        # Flush any remaining good pieces
        if good_pieces:
            final_chunks.extend(self._merge_pieces(good_pieces, chosen_sep))

        return [c for c in final_chunks if c.strip()]

    def _merge_pieces(self, pieces: list[str], sep: str) -> list[str]:
        """
        Greedily merge small pieces into chunks up to max_chars.
        This ensures chunks are as full as possible without overflowing.

        Example with max_chars=20, sep="\n":
            ["Hello", "World", "This is a longer sentence"] →
            ["Hello\nWorld", "This is a longer sentence"]
        """
        chunks: list[str] = []
        current_parts: list[str] = []
        current_len = 0

        for piece in pieces:
            piece_len = len(piece)
            sep_len = len(sep) if current_parts else 0

            if current_len + sep_len + piece_len <= self._max_chars:
                current_parts.append(piece)
                current_len += sep_len + piece_len
            else:
                if current_parts:
                    chunks.append(sep.join(current_parts))
                current_parts = [piece]
                current_len = piece_len

        if current_parts:
            chunks.append(sep.join(current_parts))

        return chunks

    def _add_overlap(self, chunks: list[str]) -> list[str]:
        """
        Prepend the tail of chunk[i] to chunk[i+1].

        We find a clean word boundary in the overlap region so we don't
        split in the middle of a word.
        """
        if self._overlap_chars <= 0 or len(chunks) <= 1:
            return chunks

        result = [chunks[0]]
        for i in range(1, len(chunks)):
            prev = chunks[i - 1]

            # Get tail of previous chunk
            if len(prev) > self._overlap_chars:
                tail = prev[-self._overlap_chars:]
                # Move to the first word boundary to avoid mid-word splits
                space_pos = tail.find(" ")
                if space_pos > 0:
                    tail = tail[space_pos + 1:].strip()
            else:
                tail = prev.strip()

            if tail:
                result.append(tail + " " + chunks[i])
            else:
                result.append(chunks[i])

        return result

    def _compute_positions(
        self, original: str, chunks: list[str]
    ) -> list[ChunkSlice]:
        """
        Compute approximate character positions of each chunk in the original text.

        Because overlap modifies the chunk text, we search for the core
        (non-overlap) portion of each chunk to find its position.
        We use a moving search_from pointer to avoid matching earlier occurrences.
        """
        slices: list[ChunkSlice] = []
        search_from = 0

        for chunk in chunks:
            # Use the first 60 chars as the search anchor (avoids overlap prefix)
            anchor = chunk[:60].strip()
            pos = original.find(anchor, search_from)

            if pos == -1:
                # Fallback: place immediately after last chunk
                pos = slices[-1].char_end if slices else 0

            char_start = pos
            char_end = min(pos + len(chunk), len(original))

            slices.append(ChunkSlice(
                text=chunk,
                char_start=char_start,
                char_end=char_end,
            ))

            # Advance the search pointer (but allow slight backtrack for overlap)
            search_from = max(search_from, char_start + len(chunk) // 2)

        return slices
