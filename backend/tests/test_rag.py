"""
Unit tests for core RAG components.
Run: pytest backend/tests/ -v
"""
import pytest
from backend.app.services.chunker import chunk_pages
from backend.app.services.document_parser import PageContent


# ─── Chunker Tests ─────────────────────────────────────────────────────────────

class TestChunker:

    def test_basic_chunking(self):
        """Chunks should be created from page content."""
        pages = [PageContent(page_number=1, text="Hello world. This is a test document. It contains several sentences.")]
        chunks = chunk_pages(pages)
        assert len(chunks) >= 1
        assert all(c.content for c in chunks)
        assert all(c.token_count > 0 for c in chunks)

    def test_chunk_indices_sequential(self):
        """Chunk indices should be monotonically increasing."""
        text = " ".join([f"This is sentence number {i}." for i in range(50)])
        pages = [PageContent(page_number=1, text=text)]
        chunks = chunk_pages(pages)
        indices = [c.chunk_index for c in chunks]
        assert indices == list(range(len(indices)))

    def test_preserves_page_number(self):
        """Each chunk should retain the page number of its source page."""
        pages = [
            PageContent(page_number=1, text="Page one content. More text here."),
            PageContent(page_number=2, text="Page two content. Different text."),
        ]
        chunks = chunk_pages(pages)
        page_numbers = {c.page_number for c in chunks}
        assert 1 in page_numbers
        assert 2 in page_numbers

    def test_empty_pages_return_no_chunks(self):
        """Empty page list should yield no chunks."""
        chunks = chunk_pages([])
        assert chunks == []

    def test_long_document_multiple_chunks(self):
        """A long document should produce multiple chunks."""
        # Create a text that is definitely longer than CHUNK_SIZE tokens
        text = " ".join(["This is a test sentence with several words."] * 200)
        pages = [PageContent(page_number=1, text=text)]
        chunks = chunk_pages(pages)
        assert len(chunks) > 1

    def test_chunk_content_not_empty(self):
        """No chunk should have empty content."""
        text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
        pages = [PageContent(page_number=1, text=text)]
        chunks = chunk_pages(pages)
        assert all(c.content.strip() for c in chunks)


# ─── Document Parser Tests ────────────────────────────────────────────────────

class TestDocumentParser:

    def test_parse_plain_text(self):
        from backend.app.services.document_parser import parse_document
        content = "Hello world. This is a test document."
        pages = parse_document(content.encode("utf-8"), "test.txt")
        assert len(pages) == 1
        assert "Hello world" in pages[0].text

    def test_parse_markdown(self):
        from backend.app.services.document_parser import parse_document
        md = "# Title\n\nSome content here.\n\n## Section\n\nMore content."
        pages = parse_document(md.encode("utf-8"), "doc.md")
        assert len(pages) == 1
        assert "Title" in pages[0].text

    def test_parse_utf8_text(self):
        from backend.app.services.document_parser import parse_document
        text = "Це текст українською мовою для тестування."
        pages = parse_document(text.encode("utf-8"), "ukr.txt")
        assert len(pages) >= 1
        assert "українською" in pages[0].text

    def test_unknown_extension_fallback(self):
        from backend.app.services.document_parser import parse_document
        # Should not raise — fallback to text parsing
        content = b"Some plain text content"
        pages = parse_document(content, "file.xyz")
        assert len(pages) >= 1
