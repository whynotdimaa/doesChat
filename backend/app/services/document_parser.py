"""
Document parser — extracts text from PDF, DOCX, TXT, MD files.
Returns a list of (page_number, text) tuples.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import List

from backend.app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class PageContent:
    page_number: int
    text: str


def parse_document(file_bytes: bytes, filename: str) -> List[PageContent]:
    """
    Dispatch to the appropriate parser based on file extension.
    Returns a list of PageContent objects.
    """
    suffix = Path(filename).suffix.lower()

    if suffix == ".pdf":
        return _parse_pdf(file_bytes, filename)
    elif suffix in (".docx", ".doc"):
        return _parse_docx(file_bytes, filename)
    elif suffix in (".txt", ".md", ".rst", ".csv"):
        return _parse_text(file_bytes, filename)
    else:
        # Fallback: try to decode as UTF-8 text
        logger.warning("unknown_file_type", filename=filename, suffix=suffix)
        return _parse_text(file_bytes, filename)


def _parse_pdf(file_bytes: bytes, filename: str) -> List[PageContent]:
    try:
        import pdfplumber
        pages: List[PageContent] = []
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                text = page.extract_text() or ""
                text = text.strip()
                if text:
                    pages.append(PageContent(page_number=i, text=text))
        logger.info("pdf_parsed", filename=filename, page_count=len(pages))
        return pages
    except Exception as e:
        logger.error("pdf_parse_error", filename=filename, error=str(e))
        raise ValueError(f"Failed to parse PDF '{filename}': {e}") from e


def _parse_docx(file_bytes: bytes, filename: str) -> List[PageContent]:
    try:
        import docx
        doc = docx.Document(io.BytesIO(file_bytes))
        full_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        logger.info("docx_parsed", filename=filename, paragraphs=len(doc.paragraphs))
        # DOCX has no real pages — treat as one page
        return [PageContent(page_number=1, text=full_text)]
    except Exception as e:
        logger.error("docx_parse_error", filename=filename, error=str(e))
        raise ValueError(f"Failed to parse DOCX '{filename}': {e}") from e


def _parse_text(file_bytes: bytes, filename: str) -> List[PageContent]:
    try:
        text = file_bytes.decode("utf-8", errors="replace").strip()
        logger.info("text_parsed", filename=filename, char_count=len(text))
        return [PageContent(page_number=1, text=text)]
    except Exception as e:
        logger.error("text_parse_error", filename=filename, error=str(e))
        raise ValueError(f"Failed to parse text file '{filename}': {e}") from e
