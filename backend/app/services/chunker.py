"""
Token-aware semantic chunker.

Strategy:
  1. Split text into sentences (via simple punctuation rules — no NLTK needed).
  2. Greedily fill chunks up to CHUNK_SIZE tokens.
  3. When a chunk is full, start a new chunk with CHUNK_OVERLAP token overlap.

This avoids mid-sentence splits which degrade retrieval quality.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

import tiktoken

from backend.app.core.config import settings
from backend.app.core.logging import get_logger
from backend.app.services.document_parser import PageContent

logger = get_logger(__name__)

# Use cl100k_base tokenizer (same as text-embedding-3-small, gpt-4, etc.)
_TOKENIZER = tiktoken.get_encoding("cl100k_base")


@dataclass
class Chunk:
    content: str
    page_number: int
    chunk_index: int
    token_count: int


def _count_tokens(text: str) -> int:
    return len(_TOKENIZER.encode(text))


def _split_sentences(text: str) -> List[str]:
    """
    Split text into sentence-level segments.
    Handles '. ', '! ', '? ', '\n\n' as sentence boundaries.
    """
    # Normalize newlines
    text = re.sub(r"\r\n|\r", "\n", text)
    # Split on sentence-ending punctuation followed by whitespace or newline
    parts = re.split(r"(?<=[.!?])\s+|\n{2,}", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_pages(pages: List[PageContent]) -> List[Chunk]:
    """
    Chunk a list of PageContent objects into token-bounded, overlap-aware chunks.
    """
    max_tokens = settings.CHUNK_SIZE
    overlap_tokens = settings.CHUNK_OVERLAP
    chunks: List[Chunk] = []
    chunk_index = 0

    for page in pages:
        sentences = _split_sentences(page.text)
        current_sentences: List[str] = []
        current_token_count = 0

        for sentence in sentences:
            sentence_tokens = _count_tokens(sentence)

            # If a single sentence exceeds max_tokens, hard-split by characters
            if sentence_tokens > max_tokens:
                # Flush current buffer first
                if current_sentences:
                    text = " ".join(current_sentences)
                    chunks.append(Chunk(
                        content=text,
                        page_number=page.page_number,
                        chunk_index=chunk_index,
                        token_count=current_token_count,
                    ))
                    chunk_index += 1
                    current_sentences = []
                    current_token_count = 0

                # Split oversized sentence at word boundaries
                words = sentence.split()
                temp: List[str] = []
                temp_tokens = 0
                for word in words:
                    wt = _count_tokens(word)
                    if temp_tokens + wt > max_tokens and temp:
                        text = " ".join(temp)
                        chunks.append(Chunk(
                            content=text,
                            page_number=page.page_number,
                            chunk_index=chunk_index,
                            token_count=temp_tokens,
                        ))
                        chunk_index += 1
                        temp = []
                        temp_tokens = 0
                    temp.append(word)
                    temp_tokens += wt
                if temp:
                    current_sentences = temp
                    current_token_count = temp_tokens
                continue

            # Check if adding this sentence exceeds max_tokens
            if current_token_count + sentence_tokens > max_tokens and current_sentences:
                # Emit current chunk
                text = " ".join(current_sentences)
                chunks.append(Chunk(
                    content=text,
                    page_number=page.page_number,
                    chunk_index=chunk_index,
                    token_count=current_token_count,
                ))
                chunk_index += 1

                # Overlap: keep last N tokens worth of sentences
                overlap_buffer: List[str] = []
                overlap_count = 0
                for s in reversed(current_sentences):
                    st = _count_tokens(s)
                    if overlap_count + st > overlap_tokens:
                        break
                    overlap_buffer.insert(0, s)
                    overlap_count += st
                current_sentences = overlap_buffer
                current_token_count = overlap_count

            current_sentences.append(sentence)
            current_token_count += sentence_tokens

        # Flush remaining sentences for this page
        if current_sentences:
            text = " ".join(current_sentences)
            chunks.append(Chunk(
                content=text,
                page_number=page.page_number,
                chunk_index=chunk_index,
                token_count=_count_tokens(text),
            ))
            chunk_index += 1

    logger.info(
        "chunking_complete",
        page_count=len(pages),
        chunk_count=len(chunks),
        avg_tokens=sum(c.token_count for c in chunks) // max(len(chunks), 1),
    )
    return chunks
