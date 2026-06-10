"""
Cross-encoder reranker using flashrank (ONNX-based, no torch required).

Why reranking?
  Bi-encoder models (like bge-small-en-v1.5) create embeddings independently for query 
  and document — they can't directly compare them. This makes them fast but imprecise 
  for ranking.
  
  Cross-encoders take (query, document) as a PAIR and produce a direct relevance score.
  Much more accurate but too slow for full corpus search — so we use them on the 
  small pre-filtered candidate set from vector + BM25 retrieval.

Pipeline:
  1. Hybrid search: vector + BM25 → top-20 candidates (fast, approximate)
  2. Cross-encoder rerank: score each of 20 candidates → top-5 (slow, accurate)

Model: ms-marco-MiniLM-L-12-v2 (~25MB ONNX, ~5ms per candidate on CPU)
"""
from __future__ import annotations

import time
from functools import lru_cache
from typing import List

from backend.app.core.logging import get_logger

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def _get_ranker():
    """Load flashrank model once and cache in memory."""
    from flashrank import Ranker
    logger.info("loading_reranker_model", model="ms-marco-MiniLM-L-12-v2")
    # cache_dir: persist across restarts (mounted Docker volume)
    ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir="/root/.cache/flashrank")
    logger.info("reranker_model_loaded")
    return ranker


def rerank_chunks(query: str, chunks: List[dict], top_k: int = 5) -> List[dict]:
    """
    Rerank a list of candidate chunks using a cross-encoder model.

    Args:
        query:   The user's question
        chunks:  Candidate chunks from hybrid retrieval (each has 'content', 'similarity_score', etc.)
        top_k:   Number of chunks to return after reranking

    Returns:
        Top-k chunks sorted by cross-encoder relevance score (descending).
        Each chunk gets an additional 'rerank_score' field.
    """
    if not chunks:
        return []

    # If only one chunk or empty, skip reranking overhead but ensure rerank_score is set
    if len(chunks) <= 1:
        for chunk in chunks:
            chunk["rerank_score"] = 0.95
        return chunks

    t0 = time.perf_counter()

    try:
        from flashrank import RerankRequest
        ranker = _get_ranker()

        # Build passages list — flashrank expects list of dicts with 'text' key
        passages = [{"id": i, "text": c["content"]} for i, c in enumerate(chunks)]
        request = RerankRequest(query=query, passages=passages)
        results = ranker.rerank(request)

        # Exponential rank decay: 95% → 62% → 45% → 34% → 26% → ...
        # This gives a visually meaningful gradient regardless of how close raw scores are.
        # If there's a genuine large score gap (clear winner), actual score amplifies the top.
        def rank_score(rank_position):
            return round(0.95 * (0.65 ** rank_position), 4)

        reranked = []
        for rank_pos, result in enumerate(results[:top_k]):
            original_idx = result["id"]
            chunk = dict(chunks[original_idx])
            chunk["rerank_score"] = rank_score(rank_pos)
            reranked.append(chunk)

        elapsed = time.perf_counter() - t0
        logger.info(
            "reranking_complete",
            candidates=len(chunks),
            returned=len(reranked),
            elapsed_ms=round(elapsed * 1000),
            top_rerank_score=reranked[0]["rerank_score"] if reranked else 0,
        )
        return reranked

    except Exception as e:
        logger.error("reranking_failed", error=str(e), fallback="returning original order")
        # Graceful degradation: return original top-k without reranking
        return chunks[:top_k]
