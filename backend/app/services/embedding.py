"""
Embedding service using fastembed — 100% local, no API key, no internet needed at runtime.

Model: BAAI/bge-small-en-v1.5 (384-dim, ~60MB, MIT license)
  - Fast: ~500 docs/sec on CPU
  - Good quality: MTEB benchmark top-tier for its size
  - Downloads once on first use to ~/.cache/fastembed/

Why not OpenAI embeddings?
  - fastembed is free forever, works offline, no rate limits
  - bge-small-en-v1.5 beats text-embedding-ada-002 on many benchmarks
  - No vendor lock-in
"""
from __future__ import annotations

import time
from functools import lru_cache
from typing import List

from backend.app.core.config import settings
from backend.app.core.logging import get_logger

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def _get_embedding_model():
    """Load the fastembed model once and cache it in memory."""
    from fastembed import TextEmbedding
    logger.info("loading_embedding_model", model=settings.EMBEDDING_MODEL)
    model = TextEmbedding(model_name=settings.EMBEDDING_MODEL)
    logger.info("embedding_model_loaded", model=settings.EMBEDDING_MODEL)
    return model


def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Embed a list of texts. Returns list of float vectors.
    Uses batch processing for efficiency.
    """
    if not texts:
        return []

    t0 = time.perf_counter()
    model = _get_embedding_model()

    # fastembed.embed returns a generator of numpy arrays
    embeddings = list(model.embed(texts))
    vectors = [emb.tolist() for emb in embeddings]

    elapsed = time.perf_counter() - t0
    logger.info(
        "embedding_complete",
        text_count=len(texts),
        elapsed_ms=round(elapsed * 1000),
        dim=len(vectors[0]) if vectors else 0,
    )
    return vectors


def embed_query(query: str) -> List[float]:
    """Embed a single query string."""
    results = embed_texts([query])
    return results[0] if results else []
