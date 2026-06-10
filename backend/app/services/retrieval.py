"""
Hybrid retrieval: Dense vector search + BM25 keyword search → RRF fusion → Cross-encoder reranking.

Why three stages?
─────────────────
1. DENSE SEARCH (pgvector cosine similarity):
   Finds semantically similar chunks even with different wording.
   "distributed workers" matches "remote employees".
   Weakness: misses exact technical terms (acronyms, model names, exact phrases).

2. BM25 / SPARSE SEARCH (PostgreSQL full-text search):
   Finds chunks containing the exact keywords.
   "HNSW algorithm" finds chunks with those exact words.
   Weakness: misses synonyms and semantic variants.

3. RECIPROCAL RANK FUSION (RRF):
   Combines both ranked lists without needing score normalization.
   Formula: score(d) = Σ 1 / (k + rank(d))  where k=60 (reduces impact of high ranks)
   Robust, parameter-free, widely used in production (Elasticsearch, Cohere).

4. CROSS-ENCODER RERANKING:
   Re-scores the fused top-20 candidates with a more accurate model.
   Takes (query, chunk) as a pair → direct relevance score.
   Much more accurate than bi-encoder similarity for ranking.
"""
from __future__ import annotations

import time
from typing import List, Optional, Dict

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from backend.app.core.config import settings
from backend.app.core.logging import get_logger
from backend.app.models.document import Document, DocumentChunk, DocumentStatus
from backend.app.services.embedding import embed_query
from backend.app.services.reranker import rerank_chunks

logger = get_logger(__name__)

# RRF constant — 60 is the standard value from the original paper
RRF_K = 60
# Candidates per stage before fusion
RETRIEVAL_CANDIDATES = 15


def _dense_search(
    query_vector: List[float],
    db: Session,
    document_ids: Optional[List[int]],
    top_k: int,
) -> List[dict]:
    """Cosine similarity vector search via pgvector."""
    stmt = (
        select(
            DocumentChunk.id,
            DocumentChunk.content,
            DocumentChunk.page_number,
            DocumentChunk.document_id,
            Document.original_filename,
            (1 - DocumentChunk.embedding.cosine_distance(query_vector)).label("similarity"),
        )
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(Document.status == DocumentStatus.ready)
        .where(DocumentChunk.embedding.is_not(None))
    )
    if document_ids:
        stmt = stmt.where(DocumentChunk.document_id.in_(document_ids))

    stmt = stmt.order_by(DocumentChunk.embedding.cosine_distance(query_vector)).limit(top_k)

    rows = db.execute(stmt).fetchall()
    return [
        {
            "chunk_id": row.id,
            "content": row.content,
            "page_number": row.page_number,
            "document_id": row.document_id,
            "filename": row.original_filename,
            "similarity_score": round(float(row.similarity), 4),
            "rerank_score": None,
        }
        for row in rows
    ]


def _sparse_search(
    query: str,
    db: Session,
    document_ids: Optional[List[int]],
    top_k: int,
) -> List[dict]:
    """
    PostgreSQL full-text search using tsvector.
    Uses plainto_tsquery which handles multi-word queries robustly.
    ts_rank gives a BM25-like score based on term frequency.
    """
    try:
        # Build the FTS query — plainto_tsquery handles phrases and noisy input safely
        fts_sql = text("""
            SELECT
                dc.id          AS chunk_id,
                dc.content     AS content,
                dc.page_number AS page_number,
                dc.document_id AS document_id,
                d.original_filename AS filename,
                ts_rank(dc.content_tsv, query) AS fts_rank
            FROM document_chunks dc
            JOIN documents d ON d.id = dc.document_id,
            plainto_tsquery('english', :query) AS query
            WHERE dc.content_tsv @@ query
              AND d.status = 'ready'
              :doc_filter
            ORDER BY fts_rank DESC
            LIMIT :top_k
        """)

        # Build optional document filter
        doc_filter_clause = ""
        params: dict = {"query": query, "top_k": top_k}

        if document_ids:
            doc_filter_clause = "AND dc.document_id = ANY(:doc_ids)"
            params["doc_ids"] = document_ids

        # Reconstruct with actual filter
        fts_sql = text(f"""
            SELECT
                dc.id          AS chunk_id,
                dc.content     AS content,
                dc.page_number AS page_number,
                dc.document_id AS document_id,
                d.original_filename AS filename,
                ts_rank(dc.content_tsv, query) AS fts_rank
            FROM document_chunks dc
            JOIN documents d ON d.id = dc.document_id,
            plainto_tsquery('english', :query) AS query
            WHERE dc.content_tsv @@ query
              AND d.status = 'ready'
              {doc_filter_clause}
            ORDER BY fts_rank DESC
            LIMIT :top_k
        """)

        rows = db.execute(fts_sql, params).fetchall()
        return [
            {
                "chunk_id": row.chunk_id,
                "content": row.content,
                "page_number": row.page_number,
                "document_id": row.document_id,
                "filename": row.filename,
                "similarity_score": round(float(row.fts_rank), 4),
                "rerank_score": None,
            }
            for row in rows
        ]
    except Exception as e:
        logger.warning("sparse_search_failed", error=str(e))
        return []


def _reciprocal_rank_fusion(
    dense_results: List[dict],
    sparse_results: List[dict],
    k: int = RRF_K,
) -> List[dict]:
    """
    Combine dense and sparse results using Reciprocal Rank Fusion.

    RRF score = sum of 1/(k + rank) across both lists.
    Higher score = appears earlier in more lists.
    k=60 dampens the effect of very high ranks (standard from Cormack et al. 2009).
    """
    scores: Dict[int, float] = {}
    chunk_map: Dict[int, dict] = {}

    # Score dense results
    for rank, chunk in enumerate(dense_results, start=1):
        cid = chunk["chunk_id"]
        scores[cid] = scores.get(cid, 0) + 1.0 / (k + rank)
        chunk_map[cid] = chunk

    # Score sparse results
    for rank, chunk in enumerate(sparse_results, start=1):
        cid = chunk["chunk_id"]
        scores[cid] = scores.get(cid, 0) + 1.0 / (k + rank)
        if cid not in chunk_map:
            chunk_map[cid] = chunk

    # Sort by combined RRF score descending
    sorted_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)

    result = []
    for cid in sorted_ids:
        chunk = dict(chunk_map[cid])
        chunk["rrf_score"] = round(scores[cid], 6)
        # Use RRF score as the displayed similarity score
        chunk["similarity_score"] = round(scores[cid] * 20, 4)  # scale to 0-1 range approximately
        result.append(chunk)

    return result


def retrieve_chunks(
    query: str,
    db: Session,
    document_ids: Optional[List[int]] = None,
    top_k: int = None,
) -> List[dict]:
    """
    Main retrieval function: Hybrid search → RRF fusion → Cross-encoder reranking.

    Args:
        query:        Natural language question
        db:           SQLAlchemy session
        document_ids: Optional filter to specific document IDs
        top_k:        Final number of chunks to return

    Returns:
        Ranked list of chunks with similarity_score and rerank_score fields.
    """
    k = top_k or settings.TOP_K_CHUNKS
    t0 = time.perf_counter()

    # Step 1: Embed query for dense search
    query_vector = embed_query(query)

    # Step 2: Dense vector search — retrieve more candidates for fusion
    dense = _dense_search(query_vector, db, document_ids, top_k=RETRIEVAL_CANDIDATES)

    # Step 3: Sparse BM25/FTS search — get complementary keyword matches
    sparse = _sparse_search(query, db, document_ids, top_k=RETRIEVAL_CANDIDATES)

    # Step 4: Reciprocal Rank Fusion — combine both lists
    fused = _reciprocal_rank_fusion(dense, sparse)

    # Step 5: Cross-encoder reranking — re-score the top candidates accurately
    # We pass more candidates to reranker than final top_k for better coverage
    reranked = rerank_chunks(query, fused, top_k=k)

    elapsed = time.perf_counter() - t0
    logger.info(
        "hybrid_retrieval_complete",
        query_preview=query[:60],
        dense_candidates=len(dense),
        sparse_candidates=len(sparse),
        fused_candidates=len(fused),
        final_results=len(reranked),
        elapsed_ms=round(elapsed * 1000),
    )

    return reranked
