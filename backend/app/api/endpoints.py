"""
FastAPI router — all endpoints for the docsChat API.
"""
from __future__ import annotations

import json
from typing import List, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from backend.app.core.config import settings
from backend.app.core.logging import get_logger
from backend.app.db.session import get_db
from backend.app.models.document import Document, DocumentChunk, DocumentStatus
from backend.app.schemas.document import (
    ChatRequest, ChatResponse, DocumentOut, DocumentList, HealthStatus, SourceChunk,
)
from backend.app.services.chunker import chunk_pages
from backend.app.services.document_parser import parse_document
from backend.app.services.embedding import embed_texts
from backend.app.services.llm import stream_answer, get_answer
from backend.app.services.query_condenser import condense_query
from backend.app.services.retrieval import retrieve_chunks

router = APIRouter()
logger = get_logger(__name__)

MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 MB


# ─── Health ──────────────────────────────────────────────────────────────────

@router.get("/health", response_model=HealthStatus, tags=["system"])
def health_check(db: Session = Depends(get_db)):
    db_status = "ok"
    try:
        db.execute(__import__("sqlalchemy").text("SELECT 1"))
    except Exception as e:
        db_status = f"error: {e}"

    return HealthStatus(
        status="ok" if db_status == "ok" else "degraded",
        database=db_status,
        groq_configured=bool(settings.GROQ_API_KEY),
        version=settings.VERSION,
    )


# ─── Background Processing ────────────────────────────────────────────────────

def _process_document(doc_id: int, file_bytes: bytes, filename: str, db_url: str):
    """
    Background task: parse → chunk → embed → save → populate tsvector.
    Runs in a thread separate from the API.
    """
    from sqlalchemy import create_engine, text
    from sqlalchemy.orm import sessionmaker

    engine = create_engine(db_url, pool_pre_ping=True)
    SessionLocal = sessionmaker(bind=engine)
    db = SessionLocal()
    doc = None

    try:
        doc = db.query(Document).filter(Document.id == doc_id).first()
        if not doc:
            return

        # 1. Parse
        pages = parse_document(file_bytes, filename)
        doc.page_count = len(pages)
        db.commit()

        # 2. Chunk
        chunks = chunk_pages(pages)

        # 3. Embed
        texts = [c.content for c in chunks]
        vectors = embed_texts(texts)

        # 4. Save chunks (with tsvector populated via SQL expression)
        for c, v in zip(chunks, vectors):
            db_chunk = DocumentChunk(
                document_id=doc_id,
                content=c.content,
                embedding=v,
                page_number=c.page_number,
                chunk_index=c.chunk_index,
                token_count=c.token_count,
            )
            db.add(db_chunk)
        db.flush()

        # 5. Populate content_tsv for all chunks of this document (bulk SQL update)
        db.execute(
            text("""
                UPDATE document_chunks
                SET content_tsv = to_tsvector('english', content)
                WHERE document_id = :doc_id
            """),
            {"doc_id": doc_id},
        )

        doc.chunk_count = len(chunks)
        doc.status = DocumentStatus.ready
        db.commit()

        logger.info(
            "document_processed",
            doc_id=doc_id,
            filename=filename,
            pages=len(pages),
            chunks=len(chunks),
        )

    except Exception as e:
        logger.error("document_processing_failed", doc_id=doc_id, error=str(e))
        if doc:
            doc.status = DocumentStatus.error
            doc.error_message = str(e)[:500]
            db.commit()
    finally:
        db.close()


# ─── Document Endpoints ───────────────────────────────────────────────────────

@router.post("/upload", response_model=DocumentOut, status_code=202, tags=["documents"])
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    """Upload a document (PDF, DOCX, TXT, MD). Processing happens asynchronously."""
    file_bytes = await file.read()

    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="File exceeds 50 MB limit.")
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Empty file.")

    doc = Document(
        filename=file.filename,
        original_filename=file.filename,
        content_type=file.content_type or "application/octet-stream",
        file_size=len(file_bytes),
        status=DocumentStatus.processing,
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)

    background_tasks.add_task(
        _process_document, doc.id, file_bytes, file.filename, settings.DATABASE_URL
    )

    logger.info("upload_accepted", doc_id=doc.id, filename=file.filename, size=len(file_bytes))
    return doc


@router.get("/documents", response_model=DocumentList, tags=["documents"])
def list_documents(db: Session = Depends(get_db)):
    docs = db.query(Document).order_by(Document.created_at.desc()).all()
    return DocumentList(total=len(docs), documents=docs)


@router.get("/documents/{doc_id}", response_model=DocumentOut, tags=["documents"])
def get_document(doc_id: int, db: Session = Depends(get_db)):
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    return doc


@router.delete("/documents/{doc_id}", status_code=204, tags=["documents"])
def delete_document(doc_id: int, db: Session = Depends(get_db)):
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    db.delete(doc)
    db.commit()
    logger.info("document_deleted", doc_id=doc_id)


# ─── Chat Endpoints ───────────────────────────────────────────────────────────

@router.post("/chat/stream", tags=["chat"])
async def chat_stream(request: ChatRequest, db: Session = Depends(get_db)):
    """
    Streaming SSE chat with hybrid search + reranking + conversation history.

    Event types:
      data: {"type": "token", "content": "..."}        — streaming token
      data: {"type": "sources", "sources": [...]}      — source citations
      data: {"type": "stats", "stats": {...}}           — retrieval stats
      data: {"type": "done"}                            — stream complete
    """
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    # Convert history to plain dicts for the LLM service
    history = None
    if request.conversation_history:
        history = [{"role": t.role, "content": t.content} for t in request.conversation_history]

    # Query condensing: rewrite follow-up questions into standalone queries for better retrieval
    # e.g. "Tell me more about the second point" → "What are Netflix mandatory PTO practices?"
    retrieval_query = condense_query(question, history)

    # Hybrid retrieval: vector + BM25 → RRF → rerank (uses condensed query)
    chunks = retrieve_chunks(retrieval_query, db, document_ids=request.document_ids)

    async def event_generator():
        # Stream LLM tokens
        async for token in stream_answer(retrieval_query, chunks, conversation_history=history):
            yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"

        # Source citations
        sources = [
            {
                "content": c["content"][:500],
                "page_number": c["page_number"],
                "document_filename": c["filename"],
                "similarity_score": c["similarity_score"],
                "rerank_score": c.get("rerank_score"),
            }
            for c in chunks
        ]
        yield f"data: {json.dumps({'type': 'sources', 'sources': sources})}\n\n"

        # Retrieval stats for transparency
        stats = {
            "chunks_retrieved": len(chunks),
            "retrieval_mode": "hybrid (vector + BM25 + rerank)",
            "model": settings.GROQ_MODEL,
            "retrieval_query": retrieval_query if retrieval_query != question else None,
        }
        yield f"data: {json.dumps({'type': 'stats', 'stats': stats})}\n\n"
        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/chat", response_model=ChatResponse, tags=["chat"])
async def chat(request: ChatRequest, db: Session = Depends(get_db)):
    """Non-streaming chat endpoint for testing and simple clients."""
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    history = None
    if request.conversation_history:
        history = [{"role": t.role, "content": t.content} for t in request.conversation_history]

    retrieval_query = condense_query(question, history)
    chunks = retrieve_chunks(retrieval_query, db, document_ids=request.document_ids)
    answer, token_count = await get_answer(retrieval_query, chunks, conversation_history=history)

    sources = [
        SourceChunk(
            content=c["content"][:500],
            page_number=c["page_number"],
            document_filename=c["filename"],
            similarity_score=c["similarity_score"],
            rerank_score=c.get("rerank_score"),
        )
        for c in chunks
    ]

    return ChatResponse(
        answer=answer,
        sources=sources,
        model=settings.GROQ_MODEL,
        tokens_used=token_count,
        retrieval_stats={"chunks_retrieved": len(chunks), "mode": "hybrid+rerank"},
    )
