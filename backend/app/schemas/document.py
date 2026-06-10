from pydantic import BaseModel, Field
from datetime import datetime
from typing import List, Optional
from enum import Enum


class DocumentStatus(str, Enum):
    processing = "processing"
    ready = "ready"
    error = "error"


# ─── Document Chunk ─────────────────────────────────────────────

class DocumentChunkSchema(BaseModel):
    id: int
    content: str
    page_number: Optional[int] = None
    chunk_index: int
    token_count: Optional[int] = None

    class Config:
        from_attributes = True


class SourceChunk(BaseModel):
    content: str
    page_number: Optional[int] = None
    document_filename: str
    similarity_score: float = Field(..., ge=0.0)
    rerank_score: Optional[float] = None  # None if reranker was skipped


# ─── Document ───────────────────────────────────────────────────

class DocumentBase(BaseModel):
    filename: str
    original_filename: str
    content_type: Optional[str] = None


class DocumentOut(DocumentBase):
    id: int
    file_size: int
    page_count: int
    chunk_count: int
    status: DocumentStatus
    error_message: Optional[str] = None
    created_at: datetime

    class Config:
        from_attributes = True


class DocumentList(BaseModel):
    total: int
    documents: List[DocumentOut]


# ─── Chat ───────────────────────────────────────────────────────

class ConversationTurn(BaseModel):
    """A single message in the conversation history."""
    role: str   # "user" or "assistant"
    content: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    document_ids: Optional[List[int]] = None
    # Last N turns for multi-turn conversation memory
    conversation_history: Optional[List[ConversationTurn]] = Field(default=None, max_length=20)


class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceChunk]
    model: str
    tokens_used: Optional[int] = None
    retrieval_stats: Optional[dict] = None  # For observability


# ─── Health ─────────────────────────────────────────────────────

class HealthStatus(BaseModel):
    status: str
    database: str
    groq_configured: bool
    version: str
