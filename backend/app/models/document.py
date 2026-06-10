from sqlalchemy import Column, Integer, String, Text, BigInteger, DateTime, Enum as SAEnum, ForeignKey, Index
from sqlalchemy.dialects.postgresql import TSVECTOR
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from pgvector.sqlalchemy import Vector
from backend.app.db.session import Base
from backend.app.core.config import settings
import enum


class DocumentStatus(str, enum.Enum):
    processing = "processing"
    ready = "ready"
    error = "error"


class Document(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String(500), index=True, nullable=False)
    original_filename = Column(String(500), nullable=False)
    content_type = Column(String(100))
    file_size = Column(BigInteger, default=0)
    page_count = Column(Integer, default=0)
    chunk_count = Column(Integer, default=0)
    status = Column(SAEnum(DocumentStatus, name="documentstatus"), default=DocumentStatus.processing, nullable=False)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    chunks = relationship("DocumentChunk", back_populates="document", cascade="all, delete-orphan")


class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False)
    content = Column(Text, nullable=False)
    embedding = Column(Vector(settings.EMBEDDING_DIM))
    # PostgreSQL tsvector for hybrid BM25-like keyword search
    content_tsv = Column(TSVECTOR, nullable=True)
    page_number = Column(Integer, nullable=True)
    chunk_index = Column(Integer, nullable=False, default=0)
    token_count = Column(Integer, nullable=True)

    document = relationship("Document", back_populates="chunks")

    __table_args__ = (
        # GIN index for fast full-text search on content_tsv
        Index("idx_chunks_content_tsv", "content_tsv", postgresql_using="gin"),
    )
