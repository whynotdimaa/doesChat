from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

from backend.app.core.config import settings
from backend.app.core.logging import setup_logging, get_logger
from backend.app.db.session import engine, Base
from backend.app.api.endpoints import router as api_router

setup_logging()
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("starting_up", version=settings.VERSION, model=settings.GROQ_MODEL)

    try:
        with engine.connect() as conn:
            # Enable pgvector extension
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))

            # Create all tables from ORM models
            conn.commit()

        Base.metadata.create_all(bind=engine)

        # --- Schema migrations for existing deployments ---
        with engine.connect() as conn:
            # Add content_tsv column if missing (idempotent)
            conn.execute(text("""
                ALTER TABLE document_chunks
                ADD COLUMN IF NOT EXISTS content_tsv tsvector
            """))

            # Create GIN index for FTS if not exists
            conn.execute(text("""
                CREATE INDEX IF NOT EXISTS idx_chunks_content_tsv
                ON document_chunks USING GIN (content_tsv)
            """))

            # Backfill tsvector for any existing chunks that were ingested before this migration
            conn.execute(text("""
                UPDATE document_chunks
                SET content_tsv = to_tsvector('english', content)
                WHERE content_tsv IS NULL
            """))

            conn.commit()

        logger.info("database_ready")

    except Exception as e:
        logger.error("database_init_failed", error=str(e))

    yield

    logger.info("shutting_down")


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Chat with your documents — Hybrid RAG (pgvector + BM25) + Reranking + Groq LLM",
    openapi_url=f"{settings.API_V1_STR}/openapi.json",
    docs_url=f"{settings.API_V1_STR}/docs",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix=settings.API_V1_STR)


@app.get("/", include_in_schema=False)
def root():
    return {
        "name": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "features": ["hybrid-search", "reranking", "multi-turn"],
        "docs": f"{settings.API_V1_STR}/docs",
    }
