# docsChat 📄🤖

> **AI-powered document Q&A using RAG — Chat With Your Docs**

A production-quality full-stack RAG application that lets you upload documents (PDF, DOCX, TXT, MD) and have a natural-language conversation with their content. Built with FastAPI, React, PostgreSQL + pgvector, and Groq LLM.

![docsChat UI](docs/screenshot.png)

---

## 🚀 Quick Setup (2 minutes)

**Prerequisites:** Docker Desktop installed and running.

```bash
git clone <your-repo-url> docsChat
cd docsChat

# Add your Groq API key (free at console.groq.com — no credit card)
echo "GROQ_API_KEY=your_key_here" >> .env

# Start everything
docker compose up --build
```

| Service | URL |
|---|---|
| Frontend UI | http://localhost:3000 |
| API (Swagger docs) | http://localhost:8000/api/v1/docs |
| Health check | http://localhost:8000/api/v1/health |

> **First run note:** fastembed downloads the ~60MB `BAAI/bge-small-en-v1.5` embedding model. It's cached in a Docker volume — subsequent starts are instant.

---

## 🏗️ Architecture

```
┌────────────────────────────────────────────────────────┐
│              React Frontend (Vite)                      │
│  Drag-drop upload → SSE Streaming Chat → Source Cards  │
└───────────────────┬────────────────────────────────────┘
                    │ HTTP + SSE (text/event-stream)
┌───────────────────▼────────────────────────────────────┐
│              FastAPI Backend (Python 3.11)              │
│                                                         │
│  POST /upload ──► document_parser ──► chunker ──► embed │
│  POST /chat/stream ──► retrieval ──► llm (stream)       │
│  GET  /health, /documents                               │
│                                                         │
│  Services:                                              │
│  ┌──────────────────┐  ┌──────────────────────────────┐│
│  │ document_parser  │  │ chunker (tiktoken-aware)      ││
│  │ PDF/DOCX/TXT/MD  │  │ 400-token chunks, 80 overlap ││
│  └──────────────────┘  └──────────────────────────────┘│
│  ┌──────────────────┐  ┌──────────────────────────────┐│
│  │ embedding        │  │ retrieval (cosine similarity) ││
│  │ fastembed local  │  │ pgvector <=> operator, top-5  ││
│  └──────────────────┘  └──────────────────────────────┘│
│  ┌──────────────────────────────────────────────────── ┐│
│  │ llm (Groq streaming, llama-3.3-70b-versatile)       ││
│  └─────────────────────────────────────────────────────┘│
└───────────────────┬────────────────────────────────────┘
                    │
┌───────────────────▼────────────────────────────────────┐
│  PostgreSQL 15 + pgvector                              │
│  documents table + document_chunks (Vector(384))       │
└────────────────────────────────────────────────────────┘
```

---

## 🧠 RAG / LLM Decisions

### LLM: Groq + llama-3.1-8b-instant / llama-3.3-70b-versatile
- **Why Groq?** Free tier (no credit card), fastest inference (~800-1000 tok/s) — streaming feels instantaneous.
- **Why llama-3.1-8b-instant?** High rate limits and low latency, ideal for intensive interactive testing. Can easily toggle to **llama-3.3-70b-versatile** (configured in `.env`) which matches GPT-4o quality on benchmarks.
- **Alternatives considered:** OpenAI GPT-4o-mini (cost, API dependency, vendor lock-in), local Ollama (requires GPU/large download).

### Embeddings: fastembed + BAAI/bge-small-en-v1.5 (384-dim)
- **Why local?** Zero API cost, no rate limits, no internet required at inference time.
- **Why bge-small?** Outperforms text-embedding-ada-002 on MTEB retrieval benchmarks at 1/5 the size (~60MB). MIT license.
- **Alternatives considered:** OpenAI `text-embedding-3-small`, Sentence-BERT.

### Vector Database: PostgreSQL + pgvector
- **Why pgvector?** Zero additional infrastructure, transactional consistency with document metadata, cosine similarity via native SQL operator (`<=>`).
- **Alternatives considered:** Pinecone (SaaS, cost), Chroma (separate container), Qdrant.

### Chunking Strategy: Token-aware + sentence-boundary aware
- **Chunk size:** 400 tokens (≈300 words). Balances context richness vs retrieval precision.
- **Overlap:** 80 tokens (~20%). Prevents losing context at chunk boundaries.
- **Sentence splitting:** No mid-sentence breaks — regex-based sentence detection.

### Retrieval: Hybrid (Vector + BM25) + RRF + Cross-Encoder Reranking
- **Stage 1 (Dense):** pgvector cosine similarity search (top 15 candidates).
- **Stage 1 (Sparse):** PostgreSQL full-text search with `tsvector` and `plainto_tsquery` (top 15 candidates).
- **Stage 2 (Fusion):** Reciprocal Rank Fusion (RRF) with standard $k=60$ merges both lists.
- **Stage 3 (Rerank):** Cross-encoder reranking via `flashrank` (ONNX-based `ms-marco-MiniLM-L-12-v2`) re-scores top candidates, outputting the final top 5 chunks.

### Prompt Engineering & Guardrails
```
SYSTEM: "Answer ONLY based on provided context. If context is insufficient, 
         say so honestly. Never extrapolate."
```
- Temperature: `0.2` — factual, consistent answers
- Context injection: numbered source citations make it easy for LLM to reference sources
- Hard context limit: 6000 tokens (~4500 words) fed to LLM
- Guardrail: explicit "say I don't know" instruction reduces hallucination

### Observability
- **Structured JSON logging** via `structlog` — every service emits `{event, elapsed_ms, metadata}` JSON
- Logged events: upload acceptance, parse success, chunk count, embedding latency, retrieval scores, LLM token count
- `GET /health` endpoint reports DB + Groq config status
- Ready for Datadog/CloudWatch by piping stdout JSON

---

## ⚙️ Key Technical Decisions

| Decision | Choice | Why |
|---|---|---|
| Streaming | SSE (Server-Sent Events) | Simpler than WebSockets for one-directional LLM streaming; native browser support |
| Background processing | FastAPI `BackgroundTasks` | Embedding takes 1-5s; async processing returns HTTP 202 immediately, frontend polls |
| DB migrations | `create_all()` on startup | Pragmatic for this scope; Alembic recommended for production |
| Frontend state | Custom hooks (no Redux) | Lean and sufficient; `useChat` + `useDocuments` are self-contained |
| File size limit | 50 MB | Balances UX (large PDFs) vs memory (embedding all chunks) |
| Polling interval | 2s | Fast enough UX feedback; low server load |

---

## 🏭 Productionization Roadmap (AWS/GCP/Azure)

### What would need to change:

**Storage & Scale:**
- Replace local file buffer with S3/GCS presigned upload URLs (bypass backend for large files)
- Use RDS Postgres (Aurora Serverless v2) with pgvector extension — managed, auto-scaling
- Move fastembed to ECS task with GPU support (g4dn.xlarge) for batch embedding at scale

**Processing:**
- Replace `BackgroundTasks` with **SQS/Pub-Sub + worker pool** — decouple ingestion from API, handle failures with DLQ
- Add Redis for caching frequent queries (same question → cached embedding + retrieved chunks)

**Serving:**
- ECS Fargate (backend) + CloudFront CDN (frontend) + ALB
- Auto-scaling backend on CPU/request metrics
- Multi-region for latency (embedding inference near users)

**LLM:**
- Switch to **AWS Bedrock** (Llama 3.3 available) or keep Groq for cost/speed
- Add **LLM response caching** (exact match on question+context hash)

**Security:**
- API key authentication (JWT or API Gateway)
- S3 presigned URLs with expiry for document downloads
- VPC with private subnets for RDS

**Observability:**
- Forward structlog JSON → CloudWatch Logs / Datadog
- Custom metrics: embedding latency p99, retrieval score distribution, LLM token cost
- Tracing: AWS X-Ray or OpenTelemetry for end-to-end request traces

**Quality:**
- Add **reranking** step (Cohere Rerank or cross-encoder) between retrieval and LLM
- Implement **RAG evaluation** (RAGAS metrics: faithfulness, answer relevancy)
- A/B test chunk sizes and overlap ratios

---

## 🛠️ Engineering Standards

### Followed:
- ✅ **Separation of concerns** — services are single-responsibility (parser, chunker, embedder, retriever, reranker, query condenser, LLM).
- ✅ **Multi-stage Retrieval Pipeline** — Hybrid search (Dense Vector + Sparse BM25) + Reciprocal Rank Fusion (RRF) + Cross-Encoder Reranking.
- ✅ **Conversational Query Condensing** — 1-indexed list-aware query rewriter that resolves pronouns/references using conversation history before database retrieval.
- ✅ **12-Factor App** — configuration via environment variables, stateless processes.
- ✅ **Structured logging** — JSON logs via `structlog` with consistent fields for observability.
- ✅ **Error handling** — background tasks catch and record errors to DB status.
- ✅ **Health endpoint** — `/health` returns DB and LLM configuration status.
- ✅ **Typed schemas** — Pydantic v2 for all API request/response validation.
- ✅ **Connection pooling** — SQLAlchemy pool_size=5, max_overflow=10.
- ✅ **Docker Containerization** — reproducible multi-container setup (db, backend, frontend) with named volumes.

### Skipped (and why):
- ❌ **Alembic migrations** — `create_all()` is sufficient for this prototype; would add in production.
- ❌ **Authentication & Multi-tenancy** — out of scope for this assignment; add JWT middleware and tenancy scopes for production.
- ❌ **Full integration test suite** — unit tests cover core logic; full API integration tests would require a clean test DB pipeline.

---

## 🤖 How I Used AI Tools

I built this project using **Antigravity (Google DeepMind)** as my primary coding assistant.

**How I leveraged it:**
- Generated boilerplate code (FastAPI routes, Pydantic schemas, Docker configs) — reviewed every line for correctness
- Used it to write the chunker and embedding service stubs, then manually tuned the chunking logic after testing with real documents
- Generated CSS design system tokens — customized the color palette and animations to match my aesthetic intent
- Suggested fastembed as embedding solution (I validated benchmarks independently before committing)

**My rules for AI-assisted development:**
- **Never trust AI output blindly** — every generated function was read, understood, and often modified
- **AI for speed, human for judgment** — let AI handle repetitive structure (error handlers, type hints), focus my energy on architecture and algorithmic decisions (chunking strategy, retrieval approach)
- **Commit incrementally** — test each service in isolation before wiring together
- **README is mine** — this document reflects my actual reasoning, not AI-generated marketing copy

**Where I would not use AI:**
- Security-critical code (auth, input sanitization) — too easy to miss subtle vulnerabilities in generated code
- Business logic where correctness is paramount — prefer writing tests first, then implementation

---

## 🔮 What I'd Do Differently With More Time

1. **RAG Evaluation Pipeline (RAGAS)** — Implement automated evaluation metrics (faithfulness, answer relevancy, context recall) to quantitatively measure retrieval and generation quality.

2. **OCR & Multimodal Parsing** — Integrate tools like `Unstructured` or `tesseract` to parse complex PDF layouts, figures, and charts, rather than relying solely on raw text extraction.

3. **Vector DB Index Scaling** — Add an HNSW index to pgvector (using `ivfflat` or `hnsw` index structures in SQL) to speed up retrieval as the number of chunks grows to millions.

4. **Query Routing** — Implement a query router to classify incoming questions (e.g., metadata filter, vector search, or general conversation) and route them to the most efficient sub-pipeline.

5. **Advanced Context Compression** — Use tools like `LLMLingua` to compress retrieved contexts, saving input tokens and reducing API costs while preserving critical information.

---

## 📁 Project Structure

```
docsChat/
├── backend/
│   ├── app/
│   │   ├── api/endpoints.py      # FastAPI routes (upload, chat/stream, health)
│   │   ├── core/
│   │   │   ├── config.py         # Pydantic settings (12-factor)
│   │   │   └── logging.py        # structlog JSON setup
│   │   ├── db/session.py         # SQLAlchemy session + pooling
│   │   ├── models/document.py    # ORM: Document, DocumentChunk (Vector)
│   │   ├── schemas/document.py   # Pydantic v2 schemas
│   │   ├── services/
│   │   │   ├── document_parser.py # PDF/DOCX/TXT/MD extraction
│   │   │   ├── chunker.py         # Token-aware sentence chunker
│   │   │   ├── embedding.py       # fastembed local embeddings
│   │   │   ├── retrieval.py       # pgvector cosine similarity
│   │   │   └── llm.py             # Groq streaming LLM
│   │   └── main.py               # FastAPI app + lifespan
│   ├── tests/
│   │   ├── test_rag.py           # Chunker + parser unit tests
│   │   └── test_main.py          # API endpoint tests
│   └── requirements.txt
├── frontend/
│   └── src/
│       ├── api/client.js         # Typed API client + SSE streaming
│       ├── components/
│       │   ├── Header.jsx        # Logo + tech badges + health status
│       │   ├── Sidebar.jsx       # Drag-drop upload + document list
│       │   ├── ChatWindow.jsx    # Streaming chat + suggestions
│       │   └── SourceCard.jsx    # Expandable source citation
│       ├── hooks/
│       │   ├── useChat.js        # SSE streaming state
│       │   └── useDocuments.js   # Document CRUD + polling
│       ├── App.jsx
│       └── index.css             # Premium dark design system
├── docker/
│   ├── Dockerfile.backend
│   └── Dockerfile.frontend
├── docker-compose.yml
├── .env                          # Your Groq API key goes here
└── README.md
```
