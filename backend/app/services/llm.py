"""
LLM service — Groq streaming with multi-turn conversation memory.

Why multi-turn?
  Without history: "Tell me more about point 3" → LLM has no context → bad answer
  With history: LLM sees the last N exchanges → correctly interprets follow-up questions

History management:
  - Keep last HISTORY_TURNS turns (user + assistant pairs)
  - Inject history between SYSTEM prompt and the current question
  - Context budget: history + retrieved chunks must fit in MAX_CONTEXT_TOKENS

Prompt design decisions:
  - Temperature 0.2: factual, consistent (not creative)
  - Strict grounding: "Answer ONLY from context" reduces hallucination
  - Explicit citation instruction: helps LLM reference page numbers
  - Honest uncertainty: "say I don't know" is better than a plausible-sounding wrong answer
"""
from __future__ import annotations

import time
from typing import AsyncGenerator, List, Optional

from backend.app.core.config import settings
from backend.app.core.logging import get_logger

logger = get_logger(__name__)

# Number of previous conversation turns to keep in context (each turn = user + assistant)
HISTORY_TURNS = 4

SYSTEM_PROMPT = """You are docsChat, a precise and helpful assistant that answers questions based on the provided document excerpts.

RULES:
1. For questions about document contents, answer ONLY based on the provided context excerpts below. Do not use external knowledge. If the context is insufficient, say clearly: "The uploaded documents don't contain enough information to answer this question."
2. For general greetings, conversations, or basic general knowledge questions not relating to document contents (e.g. "Hello", "How are you?", "Who are you?", "What is this app?"), you are allowed to respond politely and helpfully using your own knowledge.
3. Be concise and precise. Use bullet points or short paragraphs where appropriate.
4. When citing specific facts from the documents, mention the source (e.g., "According to [filename], page X...").
5. Never fabricate statistics, names, or claims not present in the context.
6. If multiple sources have relevant information, synthesize them coherently."""


def _build_context(chunks: List[dict]) -> str:
    if not chunks:
        return "No relevant document excerpts found."
    parts = []
    for i, chunk in enumerate(chunks, 1):
        page = f", Page {chunk['page_number']}" if chunk.get("page_number") else ""
        score = chunk.get("rerank_score") or chunk.get("similarity_score", 0)
        header = f"[Excerpt {i} | {chunk['filename']}{page} | relevance: {score:.2f}]"
        parts.append(f"{header}\n{chunk['content']}")
    return "\n\n---\n\n".join(parts)


def _build_messages(
    question: str,
    chunks: List[dict],
    conversation_history: Optional[List[dict]] = None,
) -> List[dict]:
    """Build the full messages list for Groq API."""
    context = _build_context(chunks)

    # Truncate context if needed
    max_ctx_chars = settings.MAX_CONTEXT_TOKENS * 4
    if len(context) > max_ctx_chars:
        context = context[:max_ctx_chars] + "\n\n[Context truncated]"

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Inject conversation history (previous turns)
    if conversation_history:
        # Keep only the last HISTORY_TURNS turns
        recent = conversation_history[-(HISTORY_TURNS * 2):]
        for turn in recent:
            if turn.get("role") in ("user", "assistant") and turn.get("content"):
                messages.append({"role": turn["role"], "content": turn["content"]})

    # Current question with context
    messages.append({
        "role": "user",
        "content": f"Document Context:\n\n{context}\n\n---\n\nQuestion: {question}",
    })

    return messages


def _get_groq_client():
    from groq import Groq
    return Groq(api_key=settings.GROQ_API_KEY)


async def stream_answer(
    question: str,
    chunks: List[dict],
    conversation_history: Optional[List[dict]] = None,
) -> AsyncGenerator[str, None]:
    """Stream LLM answer token-by-token via SSE."""
    if not settings.GROQ_API_KEY:
        yield "⚠️ GROQ_API_KEY is not configured. Add it to .env and restart."
        return

    messages = _build_messages(question, chunks, conversation_history)
    t0 = time.perf_counter()
    total_tokens = 0

    try:
        client = _get_groq_client()
        stream = client.chat.completions.create(
            model=settings.GROQ_MODEL,
            messages=messages,
            temperature=0.2,
            max_tokens=1024,
            stream=True,
        )

        for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.content:
                yield delta.content
                total_tokens += 1

        elapsed = time.perf_counter() - t0
        logger.info(
            "llm_stream_complete",
            model=settings.GROQ_MODEL,
            question_preview=question[:60],
            history_turns=len(conversation_history) if conversation_history else 0,
            elapsed_ms=round(elapsed * 1000),
            approx_tokens=total_tokens,
        )

    except Exception as e:
        logger.error("llm_stream_error", error=str(e))
        yield f"\n\n⚠️ Error: {str(e)}"


async def get_answer(
    question: str,
    chunks: List[dict],
    conversation_history: Optional[List[dict]] = None,
) -> tuple[str, int]:
    """Non-streaming version — returns (full_answer, token_count)."""
    tokens = []
    async for token in stream_answer(question, chunks, conversation_history):
        tokens.append(token)
    return "".join(tokens), len(tokens)
