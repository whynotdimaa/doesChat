"""
Query Condensing — rewrites ambiguous follow-up questions into standalone queries.

Problem it solves:
  Without this: "Tell me more about the second point" → retrieval searches for
               "second point" in documents → finds wrong chunk → wrong answer.

  With this:    "Tell me more about the second point" + history about burnout/Netflix
               → LLM rewrites to "What are the details about mandatory PTO practices
                  at Netflix for remote workers?" → retrieval finds correct chunks.

When to rewrite:
  - Only when there IS conversation history (first question is always standalone)
  - Only when the query looks like a follow-up (contains pronouns, "more", "that", "it", etc.)
  - Skip if query is clearly standalone (long, specific, contains proper nouns)

Cost:
  ~50-100 tokens per call (very cheap). Uses the same Groq model.
  Adds ~200-400ms latency only when rewriting is needed.
"""
from __future__ import annotations

import re
from typing import List, Optional

from backend.app.core.config import settings
from backend.app.core.logging import get_logger

logger = get_logger(__name__)

# Patterns that strongly suggest a follow-up / context-dependent query
_FOLLOWUP_PATTERNS = re.compile(
    r"""
    \b(
        it | its | that | those | these | they | them | their |   # pronouns
        this | the\s+above | the\s+previous |                      # demonstratives
        more\s+about | tell\s+me\s+more | elaborate | expand |    # expansion requests
        explain\s+(?:that|it|this|more) |
        what\s+about | how\s+about |
        first\s+point | second\s+point | third\s+point |           # numbered refs
        \d+(?:st|nd|rd|th)\s+point |
        previous | last\s+(?:one|point|item|answer) |
        give\s+me\s+(?:more|details|examples) |
        can\s+you\s+(?:elaborate|expand|explain\s+more)
    )\b
    """,
    re.IGNORECASE | re.VERBOSE,
)

CONDENSE_SYSTEM = (
    "You are a query rewriter for a document retrieval system. "
    "Your job is to rewrite the user's follow-up question into a clear, standalone search query. "
    "If the follow-up question refers to a specific point or item from the previous AI answer (e.g., 'second point', 'first point', 'fourth point', 'point 2'), "
    "resolve it to the exact topic of that item. "
    "CRITICAL: Always use 1-based indexing when resolving ordinal references. For example: "
    "'first' is item 1, 'second' is item 2, 'third' is item 3, 'fourth' is item 4, 'fifth' is item 5. "
    "Do NOT use 0-based indexing (where 'fourth' would be item 5). "
    "Output ONLY the standalone search query. Do NOT write any introduction, explanation, quotes, or preamble.\n\n"
    "Example: if the previous answer listed burnout statistics and wellbeing practices, and the user asks "
    "'Tell me more about the second point', and the second point in the statistics list was that remote workers "
    "work 1.4 hours more per day, output: "
    "remote workers work average 1.4 hours more per day always-on phenomenon"
)


def _looks_like_followup(question: str) -> bool:
    """Heuristic: is this question a follow-up that needs context to be understood?"""
    q = question.strip()
    # Very short queries are almost always follow-ups
    if len(q.split()) <= 5:
        return True
    # Pattern match
    if _FOLLOWUP_PATTERNS.search(q):
        return True
    return False


def condense_query(
    question: str,
    conversation_history: Optional[List[dict]],
) -> str:
    """
    If the question is a context-dependent follow-up, rewrite it as a
    standalone search query using the conversation history.

    Returns the original question unchanged if:
    - There is no conversation history
    - The question already looks standalone
    - The LLM call fails (graceful degradation)
    """
    # No history → first question → always standalone
    if not conversation_history:
        return question

    # Looks standalone → skip rewriting (saves latency + cost)
    if not _looks_like_followup(question):
        logger.debug("query_condenser_skip", reason="standalone_query", question=question[:60])
        return question

    if not settings.GROQ_API_KEY:
        return question

    try:
        from groq import Groq
        client = Groq(api_key=settings.GROQ_API_KEY)

        # Find the last assistant turn — show it in full (up to 2000 chars, from the end)
        # so that numbered lists at the BOTTOM of long answers are visible
        last_assistant = ""
        last_user = ""
        for m in reversed(conversation_history):
            if m.get("role") == "assistant" and m.get("content") and not last_assistant:
                last_assistant = m["content"][-2000:]  # tail of message = where lists often end
            elif m.get("role") == "user" and m.get("content") and not last_user:
                last_user = m["content"]

        # Build a focused prompt that gives the model the last exchange clearly
        prompt_parts = []
        if last_user:
            prompt_parts.append(f"Previous user question: {last_user[:200]}")
        if last_assistant:
            prompt_parts.append(f"Previous AI answer (may be truncated at start):\n{last_assistant}")

        prompt_parts.append(f"\nNew follow-up question: {question}")
        prompt_parts.append(
            "\nTask: Rewrite the follow-up question as a highly specific, standalone search query. "
            "If the question refers to a specific item (like 'second point' or 'point 2'), resolve it "
            "to the exact topic from the previous AI answer. "
            "Output ONLY the standalone search query — no explanations, no quotes, no intro."
        )

        prompt = "\n\n".join(prompt_parts)

        response = client.chat.completions.create(
            model=settings.GROQ_MODEL,
            messages=[
                {"role": "system", "content": CONDENSE_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=128,
            stream=False,
        )

        condensed = response.choices[0].message.content.strip()

        # Sanity check: ignore if the model returned something weird
        if condensed and len(condensed) > 5 and condensed != question:
            logger.info(
                "query_condensed",
                original=question[:80],
                condensed=condensed[:80],
            )
            return condensed

    except Exception as e:
        logger.warning("query_condenser_failed", error=str(e), fallback="original_query")

    return question

