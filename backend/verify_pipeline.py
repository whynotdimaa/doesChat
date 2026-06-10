import sys
import os

# Set python path to backend
sys.path.append("/app")

from backend.app.services.chunker import chunk_pages
from backend.app.services.document_parser import PageContent
from backend.app.services.embedding import embed_query
from backend.app.services.reranker import rerank_chunks
from backend.app.services.query_condenser import condense_query
from backend.app.core.config import settings

def run_tests():
    print("==================================================")
    print("🚀 STARTING RAG PIPELINE DEEP INTEGRATION TESTS")
    print("==================================================")

    # 1. Test Chunker
    print("\n🔍 1. Testing Token-aware Chunker...")
    pages = [PageContent(page_number=1, text="Hello world. " * 300)]  # ~600 tokens
    chunks = chunk_pages(pages)
    print(f"   Generated: {len(chunks)} chunks.")
    assert len(chunks) >= 2, "Should split into at least 2 chunks"
    assert chunks[0].chunk_index == 0, "First chunk index should be 0"
    assert chunks[1].chunk_index == 1, "Second chunk index should be 1"
    assert chunks[0].token_count > 0, "Token count should be populated"
    print("   ✅ Chunker: PASSED")

    # 2. Test Local Embeddings Model
    print("\n🔍 2. Testing Local Embeddings (FastEmbed)...")
    vector = embed_query("test query")
    print(f"   Embedding dimension: {len(vector)}")
    assert len(vector) == settings.EMBEDDING_DIM, f"Dimension should be {settings.EMBEDDING_DIM}"
    print("   ✅ Embeddings: PASSED")

    # 3. Test Cross-Encoder Reranker Normalization
    print("\n🔍 3. Testing Reranker & Rank Decay...")
    mock_chunks = [
        {"content": "First document excerpt", "similarity_score": 0.8, "filename": "doc1.txt"},
        {"content": "Second document excerpt", "similarity_score": 0.7, "filename": "doc2.txt"},
        {"content": "Third document excerpt", "similarity_score": 0.6, "filename": "doc3.txt"}
    ]
    reranked = rerank_chunks("test query", mock_chunks, top_k=3)
    print(f"   Reranked {len(reranked)} chunks.")
    assert len(reranked) == 3
    # Check rank decay scores (0.95 -> 0.6175 -> 0.4014)
    print(f"   Rank 1 score: {reranked[0]['rerank_score']}")
    print(f"   Rank 2 score: {reranked[1]['rerank_score']}")
    print(f"   Rank 3 score: {reranked[2]['rerank_score']}")
    assert reranked[0]['rerank_score'] == 0.95, "Rank 1 must be 0.95"
    assert reranked[1]['rerank_score'] == 0.6175, "Rank 2 must be 0.6175"
    assert reranked[2]['rerank_score'] == 0.4014, "Rank 3 must be 0.4014"
    print("   ✅ Reranker: PASSED")

    # 4. Test Query Condenser (Groq LLM)
    print("\n🔍 4. Testing Query Condenser (Conversational Memory)...")
    history = [
        {"role": "user", "content": "Tell me about Basecamp communication principles."},
        {"role": "assistant", "content": "According to the excerpts, Basecamp communication principles are:\n1. \"Work can wait\": Not every message requires immediate response.\n2. Long-form writing over short messages: Prevents misunderstandings.\n3. Default to public channels: Prevents knowledge silos.\n4. \"I disagree and commit\": Reduces endless async debate.\n5. Meeting decisions must be documented with action items and owners."}
    ]
    
    # Test ordinal reference (1-based list resolving)
    condensed_ordinal = condense_query("Explain the fourth one.", history)
    print(f"   Original: 'Explain the fourth one.'")
    print(f"   Condensed: '{condensed_ordinal}'")
    assert "i disagree and commit" in condensed_ordinal.lower(), "Should resolve to the 4th item"
    # Ensure no explanation/quotes/preamble is returned
    assert "refer" not in condensed_ordinal.lower() and "explain" not in condensed_ordinal.lower(), "Should not contain conversational preamble"
    
    # Test pronoun reference (HNSW)
    history_hnsw = [
        {"role": "user", "content": "What is HNSW and how does it work?"},
        {"role": "assistant", "content": "According to the excerpts, HNSW is an algorithm for ANN search. Key features:\n* Multi-layer graph of nearest neighbors.\n* Query time: O(log n) on average.\n* Tradeoff: High memory usage, as the entire graph is stored in RAM for performance."}
    ]
    condensed_pronoun = condense_query("Why does it have high memory usage?", history_hnsw)
    print(f"   Original: 'Why does it have high memory usage?'")
    print(f"   Condensed: '{condensed_pronoun}'")
    assert "hnsw" in condensed_pronoun.lower(), "Should resolve pronoun 'it' to 'HNSW'"
    assert "refer" not in condensed_pronoun.lower(), "Should not contain conversational preamble"
    print("   ✅ Query Condenser: PASSED")

    print("\n==================================================")
    print("🎉 ALL DEEP INTEGRATION TESTS PASSED SUCCESSFULLY!")
    print("==================================================")

if __name__ == "__main__":
    run_tests()
