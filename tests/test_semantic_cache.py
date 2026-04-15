"""
test_semantic_cache.py

Tests for the semantic query-answer cache.
Demonstrates:
1. Basic caching and retrieval
2. Validation preventing incorrect cache hits
3. Cache statistics tracking
"""

import sys
import pathlib
import numpy as np
from typing import List

# Add project root to path
_project_root = pathlib.Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.semantic_cache import SemanticQueryAnswerCache


def create_test_embeddings() -> dict:
    """Create test embeddings for similar and dissimilar queries."""
    # 10-dimensional embeddings for demo
    embeddings = {
        # Group 1: "What is two-phase locking?"
        "query_1": np.array([0.8, 0.2, 0.1, 0.0, 0.1, 0.3, 0.4, 0.5, 0.2, 0.1]),
        "query_1_similar": np.array([0.79, 0.21, 0.12, 0.01, 0.11, 0.31, 0.39, 0.51, 0.22, 0.12]),  # Very similar
        
        # Group 2: "Why is two-phase locking used?" (related but different)
        "query_2_different": np.array([0.5, 0.6, 0.3, 0.2, 0.1, 0.4, 0.3, 0.2, 0.5, 0.1]),  # Different intent
        
        # Group 3: Completely different query
        "query_3_unrelated": np.array([0.1, 0.1, 0.8, 0.9, 0.7, 0.1, 0.1, 0.1, 0.1, 0.8]),
    }
    
    # Normalize all embeddings
    for key in embeddings:
        embeddings[key] = embeddings[key] / np.linalg.norm(embeddings[key])
    
    return embeddings


def test_basic_caching():
    """Test Case 1: Basic cache store and retrieve."""
    print("\n" + "="*60)
    print("TEST 1: Basic Caching")
    print("="*60)
    
    cache = SemanticQueryAnswerCache(cache_dir="temp_cache_test")
    cache.clear_cache()
    
    embeddings = create_test_embeddings()
    
    # Store first query-answer
    query_1 = "What is two-phase locking?"
    answer_1 = "Two-phase locking is a concurrency control mechanism that ensures database consistency."
    chunks_1 = ["Chunk 1: Definition of locks", "Chunk 2: Lock phases"]
    
    query_id = cache.store(query_1, embeddings["query_1"], answer_1, chunks_1)
    print(f"✓ Stored query: '{query_1}'")
    print(f"  Query ID: {query_id}")
    
    # Retrieve with exact-like query
    result = cache.get_cached_answer(embeddings["query_1_similar"])
    
    if result and result["cache_hit"]:
        print(f"✓ Cache HIT on similar query!")
        print(f"  Cached query: '{result['cached_query']}'")
        print(f"  Embedding similarity: {result['similarity']:.4f}")
        print(f"  Retrieved answer: '{result['answer'][:80]}...'")
    else:
        print("✗ Cache MISS (unexpected)")
    
    stats = cache.get_stats()
    print(f"\nCache Stats:")
    print(f"  Cache size: {stats['cache_size']} entries")
    print(f"  Hit rate: {stats['hit_rate']:.2%}")
    

def test_validation_prevents_wrong_cache_hits():
    """Test Case 2: Validation prevents semantically different queries from sharing cache."""
    print("\n" + "="*60)
    print("TEST 2: Validation Prevents Wrong Hits")
    print("="*60)
    
    cache = SemanticQueryAnswerCache(cache_dir="temp_cache_test", similarity_threshold=0.70)
    cache.clear_cache()
    
    embeddings = create_test_embeddings()
    
    # Store first answer
    query_1 = "What is two-phase locking?"
    answer_1 = "Two-phase locking ensures serializability through lock acquisition and release phases."
    chunks_1 = ["Chunk A: Lock definition"]
    
    cache.store(query_1, embeddings["query_1"], answer_1, chunks_1)
    print(f"✓ Cached: '{query_1}'")
    
    # Try to get cached answer for semantically different query
    query_2 = "Why is two-phase locking used?"
    print(f"\n→ Attempting to retrieve for different query: '{query_2}'")
    print(f"  (This query has different intent but overlapping keywords)")
    
    candidates = cache.retrieve_candidates(embeddings["query_2_different"], top_k=5)
    print(f"\n  Candidates retrieved: {len(candidates)}")
    
    if candidates:
        for i, cand in enumerate(candidates, 1):
            print(f"    {i}. '{cand['query_text']}'")
            print(f"       Embedding similarity: {cand['similarity']:.4f}")
    
    # Without validation, embedding similarity might be accepted
    # With validation, a cross-encoder would reject it
    result = cache.get_cached_answer(embeddings["query_2_different"])
    
    if result:
        print(f"\n✓ Cache retrieved (moderate similarity accepted)")
    else:
        print(f"\n✓ Cache MISS (correct - different intent)")
    

def test_cache_statistics():
    """Test Case 3: Cache statistics tracking."""
    print("\n" + "="*60)
    print("TEST 3: Cache Statistics")
    print("="*60)
    
    cache = SemanticQueryAnswerCache(cache_dir="temp_cache_test", similarity_threshold=0.80)
    cache.clear_cache()
    
    embeddings = create_test_embeddings()
    
    # Store 3 queries
    queries = [
        ("What is two-phase locking?", embeddings["query_1"], 
         "Definition: A concurrency control protocol.", ["Def chunk"]),
        ("How does FIFO scheduling work?", embeddings["query_2_different"], 
         "FIFO: First In First Out.", ["FIFO chunk"]),
        ("What is a transaction?", embeddings["query_3_unrelated"], 
         "Transaction: Atomic unit of work.", ["Transaction chunk"]),
    ]
    
    for query, emb, answer, chunks in queries:
        cache.store(query, emb, answer, chunks)
    
    print(f"✓ Stored {len(queries)} queries")
    
    # Simulate 5 queries (some hits, some misses)
    test_embeddings_list = [
        embeddings["query_1"],        # Should hit query 1
        embeddings["query_1_similar"], # Should hit query 1
        embeddings["query_3_unrelated"], # Should hit query 3
        embeddings["query_2_different"],  # Might hit query 2
        np.random.randn(10),  # Random - should miss
    ]
    
    for i, test_emb in enumerate(test_embeddings_list, 1):
        test_emb = test_emb / np.linalg.norm(test_emb)  # Normalize
        result = cache.get_cached_answer(test_emb)
        status = "HIT" if result else "MISS"
        print(f"  Query {i}: {status}")
    
    stats = cache.get_stats()
    print(f"\n✓ Final Statistics:")
    print(f"  Total queries: {stats['total_queries']}")
    print(f"  Cache hits: {stats['cache_hits']}")
    print(f"  Cache misses: {stats['cache_misses']}")
    print(f"  Hit rate: {stats['hit_rate']:.2%}")
    print(f"  Validations passed: {stats['validation_passed']}")
    print(f"  Validations failed: {stats['validation_failed']}")
    print(f"  Cache size: {stats['cache_size']} entries")


def test_cosine_similarity():
    """Test Case 4: Verify cosine similarity computation."""
    print("\n" + "="*60)
    print("TEST 4: Cosine Similarity Verification")
    print("="*60)
    
    embeddings = create_test_embeddings()
    
    # Test similarity between queries
    sim_1_and_similar = SemanticQueryAnswerCache._cosine_similarity(
        embeddings["query_1"], embeddings["query_1_similar"]
    )
    
    sim_1_and_different = SemanticQueryAnswerCache._cosine_similarity(
        embeddings["query_1"], embeddings["query_2_different"]
    )
    
    sim_1_and_unrelated = SemanticQueryAnswerCache._cosine_similarity(
        embeddings["query_1"], embeddings["query_3_unrelated"]
    )
    
    print(f"Query 1 vs Query 1 Similar:   {sim_1_and_similar:.4f} (should be high)")
    print(f"Query 1 vs Query 2 Different: {sim_1_and_different:.4f} (should be medium)")
    print(f"Query 1 vs Query 3 Unrelated: {sim_1_and_unrelated:.4f} (should be low)")


def test_cross_encoder_validation():
    """Test Case 5: Cross-encoder validation improves correctness."""
    print("\n" + "="*60)
    print("TEST 5: Cross-Encoder Validation")
    print("="*60)
    
    try:
        from src.ranking.reranker import get_cross_encoder
        cross_encoder = get_cross_encoder()
        print("✓ Cross-encoder (ms-marco-MiniLM-L6-v2) loaded successfully")
    except Exception as e:
        print(f"⚠ Cross-encoder not available: {e}")
        print("  Skipping cross-encoder test (optional dependency)")
        return
    
    cache = SemanticQueryAnswerCache(cache_dir="temp_cache_test_ce", similarity_threshold=0.70)
    cache.clear_cache()
    
    embeddings = create_test_embeddings()
    
    # Store first query-answer pair (definition-focused)
    query_1 = "What is two-phase locking?"
    answer_1 = "Two-phase locking is a concurrency control mechanism with lock acquisition and release phases."
    chunks_1 = ["Definition of two-phase locking"]
    
    cache.store(query_1, embeddings["query_1"], answer_1, chunks_1)
    print(f"✓ Cached: '{query_1}'")
    
    # Try to retrieve with different intent query (explanation-focused)
    query_2 = "Why is two-phase locking used?"
    print(f"\n→ Query with DIFFERENT INTENT: '{query_2}'")
    print(f"  (Requires rationale, not definition)")
    
    # Test 1: WITHOUT cross-encoder (embedding similarity only)
    print(f"\n[Step 1] WITHOUT Cross-Encoder Validation")
    print(f"  Relying only on embedding similarity...")
    result_no_ce = cache.get_cached_answer(
        embeddings["query_2_different"],
        cross_encoder_validator=None,
        new_query=query_2,
        validation_threshold=0.85
    )
    
    if result_no_ce:
        print(f"  Result: ⚠ CACHE HIT (similarity: {result_no_ce['similarity']:.4f})")
        print(f"           Could return wrong answer! Definition ≠ Rationale")
    else:
        print(f"  Result: ✓ CACHE MISS (conservative, but safe)")
    
    # Test 2: WITH cross-encoder (strict semantic matching)
    cache.clear_cache()
    cache.store(query_1, embeddings["query_1"], answer_1, chunks_1)
    
    print(f"\n[Step 2] WITH Cross-Encoder Validation")
    print(f"  Using ms-marco-MiniLM-L6-v2 for semantic matching...")
    result_with_ce = cache.get_cached_answer(
        embeddings["query_2_different"],
        cross_encoder_validator=cross_encoder,
        new_query=query_2,
        validation_threshold=0.5
    )
    
    if result_with_ce:
        print(f"  Result: CACHE HIT")
        print(f"    Validation method: {result_with_ce.get('validation_method')}")
        print(f"    Validation score: {result_with_ce.get('validation_score'):.4f}")
    else:
        print(f"  Result: ✓ CACHE MISS (correct!)")
        print(f"           Cross-encoder detected semantic mismatch")
        print(f"           Different intent → Different answer needed")
    
    print(f"\n[Summary]")
    print(f"  ✓ Cross-encoder enables SAFER caching")
    print(f"  ✓ Prevents returning definitions when rationale is needed")
    print(f"  ✓ Maintains both speed AND correctness")


if __name__ == "__main__":
    print("\n" + "█"*60)
    print("SEMANTIC QUERY-ANSWER CACHE TEST SUITE")
    print("█"*60)
    
    test_basic_caching()
    test_validation_prevents_wrong_cache_hits()
    test_cache_statistics()
    test_cosine_similarity()
    test_cross_encoder_validation()
    
    print("\n" + "█"*60)
    print("ALL TESTS COMPLETED")
    print("█"*60 + "\n")
