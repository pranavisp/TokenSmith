"""
semantic_cache.py

Implements a semantic query-answer cache with validation.
Stores past queries, embeddings, and generated answers.
Retrieves cached responses based on embedding similarity with cross-encoder validation.
"""

import sqlite3
import hashlib
import numpy as np
from pathlib import Path
from typing import Optional, Dict, List, Tuple, Any
from dataclasses import dataclass, asdict
import json
from datetime import datetime

@dataclass
class CachedQueryAnswer:
    """Represents a cached query-answer pair."""
    query: str
    query_embedding: np.ndarray
    answer: str
    retrieved_chunks: List[str]  # Chunks used to generate the answer
    timestamp: str
    access_count: int = 0


class SemanticQueryAnswerCache:
    """
    Semantic cache layer for query-answer pairs.
    
    Features:
    - Stores query embeddings and generated answers
    - Retrieves candidates based on embedding similarity
    - Validates cache hits using cross-encoder scoring
    - Tracks cache statistics (hit rate, access patterns)
    """
    
    def __init__(self, cache_dir: str = "index/cache", similarity_threshold: float = 0.85, max_entries: int = 500):
        """
        Initialize the semantic cache.
        
        Args:
            cache_dir: Directory to store cache database
            similarity_threshold: Minimum embedding similarity for retrieval (0-1)
            max_entries: Maximum number of cache entries to retain before eviction
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.cache_dir / "semantic_cache.db"
        self.similarity_threshold = similarity_threshold
        self.max_entries = max_entries
        
        # Statistics tracking
        self.stats = {
            "queries_cached": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "validation_passed": 0,
            "validation_failed": 0,
            "evicted_entries": 0,
        }
        
        self._init_db()
    
    def _init_db(self):
        """Initialize SQLite database schema."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS query_answers (
                    query_id TEXT PRIMARY KEY,
                    query_text TEXT UNIQUE NOT NULL,
                    query_embedding BLOB NOT NULL,
                    answer TEXT NOT NULL,
                    retrieved_chunks TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    access_count INTEGER DEFAULT 0,
                    last_accessed TEXT
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_query_text ON query_answers(query_text)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_timestamp ON query_answers(timestamp)")
    
    def store(self, query: str, query_embedding: np.ndarray, answer: str, 
              retrieved_chunks: List[int]) -> str:
        """
        Store a query-answer pair in the cache.
        
        Args:
            query: The user's question
            query_embedding: The embedding vector for the query
            answer: The generated answer
            retrieved_chunks: List of chunk indices used to generate the answer
            
        Returns:
            Query ID (hash of query text)
        """
        query_id = hashlib.md5(query.encode()).hexdigest()
        timestamp = datetime.now().isoformat()
        embedding_blob = query_embedding.astype(np.float32).tobytes()
        chunks_json = json.dumps(retrieved_chunks)
        
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO query_answers 
                    (query_id, query_text, query_embedding, answer, retrieved_chunks, timestamp, access_count, last_accessed)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (query_id, query, embedding_blob, answer, chunks_json, timestamp, 0, timestamp))
                conn.commit()
            
            self.stats["queries_cached"] += 1
            self._enforce_cache_size()
            return query_id
        except Exception as e:
            print(f"Error storing in cache: {e}")
            return query_id
    
    def retrieve_candidates(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Dict]:
        """
        Retrieve candidate cached queries based on embedding similarity.
        
        Args:
            query_embedding: Embedding vector of the new query
            top_k: Number of candidates to retrieve
            
        Returns:
            List of candidate cached entries (sorted by similarity)
        """
        query_embedding = query_embedding.astype(np.float32)
        
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM query_answers").fetchall()
        
        if not rows:
            return []
        
        candidates = []
        for row in rows:
            cached_embedding = np.frombuffer(row['query_embedding'], dtype=np.float32)
            
            # Compute cosine similarity
            similarity = self._cosine_similarity(query_embedding, cached_embedding)
            
            # Only include if above threshold
            if similarity >= self.similarity_threshold:
                candidates.append({
                    "query_id": row['query_id'],
                    "query_text": row['query_text'],
                    "answer": row['answer'],
                    "retrieved_chunks": json.loads(row['retrieved_chunks']),
                    "similarity": float(similarity),
                    "access_count": row['access_count'],
                    "timestamp": row['timestamp'],
                })
        
        # Sort by similarity (descending)
        candidates.sort(key=lambda x: x['similarity'], reverse=True)
        return candidates[:top_k]
    
    def get_cached_answer(self, query_embedding: np.ndarray, 
                         cross_encoder_validator=None, 
                         new_query: Optional[str] = None,
                         validation_threshold: float = 0.85) -> Optional[Dict]:
        """
        Attempt to retrieve and validate a cached answer.
        
        Uses two-stage validation:
        1. Embedding similarity (fast, broad filtering)
        2. Cross-encoder scoring (strict, semantic matching)
        
        Args:
            query_embedding: Embedding of the new query
            cross_encoder_validator: Optional CrossEncoder model for strict validation
            new_query: The new query text (required for cross-encoder validation)
            validation_threshold: Minimum cross-encoder score for acceptance
            
        Returns:
            Cached result dict if found and validated, None otherwise
        """
        candidates = self.retrieve_candidates(query_embedding, top_k=3)
        
        if not candidates:
            self.stats["cache_misses"] += 1
            return None
        
        # Try each candidate in order of similarity
        for candidate in candidates:
            validated = True
            validation_score = candidate["similarity"]  # Fallback to embedding similarity
            
            # Use cross-encoder if provided for STRICT validation
            if cross_encoder_validator is not None and new_query is not None:
                try:
                    # Cross-encoder scores semantic relevance on a scale (typically 0-1 or normalized)
                    ce_score = cross_encoder_validator.predict([
                        [new_query, candidate["query_text"]]
                    ])[0]
                    
                    validation_score = float(ce_score)
                    validated = validation_score >= validation_threshold
                    
                    if validated:
                        self.stats["cache_hits"] += 1
                        self.stats["validation_passed"] += 1
                        self._update_access_count(candidate["query_id"])
                        
                        return {
                            "answer": candidate["answer"],
                            "retrieved_chunks": candidate["retrieved_chunks"],
                            "cached_query": candidate["query_text"],
                            "similarity": candidate["similarity"],
                            "validation_score": validation_score,
                            "validation_method": "cross_encoder",
                            "cache_hit": True,
                        }
                    else:
                        self.stats["validation_failed"] += 1
                        # Continue to next candidate
                        
                except Exception as ce_error:
                    print(f"Cross-encoder validation error: {ce_error}")
                    # Fall back to embedding similarity only
                    validated = True
            
            # If using embedding similarity only (no cross-encoder)
            if validated and cross_encoder_validator is None:
                self.stats["cache_hits"] += 1
                self.stats["validation_passed"] += 1
                self._update_access_count(candidate["query_id"])
                
                return {
                    "answer": candidate["answer"],
                    "retrieved_chunks": candidate["retrieved_chunks"],
                    "cached_query": candidate["query_text"],
                    "similarity": candidate["similarity"],
                    "validation_score": validation_score,
                    "validation_method": "embedding_similarity",
                    "cache_hit": True,
                }
        
        self.stats["cache_misses"] += 1
        return None
    
    def _update_access_count(self, query_id: str):
        """Update access count and last accessed timestamp."""
        timestamp = datetime.now().isoformat()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                UPDATE query_answers 
                SET access_count = access_count + 1, last_accessed = ?
                WHERE query_id = ?
            """, (timestamp, query_id))
            conn.commit()

    def _enforce_cache_size(self):
        """Evict the oldest cache entries when the cache exceeds max_entries."""
        if self.max_entries <= 0:
            return

        with sqlite3.connect(self.db_path) as conn:
            count = conn.execute("SELECT COUNT(*) FROM query_answers").fetchone()[0]
            if count <= self.max_entries:
                return

            to_remove = count - self.max_entries
            rows = conn.execute(
                "SELECT query_id FROM query_answers ORDER BY last_accessed ASC, timestamp ASC LIMIT ?",
                (to_remove,)
            ).fetchall()
            query_ids = [row[0] for row in rows]
            if not query_ids:
                return

            conn.executemany(
                "DELETE FROM query_answers WHERE query_id = ?",
                [(query_id,) for query_id in query_ids],
            )
            conn.commit()
            self.stats["evicted_entries"] += len(query_ids)
    
    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        dot_product = np.dot(a, b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        
        if norm_a == 0 or norm_b == 0:
            return 0.0
        
        return float(dot_product / (norm_a * norm_b))
    
    def get_stats(self) -> Dict:
        """Return cache statistics."""
        total_queries = self.stats["cache_hits"] + self.stats["cache_misses"]
        hit_rate = (self.stats["cache_hits"] / total_queries) if total_queries > 0 else 0
        
        return {
            **self.stats,
            "total_queries": total_queries,
            "hit_rate": hit_rate,
            "cache_size": len(self._get_all_cached()),
        }
    
    def _get_all_cached(self) -> List[Dict]:
        """Get all cached entries."""
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM query_answers").fetchall()
        return [dict(row) for row in rows]
    
    def clear_cache(self):
        """Clear all cached data."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM query_answers")
            conn.commit()
        self.stats = {k: 0 for k in self.stats.keys()}
    
    def get_cache_size(self) -> int:
        """Return number of cached entries."""
        with sqlite3.connect(self.db_path) as conn:
            count = conn.execute("SELECT COUNT(*) FROM query_answers").fetchone()[0]
        return count
