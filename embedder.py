"""
embedder.py — Embedding Engine & Semantic Deduplication for MaxCrawler

Components:
  • EmbeddingEngine  — sentence-transformers wrapper (all-MiniLM-L6-v2)
  • VectorStore      — Simple in-memory + disk-persisted vector index
  • SemanticDedup    — Detects near-duplicate pages via cosine similarity > threshold

Uses numpy + sklearn for vector operations — no ChromaDB dependency.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"
SIMILARITY_THRESHOLD = 0.85
MAX_TEXT_CHARS = 10_000  # truncate before embedding


# ──────────────────────────────────────────────
# Data Classes
# ──────────────────────────────────────────────

@dataclass
class DedupResult:
    """Result of a semantic deduplication check."""
    is_duplicate: bool
    duplicate_of: Optional[str] = None   # url_hash of the most similar existing page
    similarity: float = 0.0


@dataclass
class EmbeddingResult:
    """Embedding output for a single page."""
    url_hash: str
    vector: np.ndarray
    serialized: bytes  # numpy bytes for SQLite BLOB storage
    dedup: DedupResult


# ──────────────────────────────────────────────
# EmbeddingEngine — sentence-transformers
# ──────────────────────────────────────────────

class EmbeddingEngine:
    """Thin wrapper around sentence-transformers for text embedding.

    Loads the model lazily on first use to avoid startup cost
    when embeddings are not needed (e.g. dry-run mode).
    """

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        self._model_name = model_name
        self._model: Optional[SentenceTransformer] = None

    def _ensure_model(self) -> SentenceTransformer:
        if self._model is None:
            logger.info("Loading embedding model: %s", self._model_name)
            self._model = SentenceTransformer(self._model_name)
            logger.info("Embedding model loaded (dim=%d)", self.dimension)
        return self._model

    @property
    def dimension(self) -> int:
        """Return the embedding dimensionality."""
        model = self._ensure_model()
        return model.get_sentence_embedding_dimension()  # type: ignore[return-value]

    def encode(self, text: str) -> np.ndarray:
        """Encode a single text string into a numpy vector."""
        model = self._ensure_model()
        # Truncate to avoid OOM on very long texts
        truncated = text[:MAX_TEXT_CHARS]
        vector = model.encode(truncated, convert_to_numpy=True, show_progress_bar=False)
        return vector.astype(np.float32)

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        """Encode multiple texts into a 2D numpy array."""
        model = self._ensure_model()
        truncated = [t[:MAX_TEXT_CHARS] for t in texts]
        vectors = model.encode(truncated, convert_to_numpy=True, show_progress_bar=False)
        return vectors.astype(np.float32)

    @staticmethod
    def serialize(vector: np.ndarray) -> bytes:
        """Serialize a numpy vector to bytes for SQLite BLOB storage."""
        return vector.tobytes()

    @staticmethod
    def deserialize(blob: bytes, dtype: str = "float32") -> np.ndarray:
        """Deserialize bytes from SQLite back to a numpy vector."""
        return np.frombuffer(blob, dtype=dtype)


# ──────────────────────────────────────────────
# VectorStore — in-memory + disk persistence
# ──────────────────────────────────────────────

class VectorStore:
    """Simple vector store using numpy arrays and cosine similarity.

    Persists vectors to disk as .npz files for cross-session reuse.
    No external database dependency.
    """

    def __init__(self, output_dir: Path) -> None:
        self._persist_dir = output_dir / "vector_store"
        self._ids: list[str] = []
        self._vectors: list[np.ndarray] = []
        self._metadata: list[dict] = []
        self._documents: list[str] = []
        self._id_set: set[str] = set()

    def open(self) -> None:
        """Load persisted vectors from disk if they exist."""
        self._persist_dir.mkdir(parents=True, exist_ok=True)
        index_path = self._persist_dir / "index.json"
        vectors_path = self._persist_dir / "vectors.npy"

        if index_path.exists() and vectors_path.exists():
            try:
                with open(index_path, "r", encoding="utf-8") as f:
                    index_data = json.load(f)
                self._ids = index_data.get("ids", [])
                self._metadata = index_data.get("metadata", [])
                self._documents = index_data.get("documents", [])
                self._id_set = set(self._ids)

                vectors_array = np.load(vectors_path)
                self._vectors = [vectors_array[i] for i in range(len(vectors_array))]

                logger.info(
                    "VectorStore loaded %d existing vectors from disk",
                    len(self._ids),
                )
            except Exception as exc:
                logger.warning("Failed to load vector store: %s — starting fresh", exc)
                self._ids = []
                self._vectors = []
                self._metadata = []
                self._documents = []
                self._id_set = set()
        else:
            logger.info("VectorStore initialized (empty)")

    def save(self) -> None:
        """Persist current vectors to disk."""
        try:
            self._persist_dir.mkdir(parents=True, exist_ok=True)
            index_path = self._persist_dir / "index.json"
            vectors_path = self._persist_dir / "vectors.npy"

            index_data = {
                "ids": self._ids,
                "metadata": self._metadata,
                "documents": self._documents,
            }
            with open(index_path, "w", encoding="utf-8") as f:
                json.dump(index_data, f)

            if self._vectors:
                np.save(vectors_path, np.stack(self._vectors))
            else:
                np.save(vectors_path, np.array([]))

            logger.debug("VectorStore saved %d vectors to disk", len(self._ids))
        except Exception as exc:
            logger.error("Failed to save vector store: %s", exc)

    def add(
        self,
        url_hash: str,
        vector: np.ndarray,
        metadata: Optional[dict] = None,
        document: str = "",
    ) -> None:
        """Add a single embedding. Skips if url_hash already exists."""
        if url_hash in self._id_set:
            logger.debug("VectorStore: %s already stored, skipping", url_hash[:12])
            return

        self._ids.append(url_hash)
        self._vectors.append(vector)
        self._metadata.append(metadata or {})
        self._documents.append(document[:1000])
        self._id_set.add(url_hash)

        # Auto-save every 50 vectors
        if len(self._ids) % 50 == 0:
            self.save()

    def query_similar(
        self,
        vector: np.ndarray,
        n_results: int = 5,
        exclude_id: Optional[str] = None,
    ) -> list[dict]:
        """Find the most similar existing embeddings using cosine similarity.

        Returns list of dicts with keys: id, similarity, metadata.
        """
        if not self._vectors:
            return []

        # Stack all vectors into a matrix
        matrix = np.stack(self._vectors)
        query = vector.reshape(1, -1)

        # Compute cosine similarities
        similarities = cosine_similarity(query, matrix)[0]

        # Get top-N indices
        indices = np.argsort(similarities)[::-1]

        matches = []
        for idx in indices:
            doc_id = self._ids[idx]
            if exclude_id and doc_id == exclude_id:
                continue
            matches.append({
                "id": doc_id,
                "similarity": round(float(similarities[idx]), 4),
                "metadata": self._metadata[idx],
            })
            if len(matches) >= n_results:
                break

        return matches

    def count(self) -> int:
        return len(self._ids)

    def close(self) -> None:
        """Save and release resources."""
        self.save()
        logger.info("VectorStore closed (%d vectors)", len(self._ids))


# ──────────────────────────────────────────────
# SemanticDedup — near-duplicate detection
# ──────────────────────────────────────────────

class SemanticDedup:
    """Detects semantically duplicate pages using embedding similarity.

    A page is considered a duplicate if its cosine similarity to any
    existing page exceeds the threshold (default 0.85).
    """

    def __init__(
        self,
        store: VectorStore,
        threshold: float = SIMILARITY_THRESHOLD,
    ) -> None:
        self._store = store
        self._threshold = threshold

    def check(self, url_hash: str, vector: np.ndarray) -> DedupResult:
        """Check if a page is a semantic duplicate of anything already stored.

        Does NOT add the vector — caller decides whether to add.
        """
        matches = self._store.query_similar(
            vector, n_results=3, exclude_id=url_hash
        )

        for match in matches:
            if match["similarity"] >= self._threshold:
                logger.info(
                    "Semantic duplicate detected: %s ↔ %s (sim=%.3f)",
                    url_hash[:12], match["id"][:12], match["similarity"],
                )
                return DedupResult(
                    is_duplicate=True,
                    duplicate_of=match["id"],
                    similarity=match["similarity"],
                )

        return DedupResult(is_duplicate=False)


# ──────────────────────────────────────────────
# Facade: Embedder (ties it all together)
# ──────────────────────────────────────────────

class Embedder:
    """High-level interface combining embedding, storage, and dedup.

    Usage:
        embedder = Embedder(output_dir=Path("./output"))
        embedder.open()
        result = embedder.process("some_hash", "page text here...")
        if result.dedup.is_duplicate:
            print("Duplicate!")
        embedder.close()
    """

    def __init__(
        self,
        output_dir: Path,
        model_name: str = DEFAULT_MODEL_NAME,
        similarity_threshold: float = SIMILARITY_THRESHOLD,
    ) -> None:
        self._engine = EmbeddingEngine(model_name)
        self._store = VectorStore(output_dir)
        self._dedup = SemanticDedup(self._store, similarity_threshold)

    def open(self) -> None:
        self._store.open()

    def process(
        self,
        url_hash_val: str,
        text: str,
        metadata: Optional[dict] = None,
    ) -> EmbeddingResult:
        """Embed text, check for duplicates, and store vector.

        Returns EmbeddingResult with the vector, serialized bytes, and dedup info.
        If the page is a duplicate, it is NOT added to the store.
        """
        # Generate embedding
        vector = self._engine.encode(text)
        serialized = self._engine.serialize(vector)

        # Check for duplicates
        dedup_result = self._dedup.check(url_hash_val, vector)

        # Only store non-duplicates
        if not dedup_result.is_duplicate:
            self._store.add(
                url_hash=url_hash_val,
                vector=vector,
                metadata=metadata or {},
                document=text[:500],
            )

        return EmbeddingResult(
            url_hash=url_hash_val,
            vector=vector,
            serialized=serialized,
            dedup=dedup_result,
        )

    def get_similar_pages(
        self, text: str, n_results: int = 5
    ) -> list[dict]:
        """Find pages similar to the given text (utility for post-crawl queries)."""
        vector = self._engine.encode(text)
        return self._store.query_similar(vector, n_results=n_results)

    @property
    def vector_count(self) -> int:
        return self._store.count()

    def close(self) -> None:
        self._store.close()
