"""
vectordb.py — Vector Database Integration Layer.

Architecture position:
    numpy arrays  →  [vectordb.py]  →  indexed store  →  retriever.py

This module provides a unified interface over two vector backends:
  1. FAISS   — Facebook AI Similarity Search (in-process, ultra-fast)
  2. ChromaDB — persistent, metadata-rich, LangChain-compatible

WHEN TO USE WHICH:
  FAISS   → prototype, single-session, no persistence needed, <1M vectors
  ChromaDB → multi-session, needs metadata filtering, LangChain integration

SIMILARITY SEARCH EXPLAINED:
  Naïve approach: compute cosine(query, every stored vector) — O(N·d)
  FAISS approach: builds an Approximate Nearest Neighbour (ANN) index.

  Index types used here:
    IndexFlatIP  → Exact inner-product search (brute-force but SIMD-optimised)
                   Use when N < 10,000 — accurate and still very fast.
    IndexIVFFlat → Inverted-file index. Partitions vectors into Voronoi cells;
                   at query time only searches the nprobe closest cells.
                   Use when N > 100,000 — ~100x faster with ~1% accuracy loss.

  For a resume analyzer the skill vocabulary is small (< 500 items), so
  IndexFlatIP is ideal — exact search, zero index training required.
"""

from __future__ import annotations

import os
import json
import pickle
from pathlib import Path
from typing import Optional

import numpy as np

# ── Optional imports with graceful degradation ──────────────────────────────
try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False

try:
    import chromadb
    from chromadb.config import Settings
    CHROMA_AVAILABLE = True
except ImportError:
    CHROMA_AVAILABLE = False


# ============================================================================ #
#  FAISS VECTOR STORE
# ============================================================================ #

class FAISSVectorStore:
    """
    In-memory vector store backed by FAISS IndexFlatIP.

    Usage:
        store = FAISSVectorStore(dim=384)
        store.add(vectors=skill_embeddings, ids=skill_names)
        results = store.search(query_vector, top_k=5)
    """

    def __init__(self, dim: int = 384, metric: str = "ip"):
        """
        Args:
            dim:    Embedding dimension (384 for all-MiniLM-L6-v2).
            metric: "ip" (inner product / cosine on normalised vecs) or "l2".
        """
        if not FAISS_AVAILABLE:
            raise ImportError("faiss-cpu is not installed. Run: pip install faiss-cpu")

        self.dim    = dim
        self.metric = metric
        self._build_index()
        self._id_map:   list[str]        = []   # position → label/id
        self._metadata: list[dict]       = []   # position → extra info
        self._vectors:  list[np.ndarray] = []   # position → original vector

    def _build_index(self):
        if self.metric == "ip":
            self.index = faiss.IndexFlatIP(self.dim)
        else:
            self.index = faiss.IndexFlatL2(self.dim)

    # ── Write ──────────────────────────────────────────────────────────────

    def add(
        self,
        vectors:  np.ndarray,
        ids:      list[str],
        metadata: Optional[list[dict]] = None,
    ) -> None:
        """
        Add vectors to the index.

        Args:
            vectors:  Shape (N, dim). Must be float32.
            ids:      List of N string labels (skill names, section titles, etc.)
            metadata: Optional list of N dicts with extra info per vector.
        """
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)

        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.index.add(vectors)
        self._id_map.extend(ids)
        self._vectors.extend([vectors[i] for i in range(len(vectors))])
        if metadata:
            self._metadata.extend(metadata)
        else:
            self._metadata.extend([{}] * len(ids))

    def add_single(self, vector: np.ndarray, id_: str, meta: dict = None) -> None:
        """Convenience wrapper for a single vector."""
        self.add(
            vectors=vector.reshape(1, -1),
            ids=[id_],
            metadata=[meta or {}],
        )

    # ── Read ───────────────────────────────────────────────────────────────

    def search(
        self,
        query:   np.ndarray,
        top_k:   int = 5,
        min_score: float = 0.0,
    ) -> list[dict]:
        """
        Retrieve top-k nearest neighbours for a query vector.

        Args:
            query:      1-D embedding of shape (dim,).
            top_k:      Number of results to return.
            min_score:  Filter out results below this similarity threshold.

        Returns:
            List of dicts, sorted by score descending:
            [
              {"id": "PyTorch", "score": 0.87, "metadata": {...}},
              ...
            ]

        HOW FAISS SEARCH WORKS:
            1. Receives the query vector q (shape: [1, dim])
            2. Computes dot(q, v_i) for every stored vector v_i
               (or approximate if using IVF index)
            3. Returns indices and scores of the top-k highest values
            4. We map indices back to human-readable labels via _id_map
        """
        if self.index.ntotal == 0:
            return []

        query = np.ascontiguousarray(
            query.reshape(1, -1), dtype=np.float32
        )

        actual_k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(query, actual_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:           # FAISS sentinel for "not found"
                continue
            if score < min_score:
                continue
            results.append({
                "id":       self._id_map[idx],
                "score":    float(score),
                "metadata": self._metadata[idx],
                "vector":   self._vectors[idx],
            })

        return results

    # ── Persistence ────────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        """Save index and metadata to disk."""
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(p / "index.faiss"))
        with open(p / "meta.pkl", "wb") as f:
            pickle.dump({
                "id_map":   self._id_map,
                "metadata": self._metadata,
                "dim":      self.dim,
                "metric":   self.metric,
            }, f)

    @classmethod
    def load(cls, path: str) -> "FAISSVectorStore":
        """Load a previously saved FAISS store."""
        p = Path(path)
        with open(p / "meta.pkl", "rb") as f:
            meta = pickle.load(f)
        store = cls(dim=meta["dim"], metric=meta["metric"])
        store.index    = faiss.read_index(str(p / "index.faiss"))
        store._id_map  = meta["id_map"]
        store._metadata = meta["metadata"]
        return store

    def __len__(self) -> int:
        return self.index.ntotal

    def __repr__(self) -> str:
        return f"FAISSVectorStore(dim={self.dim}, n_vectors={len(self)})"


# ============================================================================ #
#  CHROMADB VECTOR STORE
# ============================================================================ #

class ChromaVectorStore:
    """
    Persistent vector store backed by ChromaDB.

    ChromaDB persists embeddings to disk automatically and supports:
      - Metadata filtering at query time (e.g. filter by section type)
      - LangChain integration (as_retriever())
      - Multi-session reuse without re-embedding

    Usage:
        store = ChromaVectorStore(collection="skills", persist_dir="./chromadb")
        store.add(vectors=embeds, ids=skill_names, metadatas=[{"category": "ML"}]*N)
        results = store.search(query_vec, top_k=5)
    """

    def __init__(
        self,
        collection:  str = "resume_analyzer",
        persist_dir: str = "./chromadb_store",
    ):
        if not CHROMA_AVAILABLE:
            raise ImportError("chromadb is not installed. Run: pip install chromadb")

        self.collection_name = collection
        self.persist_dir     = persist_dir

        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection,
            metadata={"hnsw:space": "cosine"},  # use cosine distance
        )

    def add(
        self,
        vectors:   np.ndarray,
        ids:       list[str],
        documents: Optional[list[str]] = None,
        metadatas: Optional[list[dict]] = None,
    ) -> None:
        """
        Add embeddings to ChromaDB.

        ChromaDB uses its own distance metric at retrieval time; we pass
        raw float32 embeddings directly.
        """
        embeddings_list = vectors.tolist() if hasattr(vectors, 'tolist') else [
            v.tolist() for v in vectors
        ]
        self.collection.add(
            embeddings=embeddings_list,
            ids=ids,
            documents=documents or ids,
            metadatas=metadatas or [{}] * len(ids),
        )

    def search(
        self,
        query:     np.ndarray,
        top_k:     int = 5,
        where:     Optional[dict] = None,   # metadata filter
    ) -> list[dict]:
        """
        Query ChromaDB for top-k nearest documents.

        Args:
            query:  Query embedding (1-D numpy array).
            top_k:  Number of results.
            where:  Optional ChromaDB `where` filter dict.
                    Example: {"category": {"$eq": "ML"}}

        Returns:
            List of result dicts with keys: id, score, document, metadata.
        """
        query_embedding = query.tolist() if hasattr(query, 'tolist') else list(query)

        kwargs = {
            "query_embeddings": [query_embedding],
            "n_results":        min(top_k, self.collection.count()),
            "include":          ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        if kwargs["n_results"] == 0:
            return []

        results = self.collection.query(**kwargs)

        output = []
        for i, (id_, dist, doc, meta) in enumerate(zip(
            results["ids"][0],
            results["distances"][0],
            results["documents"][0],
            results["metadatas"][0],
        )):
            # ChromaDB returns distance (lower = closer); convert to similarity
            similarity = 1.0 - dist
            output.append({
                "id":       id_,
                "score":    round(similarity, 4),
                "document": doc,
                "metadata": meta,
            })

        return output

    def reset(self) -> None:
        """Clear all vectors from the collection."""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def __len__(self) -> int:
        return self.collection.count()

    def __repr__(self) -> str:
        return (f"ChromaVectorStore(collection='{self.collection_name}', "
                f"n_vectors={len(self)})")


# ============================================================================ #
#  FACTORY FUNCTION
# ============================================================================ #

def create_vector_store(
    backend:     str = "faiss",
    dim:         int = 384,
    persist_dir: str = "./vector_store",
    collection:  str = "resume_analyzer",
) -> FAISSVectorStore | ChromaVectorStore:
    """
    Factory that creates the appropriate vector store backend.

    Args:
        backend:     "faiss" (default, in-memory) or "chroma" (persistent).
        dim:         Embedding dimension. Must match the encoder model.
        persist_dir: Directory for ChromaDB persistence (ignored for FAISS).
        collection:  ChromaDB collection name (ignored for FAISS).

    Returns:
        Initialised FAISSVectorStore or ChromaVectorStore.
    """
    backend = backend.lower()
    if backend == "faiss":
        return FAISSVectorStore(dim=dim)
    elif backend in ("chroma", "chromadb"):
        return ChromaVectorStore(
            collection=collection,
            persist_dir=persist_dir,
        )
    else:
        raise ValueError(f"Unknown backend: '{backend}'. Choose 'faiss' or 'chroma'.")
