"""
embeddings.py — Transformer Embedding Engine.

Architecture position:
    structured dict  →  [embeddings.py]  →  numpy arrays  →  vectordb.py

WHY TRANSFORMER EMBEDDINGS BEAT KEYWORD MATCHING
─────────────────────────────────────────────────
Keyword matching (TF-IDF, BM25) is bag-of-words: it treats "Python developer"
and "software engineer using Python" as overlapping only on the literal token
"Python". It cannot understand that:

  "built classification pipeline"  ≈  "developed ML models for categorisation"

Sentence Transformers (SBERT) encode sentences into a fixed-size dense vector
in semantic space. Semantically similar sentences end up geometrically CLOSE
even with zero lexical overlap. This is critical for resume matching because:

  1. Candidates write the same skill in dozens of ways.
  2. Job descriptions use formal language; resumes use informal / abbreviated.
  3. Domain synonyms ("LLM" ↔ "foundation model") must be recognised.

MODEL CHOICE: all-MiniLM-L6-v2
  - 22M parameters, 384-dim embeddings
  - Inference: ~14ms per sentence on CPU (fast enough for real-time UI)
  - MTEB benchmark: competitive with models 5× its size for semantic similarity
  - License: Apache 2.0 (safe for commercial use)
  - HuggingFace model card: https://hf.co/sentence-transformers/all-MiniLM-L6-v2

For a research upgrade use: all-mpnet-base-v2 (768-dim, higher quality, slower).
"""

from __future__ import annotations

import numpy as np
from functools import lru_cache
from typing import Union

# ── Lazy import with informative error ──────────────────────────────────────
try:
    from sentence_transformers import SentenceTransformer
    ST_AVAILABLE = True
except ImportError:
    ST_AVAILABLE = False


# ---------------------------------------------------------------------------- #
#  CONSTANTS
# ---------------------------------------------------------------------------- #

DEFAULT_MODEL   = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM   = 384   # dimensionality for all-MiniLM-L6-v2
BATCH_SIZE      = 64    # optimal for CPU inference
NORMALIZE       = True  # L2-normalise → cosine sim becomes dot product


# ============================================================================ #
#  MODEL SINGLETON
#  We use a module-level singleton so the 80MB model is loaded once per process.
#  @lru_cache on a function that receives no args achieves the same effect.
# ============================================================================ #

_model_cache: dict[str, "SentenceTransformer"] = {}


def get_model(model_name: str = DEFAULT_MODEL) -> "SentenceTransformer":
    """
    Return a cached SentenceTransformer instance.

    First call triggers model download (~80MB, one-time). Subsequent calls
    return the in-memory instance immediately.
    """
    if not ST_AVAILABLE:
        raise ImportError(
            "sentence-transformers is not installed.\n"
            "Run: pip install sentence-transformers"
        )
    if model_name not in _model_cache:
        _model_cache[model_name] = SentenceTransformer(model_name)
    return _model_cache[model_name]


# ============================================================================ #
#  CORE EMBEDDING FUNCTIONS
# ============================================================================ #

def embed_text(
    text: str,
    model_name: str = DEFAULT_MODEL,
    normalize: bool = NORMALIZE,
) -> np.ndarray:
    """
    Embed a single string into a dense vector.

    Args:
        text:        Input string (resume text, JD paragraph, skill label, etc.)
        model_name:  HuggingFace model identifier.
        normalize:   If True, L2-normalise the output vector so that
                     cosine similarity = dot product (faster at retrieval time).

    Returns:
        numpy array of shape (embedding_dim,)  e.g. (384,) for MiniLM

    Example:
        >>> vec = embed_text("Python data science machine learning")
        >>> vec.shape
        (384,)
    """
    model = get_model(model_name)
    embedding = model.encode(
        text,
        normalize_embeddings=normalize,
        show_progress_bar=False,
    )
    return np.array(embedding, dtype=np.float32)


def embed_batch(
    texts: list[str],
    model_name: str = DEFAULT_MODEL,
    normalize: bool = NORMALIZE,
    batch_size: int = BATCH_SIZE,
) -> np.ndarray:
    """
    Embed a list of strings efficiently using batch inference.

    Batching is critical for performance: encoding 50 skills one-by-one is
    ~50x slower than encoding them as a single batch due to CUDA/CPU overhead.

    Args:
        texts:      List of strings to embed.
        model_name: HuggingFace model identifier.
        normalize:  L2-normalise embeddings.
        batch_size: Number of sentences per inference batch.

    Returns:
        numpy array of shape (len(texts), embedding_dim)
    """
    model = get_model(model_name)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=normalize,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return embeddings.astype(np.float32)


# ---------------------------------------------------------------------------- #

def embed_resume(parsed_resume: dict, model_name: str = DEFAULT_MODEL) -> dict[str, np.ndarray]:
    """
    Generate embeddings for each section of a parsed resume.

    Having per-section embeddings lets the RAG retriever fetch the MOST
    RELEVANT section for a given job requirement query, rather than stuffing
    the entire resume into the context window.

    Args:
        parsed_resume: Output from parser.parse_resume()
        model_name:    Model to use.

    Returns:
        dict mapping section_name → embedding vector
        Also includes:
          "full"  → embedding of the entire resume text
          "skills_section" → embedding of skills section (higher weight in retrieval)
    """
    embeddings: dict[str, np.ndarray] = {}

    sections = parsed_resume.get("sections", {})

    # Embed individual sections
    for section_name, section_text in sections.items():
        if section_text.strip():
            embeddings[f"section_{section_name}"] = embed_text(section_text, model_name)

    # Full document embedding (for global similarity score)
    full_text = parsed_resume.get("raw_text", "")
    if full_text:
        embeddings["full"] = embed_text(full_text, model_name)

    # Skills section gets a dedicated high-priority slot
    skills_text = sections.get("skills", "")
    if skills_text:
        embeddings["skills_section"] = embed_text(skills_text, model_name)

    return embeddings


def embed_job_description(jd_text: str, model_name: str = DEFAULT_MODEL) -> dict[str, np.ndarray]:
    """
    Generate embeddings for the job description.

    We split the JD into logical chunks (requirements, responsibilities, about)
    for finer-grained retrieval. If the JD is short (< 200 words), we skip
    chunking and embed it whole.

    Args:
        jd_text:    Raw job description text.
        model_name: Model to use.

    Returns:
        dict:
          "full"            → embedding of entire JD
          "requirements"    → embedding of requirements section if found
          "responsibilities"→ embedding of responsibilities section if found
    """
    embeddings: dict[str, np.ndarray] = {}

    jd_clean = jd_text.strip()
    embeddings["full"] = embed_text(jd_clean, model_name)

    # Simple section split on common JD headers
    chunks = _split_jd_sections(jd_clean)
    for chunk_name, chunk_text in chunks.items():
        if chunk_text:
            embeddings[chunk_name] = embed_text(chunk_text, model_name)

    return embeddings


def embed_skills_list(skills: list[str], model_name: str = DEFAULT_MODEL) -> np.ndarray:
    """
    Embed a list of skill labels in a single batch call.

    Used by the semantic skill matcher to build the skill index once,
    then query it with resume/JD embeddings for nearest-neighbour lookup.

    Args:
        skills:     List of canonical skill names from skills.SKILLS_TAXONOMY
        model_name: Model to use.

    Returns:
        numpy array of shape (len(skills), embedding_dim)
    """
    return embed_batch(skills, model_name)


# ============================================================================ #
#  SIMILARITY UTILITIES
# ============================================================================ #

def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Compute cosine similarity between two vectors.

    If both vectors are L2-normalised (NORMALIZE=True), this reduces to
    a simple dot product, which is O(d) and very fast.

    Returns:
        float in [-1.0, 1.0].  For semantic embeddings, typically [0.0, 1.0].
    """
    a = vec_a / (np.linalg.norm(vec_a) + 1e-10)
    b = vec_b / (np.linalg.norm(vec_b) + 1e-10)
    return float(np.dot(a, b))


def compute_match_score(
    resume_embedding: np.ndarray,
    jd_embedding: np.ndarray,
) -> float:
    """
    Compute a semantic match score between resume and job description.

    We use the full-document embeddings for a holistic score, then scale
    from [-1,1] cosine range into a [0,100] percentage that is recruiter-friendly.

    Scaling formula:
        score_pct = (cosine + 1) / 2 * 100

    In practice, unrelated documents score ~0.3–0.4 cosine, well-matched
    ones score ~0.7–0.9, so the output range feels natural.
    """
    raw = cosine_similarity(resume_embedding, jd_embedding)
    return round(((raw + 1) / 2) * 100, 1)


# ============================================================================ #
#  INTERNAL HELPERS
# ============================================================================ #

_JD_SECTION_KEYWORDS = {
    "requirements": ["requirements", "qualifications", "must have", "what you need",
                     "skills required", "required skills"],
    "responsibilities": ["responsibilities", "what you will do", "duties",
                         "your role", "day to day", "key responsibilities"],
    "about": ["about us", "who we are", "company overview", "about the team"],
}


def _split_jd_sections(jd_text: str) -> dict[str, str]:
    """Split job description into semantic sections by keyword scanning."""
    lines      = jd_text.split('\n')
    sections   = {}
    current    = "other"
    buffers: dict[str, list[str]] = {k: [] for k in _JD_SECTION_KEYWORDS}
    buffers["other"] = []

    for line in lines:
        line_lower = line.lower().strip()
        matched    = False
        for section, keywords in _JD_SECTION_KEYWORDS.items():
            if any(kw in line_lower for kw in keywords):
                current = section
                matched = True
                break
        if not matched:
            buffers.setdefault(current, []).append(line)

    return {k: '\n'.join(v).strip() for k, v in buffers.items() if v}
