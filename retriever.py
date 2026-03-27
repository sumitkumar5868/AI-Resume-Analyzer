"""
retriever.py — Semantic Skill Matching & Context Retrieval Engine.

Architecture position:
    vector store + query  →  [retriever.py]  →  ranked results  →  rag_engine.py

This module is the BRIDGE between the vector database and the RAG pipeline.
It answers two critical questions:
  1. Which skills from the job description does the resume cover? (skill matching)
  2. Which resume sections are most relevant to a given requirement? (context retrieval)

SEMANTIC SIMILARITY EXPLAINED:
  When we embed both the resume skills and the JD requirements into the same
  vector space, semantically similar concepts cluster together.

  Example in embedding space:
    embed("PyTorch") ≈ embed("deep learning framework")  [cosine ~0.82]
    embed("Python")  ≈ embed("machine learning")         [cosine ~0.71]
    embed("Docker")  ≈ embed("containerisation")         [cosine ~0.79]

  The retriever exploits this property to detect skill COVERAGE even when
  exact keywords don't match — the key advantage over ATS keyword scanners.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from embeddings import (
    embed_text,
    embed_batch,
    embed_skills_list,
    cosine_similarity,
    DEFAULT_MODEL,
)
from vectordb import FAISSVectorStore, create_vector_store
from skills import SKILLS_TAXONOMY, get_all_skills


# ============================================================================ #
#  DATA STRUCTURES
# ============================================================================ #

@dataclass
class SkillMatch:
    """Represents a matched skill with its similarity score and evidence."""
    skill:      str
    score:      float          # cosine similarity [0, 1]
    matched_by: str            # "resume" or "jd"
    evidence:   str = ""       # the text snippet that triggered this match


@dataclass
class RetrievalResult:
    """Packaged output from the retriever, consumed by the RAG engine."""
    matched_skills:   list[SkillMatch]     # skills present in both resume + JD
    missing_skills:   list[str]            # JD skills not found in resume
    extra_skills:     list[str]            # resume skills not in JD (bonus)
    relevant_sections: list[dict]          # ranked resume sections for context
    skill_match_pct:  float                # percentage of JD skills covered


# ============================================================================ #
#  SKILL INDEX BUILDER
# ============================================================================ #

class SkillIndex:
    """
    Builds and queries a FAISS index of all canonical skills.

    The index is built ONCE (lazily on first call) from the SKILLS_TAXONOMY.
    Subsequent queries against it use ANN search for O(log N) complexity.

    Design choice:
        We index canonical skill NAMES (not synonyms) because:
        1. The LLM in the RAG engine will mention canonical names in its output.
        2. We want deduplicated results.
        Synonyms are handled at the input side via fuzzy matching.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name  = model_name
        self.skill_names = get_all_skills()
        self._store: Optional[FAISSVectorStore] = None

    def build(self) -> None:
        """Embed all canonical skills and add them to the FAISS index."""
        self._store = create_vector_store(backend="faiss", dim=384)
        skill_embeddings = embed_skills_list(self.skill_names, self.model_name)
        self._store.add(
            vectors=skill_embeddings,
            ids=self.skill_names,
            metadata=[{"category": self._get_category(s)} for s in self.skill_names],
        )

    def _get_category(self, skill: str) -> str:
        """Rough category inference from skill name."""
        ml_skills   = {"Machine Learning", "Deep Learning", "PyTorch", "TensorFlow"}
        nlp_skills  = {"Natural Language Processing", "Transformers", "BERT"}
        ops_skills  = {"Docker", "Kubernetes", "MLflow", "CI/CD", "FastAPI"}
        if skill in ml_skills:    return "ML"
        if skill in nlp_skills:   return "NLP"
        if skill in ops_skills:   return "MLOps"
        return "General"

    def query(self, text: str, top_k: int = 10, min_score: float = 0.4) -> list[dict]:
        """
        Find skills semantically similar to the given text.

        Args:
            text:      Query text (a JD requirement, a resume snippet, etc.)
            top_k:     Maximum number of skills to return.
            min_score: Minimum cosine similarity to include a result.

        Returns:
            List of {"id": skill_name, "score": float, ...} dicts.
        """
        if self._store is None:
            self.build()

        query_vec = embed_text(text, self.model_name)
        return self._store.search(query_vec, top_k=top_k, min_score=min_score)

    @property
    def is_built(self) -> bool:
        return self._store is not None and len(self._store) > 0


# ============================================================================ #
#  MAIN RETRIEVER CLASS
# ============================================================================ #

class ResumeRetriever:
    """
    Orchestrates semantic retrieval for the resume analysis pipeline.

    Workflow:
        1. Extract skills mentioned in the resume and the JD.
        2. For each skill found in JD, check if it appears (semantically)
           in the resume → skill coverage.
        3. Flag JD skills absent from resume → missing skills.
        4. Rank resume sections by relevance to each JD requirement → context
           for the RAG LLM.
    """

    MATCH_THRESHOLD  = 0.50   # cosine score above which a skill is "matched"
    SECTION_TOP_K    = 3      # top resume sections to retrieve per JD requirement

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name   = model_name
        self.skill_index  = SkillIndex(model_name)

    # ── Primary API ────────────────────────────────────────────────────────

    def retrieve(
        self,
        parsed_resume:      dict,
        jd_text:            str,
        resume_embeddings:  dict[str, np.ndarray],
        jd_embeddings:      dict[str, np.ndarray],
    ) -> RetrievalResult:
        """
        Full retrieval pipeline.

        Args:
            parsed_resume:     Output of parser.parse_resume()
            jd_text:           Raw job description text
            resume_embeddings: Output of embeddings.embed_resume()
            jd_embeddings:     Output of embeddings.embed_job_description()

        Returns:
            RetrievalResult with all matching data for the RAG engine.
        """
        # Step 1: Extract skill mentions from resume and JD
        resume_skills = self._extract_skills_from_text(
            parsed_resume.get("raw_text", "")
        )
        jd_skills = self._extract_skills_from_text(jd_text)

        # Step 2: Cross-match JD skills against resume
        matched, missing = self._cross_match_skills(resume_skills, jd_skills,
                                                     parsed_resume.get("raw_text", ""))

        # Step 3: Find extra skills (resume has, JD doesn't explicitly mention)
        jd_skill_names = {s.lower() for s in jd_skills}
        extra = [s for s in resume_skills if s.lower() not in jd_skill_names
                 and s not in [m.skill for m in matched]]

        # Step 4: Retrieve most relevant resume sections per JD query
        relevant_sections = self._retrieve_sections(
            jd_text, parsed_resume.get("sections", {}), resume_embeddings
        )

        # Step 5: Compute skill match percentage
        total = len(jd_skills) if jd_skills else 1
        match_pct = round(len(matched) / total * 100, 1)

        return RetrievalResult(
            matched_skills=matched,
            missing_skills=missing,
            extra_skills=extra,
            relevant_sections=relevant_sections,
            skill_match_pct=match_pct,
        )

    # ── Skill Extraction ───────────────────────────────────────────────────

    def _extract_skills_from_text(self, text: str) -> list[str]:
        """
        Extract canonical skills mentioned in a text block using:
          1. Direct substring matching (fast, handles exact mentions)
          2. Synonym expansion (catches informal aliases)

        Returns list of canonical skill names found.
        """
        text_lower = text.lower()
        found: list[str] = []

        for skill, synonyms in SKILLS_TAXONOMY.items():
            # Check canonical name
            if skill.lower() in text_lower:
                found.append(skill)
                continue
            # Check synonyms
            for syn in synonyms:
                if syn.lower() in text_lower:
                    found.append(skill)
                    break

        return list(dict.fromkeys(found))  # deduplicate, preserve order

    # ── Cross-Matching ─────────────────────────────────────────────────────

    def _cross_match_skills(
        self,
        resume_skills: list[str],
        jd_skills:     list[str],
        resume_text:   str,
    ) -> tuple[list[SkillMatch], list[str]]:
        """
        For each JD skill, determine if the resume covers it.

        Strategy:
          1. Exact name match → immediate hit
          2. Semantic similarity of JD skill embedding vs resume section
             embeddings → catches paraphrase coverage
        """
        if not self.skill_index.is_built:
            self.skill_index.build()

        matched: list[SkillMatch] = []
        missing: list[str]        = []

        resume_skill_set = {s.lower() for s in resume_skills}

        for jd_skill in jd_skills:
            # Fast path: exact canonical name present in resume
            if jd_skill.lower() in resume_skill_set:
                matched.append(SkillMatch(
                    skill=jd_skill,
                    score=1.0,
                    matched_by="resume",
                    evidence=f"Directly mentioned in resume",
                ))
                continue

            # Semantic path: embed the JD skill and search resume text
            jd_skill_vec    = embed_text(jd_skill, self.model_name)
            resume_text_vec = embed_text(resume_text[:3000], self.model_name)
            sim             = cosine_similarity(jd_skill_vec, resume_text_vec)

            if sim >= self.MATCH_THRESHOLD:
                matched.append(SkillMatch(
                    skill=jd_skill,
                    score=round(sim, 3),
                    matched_by="semantic",
                    evidence=f"Semantically matched (score: {sim:.2f})",
                ))
            else:
                missing.append(jd_skill)

        return matched, missing

    # ── Section Retrieval ──────────────────────────────────────────────────

    def _retrieve_sections(
        self,
        jd_text:         str,
        sections:        dict[str, str],
        resume_embeddings: dict[str, np.ndarray],
    ) -> list[dict]:
        """
        Rank resume sections by their relevance to the JD.

        This is the context-building step for the RAG pipeline.
        The top-ranked sections are passed as the context window to the LLM
        so it can generate grounded, specific recommendations.

        Returns:
            List of dicts: [{"section": name, "text": text, "score": float}, ...]
            Sorted by descending relevance score.
        """
        if not sections:
            return []

        jd_vec = embed_text(jd_text, self.model_name)

        ranked = []
        for section_name, section_text in sections.items():
            if not section_text.strip():
                continue

            # Use pre-computed embedding if available
            emb_key = f"section_{section_name}"
            if emb_key in resume_embeddings:
                sec_vec = resume_embeddings[emb_key]
            else:
                sec_vec = embed_text(section_text, self.model_name)

            score = cosine_similarity(jd_vec, sec_vec)
            ranked.append({
                "section": section_name,
                "text":    section_text,
                "score":   round(score, 3),
            })

        ranked.sort(key=lambda x: x["score"], reverse=True)
        return ranked[:self.SECTION_TOP_K * 2]  # return more than needed; RAG trims
