"""
scorer.py — Multi-Dimensional Resume Scoring Engine.

Architecture position:
    RetrievalResult  →  [scorer.py]  →  ScoreReport  →  app.py dashboard

The scorer aggregates signals from multiple components into a final,
explainable match score that recruiter and candidate can both understand.

SCORING DIMENSIONS:
  1. Semantic similarity     (30%) — overall embedding distance, resume vs JD
  2. Skill coverage          (40%) — fraction of JD skills found in resume
  3. Must-have skill coverage(20%) — role-specific critical skills
  4. Section completeness    (10%) — is the resume structurally complete?

The weighted sum is intentionally transparent — no black-box neural scorer —
so candidates can act on each dimension independently.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from embeddings import compute_match_score
from skills import get_role_skills, available_roles
from retriever import RetrievalResult


# ============================================================================ #
#  DATA STRUCTURES
# ============================================================================ #

@dataclass
class DimensionScore:
    name:        str
    score:       float      # 0–100
    weight:      float      # contribution weight
    explanation: str

@dataclass
class ScoreReport:
    """Full scoring report displayed on the Streamlit dashboard."""
    overall_score:        float                 # weighted 0–100
    grade:                str                   # A+, A, B, C, D, F
    dimensions:           list[DimensionScore]
    matched_skills:       list[str]
    missing_skills:       list[str]
    extra_skills:         list[str]
    skill_match_pct:      float
    recommendations:      list[str]             # quick wins (pre-RAG)
    resume_name:          str  = ""
    target_role:          str  = ""
    ats_keywords_missing: list[str] = field(default_factory=list)


# ============================================================================ #
#  SCORER
# ============================================================================ #

class ResumeScorer:
    """
    Computes a transparent, multi-dimensional resume match score.

    Instantiate once, call .score() for each resume-JD pair.
    """

    # Weight distribution — must sum to 1.0
    WEIGHTS = {
        "semantic_similarity":  0.30,
        "skill_coverage":       0.40,
        "must_have_coverage":   0.20,
        "section_completeness": 0.10,
    }

    # Minimum expected resume sections for completeness score
    REQUIRED_SECTIONS  = {"education", "experience", "skills", "projects"}
    OPTIONAL_SECTIONS  = {"summary", "certifications", "awards", "publications"}

    def score(
        self,
        parsed_resume:     dict,
        jd_text:           str,
        retrieval_result:  RetrievalResult,
        resume_embedding:  np.ndarray,
        jd_embedding:      np.ndarray,
        target_role:       Optional[str] = None,
    ) -> ScoreReport:
        """
        Compute the full score report.

        Args:
            parsed_resume:    Output from parser.parse_resume()
            jd_text:          Raw job description
            retrieval_result: Output from retriever.ResumeRetriever.retrieve()
            resume_embedding: Full-document resume embedding
            jd_embedding:     Full-document JD embedding
            target_role:      Optional role for must-have skill weighting

        Returns:
            ScoreReport with all scoring dimensions and recommendations.
        """
        dimensions: list[DimensionScore] = []

        # ── Dimension 1: Semantic Similarity ──────────────────────────────
        semantic_raw = compute_match_score(resume_embedding, jd_embedding)
        # compute_match_score returns [0,100]; use directly
        dim1 = DimensionScore(
            name="Semantic Similarity",
            score=semantic_raw,
            weight=self.WEIGHTS["semantic_similarity"],
            explanation=(
                f"Your resume's overall language and focus are "
                f"{'well-aligned' if semantic_raw >= 65 else 'partially aligned'} "
                f"with the job description. "
                f"Score: {semantic_raw:.1f}/100"
            ),
        )
        dimensions.append(dim1)

        # ── Dimension 2: Skill Coverage ────────────────────────────────────
        skill_pct  = retrieval_result.skill_match_pct
        dim2 = DimensionScore(
            name="Skill Coverage",
            score=skill_pct,
            weight=self.WEIGHTS["skill_coverage"],
            explanation=(
                f"Your resume covers {skill_pct:.0f}% of the skills "
                f"mentioned in the job description "
                f"({len(retrieval_result.matched_skills)} matched, "
                f"{len(retrieval_result.missing_skills)} missing)."
            ),
        )
        dimensions.append(dim2)

        # ── Dimension 3: Must-Have Skill Coverage ──────────────────────────
        must_have_score = self._score_must_have(
            retrieval_result.matched_skills,
            target_role,
        )
        dim3 = DimensionScore(
            name="Role-Critical Skills",
            score=must_have_score,
            weight=self.WEIGHTS["must_have_coverage"],
            explanation=(
                f"Coverage of must-have skills for "
                f"'{target_role or 'the target role'}': "
                f"{must_have_score:.0f}/100"
            ),
        )
        dimensions.append(dim3)

        # ── Dimension 4: Section Completeness ─────────────────────────────
        completeness_score = self._score_completeness(parsed_resume)
        dim4 = DimensionScore(
            name="Resume Completeness",
            score=completeness_score,
            weight=self.WEIGHTS["section_completeness"],
            explanation=self._completeness_explanation(parsed_resume),
        )
        dimensions.append(dim4)

        # ── Weighted Aggregate ─────────────────────────────────────────────
        overall = sum(d.score * d.weight for d in dimensions)
        overall = min(max(overall, 0.0), 100.0)  # clamp to [0, 100]

        # ── Quick-Win Recommendations ──────────────────────────────────────
        recs = self._generate_quick_recs(retrieval_result, parsed_resume, target_role)

        # ── ATS Missing Keywords ───────────────────────────────────────────
        ats_missing = self._ats_keyword_gaps(jd_text, parsed_resume.get("raw_text", ""))

        return ScoreReport(
            overall_score=round(overall, 1),
            grade=self._to_grade(overall),
            dimensions=dimensions,
            matched_skills=[m.skill for m in retrieval_result.matched_skills],
            missing_skills=retrieval_result.missing_skills,
            extra_skills=retrieval_result.extra_skills[:8],
            skill_match_pct=skill_pct,
            recommendations=recs,
            resume_name=parsed_resume.get("name", ""),
            target_role=target_role or "",
            ats_keywords_missing=ats_missing[:10],
        )

    # ── Scoring Helpers ────────────────────────────────────────────────────

    def _score_must_have(
        self,
        matched: list,
        role: Optional[str],
    ) -> float:
        """Score coverage of role-specific must-have skills."""
        if not role or role not in available_roles():
            return 75.0  # neutral if no role selected

        must_have = get_role_skills(role)["must_have"]
        if not must_have:
            return 75.0

        matched_names = {m.skill.lower() for m in matched}
        covered = sum(1 for s in must_have if s.lower() in matched_names)
        return round(covered / len(must_have) * 100, 1)

    def _score_completeness(self, parsed_resume: dict) -> float:
        """Score structural completeness of the resume."""
        sections_present = set(parsed_resume.get("sections", {}).keys())
        required_present = self.REQUIRED_SECTIONS & sections_present
        optional_present = self.OPTIONAL_SECTIONS & sections_present

        required_score = len(required_present) / len(self.REQUIRED_SECTIONS) * 80
        optional_score = min(len(optional_present) / 2, 1.0) * 20

        return round(required_score + optional_score, 1)

    def _completeness_explanation(self, parsed_resume: dict) -> str:
        sections_present = set(parsed_resume.get("sections", {}).keys())
        missing = self.REQUIRED_SECTIONS - sections_present
        if not missing:
            return "Resume has all key sections (Education, Experience, Skills, Projects)."
        return f"Missing recommended sections: {', '.join(missing).title()}."

    def _generate_quick_recs(
        self,
        retrieval_result: RetrievalResult,
        parsed_resume:    dict,
        target_role:      Optional[str],
    ) -> list[str]:
        """Generate actionable quick-win recommendations before RAG call."""
        recs = []
        missing = retrieval_result.missing_skills

        if missing:
            top3 = missing[:3]
            recs.append(
                f"Add these high-priority missing skills to your resume: "
                f"{', '.join(top3)}."
            )

        sections = set(parsed_resume.get("sections", {}).keys())
        if "summary" not in sections:
            recs.append(
                "Add a 3-line professional summary highlighting your target role, "
                "key skills, and career goal."
            )
        if "projects" not in sections:
            recs.append(
                "Add a Projects section with 2–3 quantified ML/AI projects to "
                "demonstrate hands-on experience."
            )

        if parsed_resume.get("word_count", 0) < 250:
            recs.append(
                "Your resume appears short. Expand project descriptions with "
                "metrics (dataset size, accuracy, etc.)."
            )

        if not parsed_resume.get("github"):
            recs.append(
                "Add your GitHub profile URL — recruiters actively look for "
                "open-source evidence of technical skills."
            )

        if target_role and target_role in available_roles():
            role_must = get_role_skills(target_role)["must_have"]
            matched_names = {m.lower() for m in retrieval_result.matched_skills
                             if isinstance(m, str)}
            role_gaps = [s for s in role_must if s.lower() not in matched_names]
            if role_gaps:
                recs.append(
                    f"For '{target_role}', the following critical skills are "
                    f"missing from your resume: {', '.join(role_gaps[:4])}."
                )

        return recs

    def _ats_keyword_gaps(self, jd_text: str, resume_text: str) -> list[str]:
        """
        Simple ATS check: find important words in JD not appearing in resume.
        This is a lightweight keyword-level complement to semantic matching.
        """
        import re

        # Extract meaningful tokens from JD (3+ chars, not stopwords)
        STOPWORDS = {
            "the", "and", "for", "with", "your", "you", "will", "our",
            "are", "have", "this", "that", "from", "not", "but", "can",
            "all", "has", "its", "they", "than", "then", "when", "who",
            "been", "more", "also", "into", "team", "work", "role"
        }
        jd_tokens   = set(re.findall(r'\b[A-Za-z][A-Za-z\+\#]{2,}\b', jd_text))
        resume_tokens = set(re.findall(r'\b[A-Za-z][A-Za-z\+\#]{2,}\b', resume_text))

        jd_tokens     = {t for t in jd_tokens if t.lower() not in STOPWORDS}
        resume_lower  = {t.lower() for t in resume_tokens}

        missing = [t for t in sorted(jd_tokens)
                   if t.lower() not in resume_lower]

        # Prioritise: longer tokens are more likely to be technical terms
        missing.sort(key=len, reverse=True)
        return missing

    # ── Grade Mapping ──────────────────────────────────────────────────────

    @staticmethod
    def _to_grade(score: float) -> str:
        if score >= 90: return "A+"
        if score >= 80: return "A"
        if score >= 70: return "B"
        if score >= 60: return "C"
        if score >= 50: return "D"
        return "F"
