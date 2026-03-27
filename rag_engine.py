"""
rag_engine.py — Retrieval-Augmented Generation Pipeline.

Architecture position:
    RetrievalResult + ScoreReport  →  [rag_engine.py]  →  LLM suggestions

RAG EXPLAINED FOR BEGINNERS:
  Standard LLM (GPT, Gemini) problem: hallucinations.
  If you ask "How can I improve this resume?" without context, the LLM invents
  generic advice that doesn't reference the ACTUAL resume or ACTUAL job.

  RAG solution:
    Step 1 — RETRIEVE: fetch the most relevant resume sections and JD requirements
             from the vector store (already done in retriever.py).
    Step 2 — AUGMENT: inject retrieved text into the LLM's prompt as context.
    Step 3 — GENERATE: LLM produces advice grounded in real document content,
             not hallucinated examples.

  This is the same technique used by:
    - ChatGPT's web browsing mode
    - Perplexity AI
    - GitHub Copilot (code context injection)
    - Enterprise chatbots over private knowledge bases

CONTEXT WINDOW STRATEGY:
  We have limited context window space (8K–128K tokens depending on model).
  We prioritise:
    1. Missing skills (most actionable signal)
    2. Top 2 relevant resume sections (grounding)
    3. JD requirements snippet (what the employer wants)
    4. Basic candidate info (personalisation)
"""

from __future__ import annotations

import os
import json
import textwrap
from typing import Optional

from retriever import RetrievalResult
from scorer import ScoreReport

# ── LLM Client Imports ───────────────────────────────────────────────────────
try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False


# ============================================================================ #
#  PROMPT TEMPLATES
#  We use f-string templates rather than LangChain PromptTemplate to keep
#  the dependency footprint minimal. LangChain integration is listed as a
#  research-level upgrade.
# ============================================================================ #

SYSTEM_PROMPT = """You are an expert AI career coach and technical recruiter specialising in 
Data Science, Machine Learning, NLP, and AI engineering roles. 

Your job is to provide SPECIFIC, ACTIONABLE resume improvement advice grounded 
in the candidate's ACTUAL resume content and the ACTUAL job description provided.

Rules:
- NEVER give generic advice like "improve your summary" without specifics.
- ALWAYS reference concrete skills, tools, or projects from the context.
- Format your output as valid JSON matching the schema provided.
- Prioritise advice that has the highest impact on ATS screening and recruiter review.
- Assume the candidate is a student or early-career professional.
"""

IMPROVEMENT_PROMPT_TEMPLATE = """
## CONTEXT: CANDIDATE PROFILE
Name: {candidate_name}
Target Role: {target_role}
Overall Match Score: {overall_score}/100 (Grade: {grade})
Resume Word Count: {word_count}

## CONTEXT: JOB DESCRIPTION (Key Requirements)
{jd_snippet}

## CONTEXT: RESUME SECTIONS (Most Relevant)
{resume_context}

## CONTEXT: SKILL GAP ANALYSIS
Skills you HAVE that match the JD: {matched_skills}
Skills MISSING from your resume (in JD): {missing_skills}
Additional skills you have (bonus): {extra_skills}

## TASK
Based ONLY on the above context, generate a structured improvement report.

Return ONLY valid JSON in this exact schema — no markdown, no preamble:
{{
  "executive_summary": "2-3 sentence overall assessment mentioning the score and top priorities",
  "resume_improvements": [
    {{
      "section": "section name (e.g. Experience, Projects, Skills, Summary)",
      "issue": "specific problem identified",
      "fix": "specific actionable fix with example wording",
      "priority": "HIGH | MEDIUM | LOW"
    }}
  ],
  "skill_additions": [
    {{
      "skill": "skill name",
      "reason": "why this skill is critical for the target role",
      "how_to_demonstrate": "suggest a project or certification that demonstrates this skill",
      "resources": ["resource 1", "resource 2"]
    }}
  ],
  "project_suggestions": [
    {{
      "title": "project title",
      "description": "2-sentence description",
      "skills_demonstrated": ["skill1", "skill2"],
      "impact": "why this project will impress recruiters for this role"
    }}
  ],
  "bullet_rewrites": [
    {{
      "original": "example weak bullet from resume (or constructed from context)",
      "improved": "ATS-optimised rewrite with action verb + metric + technology",
      "reasoning": "what makes the improved version better"
    }}
  ],
  "keyword_additions": ["keyword1", "keyword2"],
  "certification_recommendations": [
    {{
      "name": "certification name",
      "provider": "provider",
      "relevance": "why this certification matters for the target role"
    }}
  ],
  "one_week_action_plan": [
    "Day 1-2: ...",
    "Day 3-4: ...",
    "Day 5-7: ..."
  ]
}}
"""


# ============================================================================ #
#  RAG ENGINE
# ============================================================================ #

class RAGEngine:
    """
    Orchestrates the Retrieve → Augment → Generate pipeline.

    Supports multiple LLM backends:
      - OpenAI (GPT-4o, GPT-3.5-turbo)
      - Google Gemini (gemini-1.5-flash, gemini-1.5-pro)
      - Mock (for testing without API keys)
    """

    MAX_CONTEXT_CHARS  = 4000   # max chars for resume context
    MAX_JD_CHARS       = 2000   # max chars for JD snippet

    def __init__(
        self,
        provider:   str = "openai",          # "openai" | "gemini" | "mock"
        model:      str = "gpt-4o-mini",
        api_key:    Optional[str] = None,
        temperature: float = 0.3,            # low temp → more deterministic, factual
    ):
        self.provider    = provider.lower()
        self.model       = model
        self.temperature = temperature
        self.api_key     = api_key or os.getenv(
            "OPENAI_API_KEY" if "openai" in provider else "GEMINI_API_KEY", ""
        )
        self._setup_client()

    def _setup_client(self):
        """Initialise the LLM client based on provider."""
        if self.provider == "openai":
            if not OPENAI_AVAILABLE:
                raise ImportError("openai not installed. Run: pip install openai")
            self._client = openai.OpenAI(api_key=self.api_key)

        elif self.provider == "gemini":
            if not GEMINI_AVAILABLE:
                raise ImportError(
                    "google-generativeai not installed. "
                    "Run: pip install google-generativeai"
                )
            genai.configure(api_key=self.api_key)
            self._client = genai.GenerativeModel(self.model)

        elif self.provider == "mock":
            self._client = None  # returns hardcoded demo output
        else:
            raise ValueError(f"Unknown provider: '{self.provider}'")

    # ── Primary API ────────────────────────────────────────────────────────

    def generate_improvements(
        self,
        parsed_resume:    dict,
        jd_text:          str,
        retrieval_result: RetrievalResult,
        score_report:     ScoreReport,
    ) -> dict:
        """
        Full RAG pipeline: build context → format prompt → call LLM → parse response.

        Args:
            parsed_resume:    Output from parser.parse_resume()
            jd_text:          Raw job description
            retrieval_result: Output from retriever.ResumeRetriever.retrieve()
            score_report:     Output from scorer.ResumeScorer.score()

        Returns:
            Parsed dict matching the JSON schema in IMPROVEMENT_PROMPT_TEMPLATE.
        """
        # ── RETRIEVE: build grounded context ──────────────────────────────
        resume_context = self._build_resume_context(retrieval_result)
        jd_snippet     = jd_text[:self.MAX_JD_CHARS] + (
            "..." if len(jd_text) > self.MAX_JD_CHARS else ""
        )

        # ── AUGMENT: fill prompt template ─────────────────────────────────
        prompt = IMPROVEMENT_PROMPT_TEMPLATE.format(
            candidate_name=parsed_resume.get("name", "Candidate"),
            target_role=score_report.target_role or "AI/ML",
            overall_score=score_report.overall_score,
            grade=score_report.grade,
            word_count=parsed_resume.get("word_count", "unknown"),
            jd_snippet=jd_snippet,
            resume_context=resume_context,
            matched_skills=", ".join(score_report.matched_skills[:15]) or "none detected",
            missing_skills=", ".join(score_report.missing_skills[:10]) or "none",
            extra_skills=", ".join(score_report.extra_skills[:8]) or "none",
        )

        # ── GENERATE: call LLM ────────────────────────────────────────────
        raw_response = self._call_llm(prompt)

        # ── PARSE: extract JSON ───────────────────────────────────────────
        return self._parse_response(raw_response)

    # ── LLM Backends ───────────────────────────────────────────────────────

    def _call_llm(self, user_prompt: str) -> str:
        """Route to correct LLM backend and return raw text response."""
        if self.provider == "mock":
            return self._mock_response()

        elif self.provider == "openai":
            response = self._client.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                response_format={"type": "json_object"},  # force JSON mode
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": user_prompt},
                ],
            )
            return response.choices[0].message.content

        elif self.provider == "gemini":
            full_prompt = f"{SYSTEM_PROMPT}\n\n{user_prompt}"
            response    = self._client.generate_content(
                full_prompt,
                generation_config=genai.GenerationConfig(
                    temperature=self.temperature,
                    response_mime_type="application/json",
                ),
            )
            return response.text

    def _parse_response(self, raw: str) -> dict:
        """Parse LLM JSON output with error recovery."""
        # Strip markdown code fences if present
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            lines   = cleaned.split('\n')
            cleaned = '\n'.join(lines[1:-1] if lines[-1] == '```' else lines[1:])

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            # Return a minimal fallback so the UI doesn't crash
            return {
                "executive_summary": raw[:500],
                "resume_improvements": [],
                "skill_additions": [],
                "project_suggestions": [],
                "bullet_rewrites": [],
                "keyword_additions": [],
                "certification_recommendations": [],
                "one_week_action_plan": ["Review and manually apply suggestions above."],
                "_parse_error": True,
            }

    # ── Context Builder ────────────────────────────────────────────────────

    def _build_resume_context(self, retrieval_result: RetrievalResult) -> str:
        """
        Build the resume context string for the prompt.

        We take the top-ranked resume sections (from retriever.py) and
        truncate to fit the context budget. Most relevant sections come first.
        """
        parts = []
        chars_used = 0

        for section in retrieval_result.relevant_sections:
            header  = f"\n[{section['section'].upper()}] (relevance: {section['score']:.2f})\n"
            content = section['text']

            remaining = self.MAX_CONTEXT_CHARS - chars_used
            if remaining <= 0:
                break

            snippet    = content[:remaining]
            entry      = header + snippet
            parts.append(entry)
            chars_used += len(entry)

        return '\n'.join(parts) or "No resume sections could be retrieved."

    # ── Mock Response ──────────────────────────────────────────────────────

    def _mock_response(self) -> str:
        """Return demo output when no API key is provided."""
        mock = {
            "executive_summary": (
                "Your resume shows strong foundational skills but has a 72/100 match score. "
                "The primary gaps are in MLOps tools (Docker, MLflow) and large-scale "
                "deployment experience. Addressing these will significantly boost your "
                "competitiveness for AI/ML internships."
            ),
            "resume_improvements": [
                {
                    "section": "Projects",
                    "issue": "Project descriptions lack quantitative metrics",
                    "fix": "Add dataset size, model accuracy, and inference speed. "
                           "E.g., 'Trained BERT classifier on 50K samples, achieving 94.2% F1'",
                    "priority": "HIGH"
                },
                {
                    "section": "Skills",
                    "issue": "Skills listed alphabetically, not by relevance to target role",
                    "fix": "Group skills by category: ML Frameworks → Cloud → Tools → Languages. "
                           "Put role-critical skills first.",
                    "priority": "MEDIUM"
                }
            ],
            "skill_additions": [
                {
                    "skill": "Docker",
                    "reason": "Every production ML deployment requires containerisation",
                    "how_to_demonstrate": "Dockerise your existing Streamlit app; "
                                         "push image to Docker Hub",
                    "resources": [
                        "Docker official getting-started tutorial",
                        "Full Stack Deep Learning MLOps module"
                    ]
                },
                {
                    "skill": "MLflow",
                    "reason": "Experiment tracking is a standard MLOps requirement",
                    "how_to_demonstrate": "Add MLflow tracking to any existing training script",
                    "resources": [
                        "MLflow Quickstart (mlflow.org)",
                        "Weights & Biases free tier (alternative)"
                    ]
                }
            ],
            "project_suggestions": [
                {
                    "title": "End-to-End ML Pipeline with FastAPI + Docker",
                    "description": (
                        "Train a scikit-learn or PyTorch model, serve it via FastAPI, "
                        "containerise with Docker, and deploy to Render or Railway. "
                    ),
                    "skills_demonstrated": ["Docker", "FastAPI", "MLflow", "Python"],
                    "impact": "Demonstrates full-stack ML deployment — the #1 skill gap "
                              "in junior AI candidates"
                }
            ],
            "bullet_rewrites": [
                {
                    "original": "Worked on machine learning projects",
                    "improved": "Built and deployed 3 NLP classification models using HuggingFace "
                                "Transformers, achieving 91%+ accuracy on custom datasets of 10K+ samples",
                    "reasoning": "Adds action verb, quantification, specific tools, and outcome"
                }
            ],
            "keyword_additions": [
                "RAG", "LangChain", "vector database", "FAISS",
                "model deployment", "REST API", "experiment tracking"
            ],
            "certification_recommendations": [
                {
                    "name": "DeepLearning.AI MLOps Specialisation",
                    "provider": "Coursera / DeepLearning.AI",
                    "relevance": "Covers model deployment, monitoring, and CI/CD for ML — "
                                 "directly addresses your largest skill gap"
                }
            ],
            "one_week_action_plan": [
                "Day 1-2: Add Docker to an existing project. Push to GitHub with README.",
                "Day 3-4: Add quantitative metrics to all project bullets.",
                "Day 5-6: Write a 3-line professional summary targeting ML/AI roles.",
                "Day 7: Update LinkedIn, apply to 5 internships with the revised resume."
            ]
        }
        return json.dumps(mock)
