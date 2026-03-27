"""
app.py — Streamlit Dashboard for the AI Resume Analyzer.

Architecture position: ENTRY POINT for all user interaction.

This file orchestrates the full pipeline:
    1. User uploads PDF + pastes JD → parser.py
    2. parser output → embeddings.py
    3. embeddings → vectordb.py (indexed)
    4. vectordb + query → retriever.py
    5. retrieval result → scorer.py
    6. score + retrieval → rag_engine.py → LLM suggestions
    7. All results rendered here in Streamlit

Run with: streamlit run app.py
"""

import streamlit as st
import numpy as np
import json
import os
import time
from typing import Optional

# ── Project modules ──────────────────────────────────────────────────────────
from parser      import parse_resume
from embeddings  import embed_resume, embed_job_description, embed_text
from vectordb    import create_vector_store
from retriever   import ResumeRetriever
from scorer      import ResumeScorer
from rag_engine  import RAGEngine
from skills      import available_roles, SKILLS_TAXONOMY
from utils       import (
    score_to_color, grade_emoji, skill_badge_html,
    priority_badge, validate_api_key, validate_pdf_bytes, Timer
)


# ============================================================================ #
#  PAGE CONFIG
# ============================================================================ #

st.set_page_config(
    page_title="AI Resume Analyzer | RAG + Transformers",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================================ #
#  CUSTOM CSS
# ============================================================================ #

st.markdown("""
<style>
  /* Main font */
  @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&display=swap');

  html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }

  /* Score ring card */
  .score-card {
    background: linear-gradient(135deg, #1e1b4b 0%, #312e81 100%);
    border-radius: 20px;
    padding: 2rem;
    text-align: center;
    color: white;
    box-shadow: 0 20px 40px rgba(99,102,241,0.3);
  }
  .score-number {
    font-size: 5rem;
    font-weight: 700;
    line-height: 1;
  }
  .score-grade { font-size: 2rem; margin-top: 0.5rem; }

  /* Metric cards */
  .metric-card {
    background: white;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 1rem 1.5rem;
    box-shadow: 0 2px 8px rgba(0,0,0,0.05);
  }

  /* Recommendation cards */
  .rec-card {
    background: #f8fafc;
    border-left: 4px solid #6366f1;
    border-radius: 0 10px 10px 0;
    padding: 1rem 1.2rem;
    margin: 0.5rem 0;
  }

  /* Section headers */
  .section-header {
    font-size: 1.4rem;
    font-weight: 700;
    color: #1e293b;
    border-bottom: 3px solid #6366f1;
    padding-bottom: 0.4rem;
    margin-bottom: 1rem;
  }

  /* Skill badge container */
  .badge-container { line-height: 2.5rem; }

  /* Progress bar override */
  .stProgress > div > div > div { background: #6366f1; }

  /* Hide Streamlit footer */
  #MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ============================================================================ #
#  SIDEBAR — CONFIGURATION
# ============================================================================ #

with st.sidebar:
    st.image("https://img.icons8.com/color/96/artificial-intelligence.png", width=64)
    st.title("⚙️ Configuration")

    st.markdown("### 🔑 LLM Provider")
    provider = st.selectbox(
        "Select LLM Backend",
        options=["mock (no key needed)", "openai", "gemini"],
        help="Choose 'mock' to demo without API costs."
    )
    provider_clean = "mock" if "mock" in provider else provider

    api_key = ""
    model   = "demo"
    if provider_clean == "openai":
        api_key = st.text_input("OpenAI API Key", type="password",
                                placeholder="sk-...")
        model   = st.selectbox("Model", ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"])

    elif provider_clean == "gemini":
        api_key = st.text_input("Gemini API Key", type="password",
                                placeholder="AIza...")
        model   = st.selectbox("Model", ["gemini-1.5-flash", "gemini-1.5-pro"])

    st.markdown("---")
    st.markdown("### 🎯 Target Role")
    target_role = st.selectbox(
        "Internship Role",
        options=["(auto-detect from JD)"] + available_roles(),
        help="Select the role to enable must-have skill weighting."
    )
    target_role_clean = None if "(auto" in target_role else target_role

    st.markdown("### 🤖 Embedding Model")
    emb_model = st.selectbox(
        "Sentence Transformer",
        options=["all-MiniLM-L6-v2 (fast, 384d)", "all-mpnet-base-v2 (slow, 768d)"],
    )
    emb_model_id = (
        "sentence-transformers/all-MiniLM-L6-v2"
        if "MiniLM" in emb_model
        else "sentence-transformers/all-mpnet-base-v2"
    )

    st.markdown("---")
    st.markdown("### 🗄️ Vector Backend")
    vdb_backend = st.selectbox("Vector Store", ["faiss (in-memory)", "chroma (persistent)"])
    vdb_clean   = "faiss" if "faiss" in vdb_backend else "chroma"

    st.markdown("---")
    st.caption("🔬 Built with: PyMuPDF · Sentence Transformers · FAISS · ChromaDB · OpenAI / Gemini · Streamlit")


# ============================================================================ #
#  MAIN HEADER
# ============================================================================ #

st.markdown("""
<div style='text-align:center;padding:1.5rem 0 0.5rem'>
  <h1 style='font-size:2.8rem;font-weight:800;background:linear-gradient(135deg,#6366f1,#8b5cf6,#ec4899);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent;margin:0'>
    🤖 AI Resume Analyzer
  </h1>
  <p style='color:#64748b;font-size:1.1rem;margin-top:0.5rem'>
    Powered by Sentence Transformers · FAISS Vector Search · RAG Pipeline
  </p>
</div>
""", unsafe_allow_html=True)

st.markdown("---")


# ============================================================================ #
#  INPUT SECTION
# ============================================================================ #

col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    st.markdown("### 📄 Upload Resume")
    uploaded_file = st.file_uploader(
        "Drop your resume PDF here",
        type=["pdf"],
        help="Supports multi-page PDFs. Text is extracted with PyMuPDF."
    )
    if uploaded_file:
        st.success(f"✅ Loaded: **{uploaded_file.name}** "
                   f"({uploaded_file.size // 1024} KB)")

with col_right:
    st.markdown("### 💼 Job Description")
    jd_text = st.text_area(
        "Paste the full job description",
        height=200,
        placeholder="Senior Data Scientist Intern\n\nWe are looking for a candidate with...",
        help="Paste the complete JD for best accuracy. The system will extract requirements automatically."
    )
    jd_word_count = len(jd_text.split()) if jd_text else 0
    if jd_text:
        st.caption(f"📝 {jd_word_count} words detected")


# ============================================================================ #
#  ANALYSIS TRIGGER
# ============================================================================ #

st.markdown("---")
analyze_btn = st.button(
    "🚀 Analyze Resume",
    use_container_width=True,
    type="primary",
)

# Validation
if analyze_btn:
    errors = []
    if not uploaded_file:
        errors.append("❌ Please upload a PDF resume.")
    elif not validate_pdf_bytes(uploaded_file.getvalue()):
        errors.append("❌ Uploaded file does not appear to be a valid PDF.")
    if not jd_text or jd_word_count < 30:
        errors.append("❌ Job description is too short (minimum ~30 words for meaningful analysis).")
    if provider_clean in ("openai", "gemini") and not validate_api_key(api_key, provider_clean):
        errors.append(f"❌ Invalid {provider_clean.upper()} API key format.")

    for err in errors:
        st.error(err)

    if not errors:

        # ================================================================== #
        #  PIPELINE EXECUTION
        # ================================================================== #

        progress = st.progress(0, text="Starting analysis pipeline...")
        status   = st.empty()

        try:
            # ── Step 1: Parse Resume ───────────────────────────────────────
            status.info("📄 Step 1/6 — Extracting and parsing resume PDF...")
            with Timer("PDF parsing"):
                pdf_bytes = uploaded_file.getvalue()
                parsed    = parse_resume(pdf_bytes)
            progress.progress(15, "✅ Resume parsed")

            # ── Step 2: Generate Embeddings ────────────────────────────────
            status.info("🧠 Step 2/6 — Generating transformer embeddings...")
            with Timer("Embedding"):
                resume_embeddings = embed_resume(parsed, model_name=emb_model_id)
                jd_embeddings     = embed_job_description(jd_text, model_name=emb_model_id)
            progress.progress(35, "✅ Embeddings generated")

            # ── Step 3: Index in Vector DB ─────────────────────────────────
            status.info(f"🗄️ Step 3/6 — Indexing in {vdb_clean.upper()} vector store...")
            with Timer("Indexing"):
                store = create_vector_store(backend=vdb_clean)
                # Index resume section embeddings
                for key, vec in resume_embeddings.items():
                    store.add_single(vec, id_=key) if hasattr(store, 'add_single') else None
            progress.progress(50, f"✅ Indexed {len(resume_embeddings)} vectors")

            # ── Step 4: Semantic Retrieval ─────────────────────────────────
            status.info("🔍 Step 4/6 — Semantic skill matching and retrieval...")
            with Timer("Retrieval"):
                retriever         = ResumeRetriever(model_name=emb_model_id)
                retrieval_result  = retriever.retrieve(
                    parsed_resume=parsed,
                    jd_text=jd_text,
                    resume_embeddings=resume_embeddings,
                    jd_embeddings=jd_embeddings,
                )
            progress.progress(65, "✅ Skill matching complete")

            # ── Step 5: Score ──────────────────────────────────────────────
            status.info("📊 Step 5/6 — Computing multi-dimensional match score...")
            with Timer("Scoring"):
                scorer       = ResumeScorer()
                score_report = scorer.score(
                    parsed_resume=parsed,
                    jd_text=jd_text,
                    retrieval_result=retrieval_result,
                    resume_embedding=resume_embeddings.get("full", np.zeros(384)),
                    jd_embedding=jd_embeddings.get("full", np.zeros(384)),
                    target_role=target_role_clean,
                )
            progress.progress(80, "✅ Scoring complete")

            # ── Step 6: RAG Generation ─────────────────────────────────────
            status.info(f"💬 Step 6/6 — Generating AI recommendations via RAG ({provider_clean})...")
            with Timer("RAG generation"):
                rag    = RAGEngine(
                    provider=provider_clean,
                    model=model,
                    api_key=api_key,
                )
                suggestions = rag.generate_improvements(
                    parsed_resume=parsed,
                    jd_text=jd_text,
                    retrieval_result=retrieval_result,
                    score_report=score_report,
                )
            progress.progress(100, "✅ Analysis complete!")
            status.empty()

            # Store in session state for tab rendering
            st.session_state["analysis"] = {
                "parsed":     parsed,
                "retrieval":  retrieval_result,
                "score":      score_report,
                "suggestions": suggestions,
            }

        except Exception as e:
            progress.empty()
            status.error(f"Pipeline error: {e}")
            st.exception(e)


# ============================================================================ #
#  RESULTS DASHBOARD
# ============================================================================ #

if "analysis" in st.session_state:
    data        = st.session_state["analysis"]
    parsed      = data["parsed"]
    retrieval   = data["retrieval"]
    score       = data["score"]
    suggestions = data["suggestions"]

    st.markdown("---")
    st.markdown("## 📊 Analysis Results")

    tabs = st.tabs([
        "🎯 Score Overview",
        "🔍 Skill Analysis",
        "💡 AI Suggestions",
        "🛠️ Resume Improvements",
        "📈 Semantic Similarity",
        "🗒️ Raw Resume Data",
    ])

    # ── TAB 1: Score Overview ──────────────────────────────────────────────
    with tabs[0]:
        c1, c2, c3 = st.columns([1.2, 1, 1])

        with c1:
            color = score_to_color(score.overall_score)
            st.markdown(f"""
            <div class="score-card">
              <div style="font-size:1rem;opacity:0.8;margin-bottom:0.5rem">
                OVERALL MATCH SCORE
              </div>
              <div class="score-number" style="color:{color}">{score.overall_score}</div>
              <div class="score-grade">{grade_emoji(score.grade)} {score.grade}</div>
              <div style="margin-top:1rem;font-size:0.9rem;opacity:0.7">
                {score.target_role or "AI/ML Internship"}
              </div>
            </div>
            """, unsafe_allow_html=True)

        with c2:
            st.markdown("#### Score Dimensions")
            for dim in score.dimensions:
                st.markdown(f"**{dim.name}** *(weight: {int(dim.weight*100)}%)*")
                bar_color = score_to_color(dim.score)
                st.progress(int(dim.score) / 100)
                st.caption(dim.explanation)
                st.markdown("")

        with c3:
            st.markdown("#### Quick Stats")
            st.metric("Candidate", parsed.get("name", "Unknown"))
            st.metric("Skill Match", f"{score.skill_match_pct:.0f}%",
                      delta=f"{len(score.matched_skills)} matched")
            st.metric("Missing Skills", len(score.missing_skills),
                      delta=f"-{len(score.missing_skills)}", delta_color="inverse")
            st.metric("Resume Words", parsed.get("word_count", 0))
            if parsed.get("email"):
                st.markdown(f"📧 `{parsed['email']}`")
            if parsed.get("github"):
                st.markdown(f"🐙 [{parsed['github']}]({parsed['github']})")

        # Quick wins
        if score.recommendations:
            st.markdown("---")
            st.markdown("#### ⚡ Quick Wins")
            for rec in score.recommendations:
                st.markdown(f'<div class="rec-card">💡 {rec}</div>',
                            unsafe_allow_html=True)

    # ── TAB 2: Skill Analysis ──────────────────────────────────────────────
    with tabs[1]:
        st.markdown("#### 🟢 Skills Matched")
        st.markdown('<div class="badge-container">', unsafe_allow_html=True)
        badges = " ".join(skill_badge_html(s, True) for s in score.matched_skills)
        st.markdown(badges or "<em>No matched skills detected</em>",
                    unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("#### 🔴 Missing Skills (in JD, not in resume)")
        st.markdown('<div class="badge-container">', unsafe_allow_html=True)
        missing_badges = " ".join(skill_badge_html(s, False) for s in score.missing_skills)
        st.markdown(missing_badges or "<em>No missing skills — great coverage!</em>",
                    unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        if score.extra_skills:
            st.markdown("---")
            st.markdown("#### 🔵 Bonus Skills (you have, JD didn't mention)")
            bonus_badges = " ".join(
                f'<span style="background:#dbeafe;border:1px solid #3b82f6;'
                f'color:#1d4ed8;padding:3px 10px;border-radius:12px;'
                f'font-size:13px;margin:3px;display:inline-block;">⭐ {s}</span>'
                for s in score.extra_skills
            )
            st.markdown(bonus_badges, unsafe_allow_html=True)

        # ATS Keywords
        if score.ats_keywords_missing:
            st.markdown("---")
            st.markdown("#### 🔑 ATS Keywords Missing from Resume")
            st.caption("These exact words appear in the JD but not your resume:")
            st.code(", ".join(score.ats_keywords_missing), language=None)

    # ── TAB 3: AI Suggestions ─────────────────────────────────────────────
    with tabs[2]:
        if suggestions.get("_parse_error"):
            st.warning("⚠️ LLM response could not be parsed as JSON. Raw output below:")
            st.text(suggestions.get("executive_summary", ""))
        else:
            # Executive summary
            st.info(f"📋 **Executive Summary**\n\n{suggestions.get('executive_summary', '')}")

            # Skill additions
            skill_adds = suggestions.get("skill_additions", [])
            if skill_adds:
                st.markdown("---")
                st.markdown("#### 🎯 Skills to Add")
                for item in skill_adds:
                    with st.expander(f"➕ **{item.get('skill', '')}** — {item.get('reason', '')[:80]}"):
                        st.markdown(f"**Why it matters:** {item.get('reason', '')}")
                        st.markdown(f"**How to demonstrate:** {item.get('how_to_demonstrate', '')}")
                        resources = item.get("resources", [])
                        if resources:
                            st.markdown("**Resources:**")
                            for r in resources:
                                st.markdown(f"- {r}")

            # Project suggestions
            projects = suggestions.get("project_suggestions", [])
            if projects:
                st.markdown("---")
                st.markdown("#### 🛠️ Recommended Projects")
                for proj in projects:
                    with st.expander(f"🚀 **{proj.get('title', '')}**"):
                        st.markdown(proj.get("description", ""))
                        skills = proj.get("skills_demonstrated", [])
                        if skills:
                            st.markdown(f"**Skills:** {', '.join(skills)}")
                        st.markdown(f"**Impact:** {proj.get('impact', '')}")

            # One-week plan
            plan = suggestions.get("one_week_action_plan", [])
            if plan:
                st.markdown("---")
                st.markdown("#### 📅 7-Day Action Plan")
                for step in plan:
                    st.markdown(f"- {step}")

    # ── TAB 4: Resume Improvements ────────────────────────────────────────
    with tabs[3]:
        improvements = suggestions.get("resume_improvements", [])
        if improvements:
            st.markdown("#### 📝 Section-by-Section Fixes")
            for item in improvements:
                prio_html = priority_badge(item.get("priority", "MEDIUM"))
                st.markdown(
                    f'<div class="rec-card">'
                    f'<strong>{item.get("section", "")}</strong> {prio_html}<br>'
                    f'<em style="color:#ef4444">Issue:</em> {item.get("issue", "")}<br>'
                    f'<em style="color:#22c55e">Fix:</em> {item.get("fix", "")}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        # Bullet rewrites
        rewrites = suggestions.get("bullet_rewrites", [])
        if rewrites:
            st.markdown("---")
            st.markdown("#### ✏️ Bullet Point Rewrites")
            for rw in rewrites:
                col_a, col_b = st.columns(2)
                with col_a:
                    st.markdown("**Before (weak):**")
                    st.warning(rw.get("original", ""))
                with col_b:
                    st.markdown("**After (ATS-optimised):**")
                    st.success(rw.get("improved", ""))
                st.caption(f"📌 {rw.get('reasoning', '')}")

        # Certifications
        certs = suggestions.get("certification_recommendations", [])
        if certs:
            st.markdown("---")
            st.markdown("#### 🎓 Recommended Certifications")
            for cert in certs:
                st.markdown(
                    f"- **{cert.get('name', '')}** ({cert.get('provider', '')}): "
                    f"{cert.get('relevance', '')}"
                )

        # Keyword additions
        keywords = suggestions.get("keyword_additions", [])
        if keywords:
            st.markdown("---")
            st.markdown("#### 🔑 Keywords to Add to Resume")
            st.code(" · ".join(keywords), language=None)

    # ── TAB 5: Semantic Similarity ────────────────────────────────────────
    with tabs[4]:
        st.markdown("#### 🧭 How Semantic Similarity Works")
        st.markdown("""
        Your resume and the job description are both converted into **384-dimensional 
        vectors** using the `all-MiniLM-L6-v2` transformer model. 
        
        The **cosine angle** between these vectors measures semantic alignment — 
        how closely the *meaning* of your resume aligns with what the employer wants,
        regardless of exact keyword matches.
        """)

        # Show section relevance scores
        if retrieval.relevant_sections:
            st.markdown("---")
            st.markdown("#### 📑 Resume Section Relevance to JD")
            for sec in retrieval.relevant_sections:
                score_pct = sec["score"] * 100
                label = f"{sec['section'].title()} ({score_pct:.0f}% relevant)"
                st.progress(int(score_pct) / 100, text=label)

        # Matched skills with confidence
        if retrieval.matched_skills:
            st.markdown("---")
            st.markdown("#### 🎯 Skill Match Confidence Scores")
            for sm in sorted(retrieval.matched_skills, key=lambda x: x.score, reverse=True):
                bar_val = min(int(sm.score * 100), 100)
                st.progress(bar_val / 100,
                            text=f"{sm.skill} — {sm.score:.0%} ({sm.matched_by})")

    # ── TAB 6: Raw Resume Data ────────────────────────────────────────────
    with tabs[5]:
        st.markdown("#### 📋 Extracted Resume Sections")
        for sec, text in parsed.get("sections", {}).items():
            with st.expander(f"**{sec.upper()}**"):
                st.text(text)
        st.markdown("---")
        st.markdown("#### 📊 Parse Metadata")
        meta = {k: v for k, v in parsed.items() if k not in ("raw_text", "sections")}
        st.json(meta)


# ============================================================================ #
#  FOOTER
# ============================================================================ #

st.markdown("---")
st.markdown("""
<div style='text-align:center;color:#94a3b8;font-size:0.85rem;padding:1rem'>
  🤖 AI Resume Analyzer · Built with Sentence Transformers, FAISS, RAG Pipeline, Streamlit<br>
  Portfolio project by <strong>Sumit Kumar</strong> · 
  <a href="https://github.com/sumitkumar5868" style="color:#6366f1">GitHub</a> · 
  <a href="https://linkedin.com/in/sumit-kumar-5254ba324" style="color:#6366f1">LinkedIn</a>
</div>
""", unsafe_allow_html=True)
