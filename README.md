# 🤖 AI Resume Analyzer — RAG + Transformers + Vector DB

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776ab?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35-FF4B4B?logo=streamlit&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow?logo=huggingface)
![FAISS](https://img.shields.io/badge/FAISS-Vector_DB-blue)
![License](https://img.shields.io/badge/License-MIT-green)

**A production-style AI system that semantically matches resumes to job descriptions using Transformer embeddings, Vector Databases, and Retrieval-Augmented Generation (RAG).**

[Live Demo](#) · [Architecture](#-system-architecture) · [Installation](#-installation) · [Usage](#-usage)

</div>

---

## 🎯 What It Does

Most resume analyzers use keyword matching — they look for exact words like "Python" or "Docker". This project goes further:

| Feature | Keyword ATS | This System |
|---|---|---|
| "PyTorch" matches "deep learning framework" | ❌ | ✅ Semantic |
| Understands context, not just words | ❌ | ✅ Transformer |
| Generates grounded AI recommendations | ❌ | ✅ RAG |
| Ranks resume sections by relevance | ❌ | ✅ Vector Search |
| Detects synonyms automatically | ❌ | ✅ Embedding Space |

---

## 🏗️ System Architecture

```
PDF Resume                     Job Description
    │                               │
    ▼                               ▼
[parser.py]                   [text input]
PyMuPDF extraction            Streamlit textarea
section detection
    │                               │
    ▼                               ▼
[embeddings.py] ────────────────────┘
sentence-transformers/all-MiniLM-L6-v2
384-dimensional dense vectors
    │
    ▼
[vectordb.py]
FAISS IndexFlatIP (in-memory)
  OR ChromaDB (persistent)
    │
    ▼
[retriever.py]
Semantic skill matching
ANN similarity search
Top-K section retrieval
    │
    ▼
[scorer.py]
Multi-dimensional scoring:
  • Semantic similarity (30%)
  • Skill coverage (40%)
  • Must-have skills (20%)
  • Resume completeness (10%)
    │
    ▼
[rag_engine.py]
RETRIEVE: relevant sections + JD
AUGMENT: build structured prompt
GENERATE: OpenAI / Gemini LLM
    │
    ▼
[app.py]
Streamlit Dashboard
Score cards, skill badges,
AI recommendations, action plan
```

---

## 🧰 Tech Stack

| Layer | Technology | Why |
|---|---|---|
| **PDF Parsing** | PyMuPDF | 10× faster than pdfplumber, handles multi-column |
| **Embeddings** | `all-MiniLM-L6-v2` | 384-dim, Apache 2.0, runs on CPU in 14ms |
| **Vector DB** | FAISS / ChromaDB | ANN search, O(log N) similarity lookup |
| **LLM** | GPT-4o-mini / Gemini Flash | Grounded suggestion generation |
| **RAG** | Custom pipeline | Retrieval → Augment → Generate without hallucination |
| **UI** | Streamlit | Rapid prototype, suitable for portfolio demos |

---

## 📂 Project Structure

```
resume-rag-analyzer/
│
├── app.py           ← Streamlit dashboard (entry point)
├── parser.py        ← PyMuPDF PDF extraction + section detection
├── embeddings.py    ← Sentence Transformer embedding engine
├── vectordb.py      ← FAISS + ChromaDB vector store wrappers
├── retriever.py     ← Semantic skill matching + section retrieval
├── rag_engine.py    ← RAG pipeline (Retrieve → Augment → Generate)
├── scorer.py        ← Multi-dimensional match scoring
├── skills.py        ← Skills taxonomy + role-specific clusters
├── utils.py         ← Shared utilities, formatters, validators
├── requirements.txt ← All dependencies
└── README.md        ← This file
```

---

## ⚡ Installation

### Prerequisites
- Python 3.10+
- 4GB RAM (for embedding model)
- Optional: OpenAI or Gemini API key

### Setup

```bash
# 1. Clone the repository
git clone https://github.com/sumitkumar5868/ai-resume-analyzer.git
cd ai-resume-analyzer

# 2. Create a virtual environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set API keys (optional — use Mock mode for free demo)
export OPENAI_API_KEY="sk-..."
export GEMINI_API_KEY="AIza..."

# 5. Launch the app
streamlit run app.py
```

The app will open at `http://localhost:8501`

---

## 🚀 Usage

1. **Upload PDF Resume** — drag and drop your `.pdf` file
2. **Paste Job Description** — copy the full JD text
3. **Configure in sidebar:**
   - Choose LLM provider (Mock is free, no API key needed)
   - Select target internship role
   - Choose embedding model and vector backend
4. **Click "Analyze Resume"** — 6-step pipeline runs in ~15–30 seconds
5. **Explore Results** across 6 tabs:
   - 🎯 Score Overview with grade and dimensions
   - 🔍 Skill Analysis with matched/missing skill badges
   - 💡 AI Suggestions from the RAG pipeline
   - 🛠️ Resume Improvements with bullet rewrites
   - 📈 Semantic Similarity visualisation
   - 🗒️ Raw extracted resume data

---

## 📊 Sample Output

```
Overall Match Score: 74/100   Grade: B

Score Breakdown:
  Semantic Similarity  (30%): 68/100
  Skill Coverage       (40%): 78/100
  Role-Critical Skills (20%): 75/100
  Resume Completeness  (10%): 80/100

Matched Skills: Python, PyTorch, NLP, Transformers, FAISS, Git
Missing Skills: Docker, MLflow, Kubernetes, FastAPI

AI Recommendation:
"Your resume shows strong NLP foundations but lacks MLOps tooling.
 Add Docker by containerising your existing NightBefore AI project
 and pushing to Docker Hub — this single addition addresses your
 largest skill gap and will appear in ATS keyword scans."

One-Week Action Plan:
  Day 1-2: Add Docker to existing project. Push to GitHub.
  Day 3-4: Quantify all project bullets with metrics.
  Day 5-6: Write 3-line professional summary.
  Day 7:   Apply to 5 internships with revised resume.
```

---

## 🌐 Deployment

### Option A — Streamlit Cloud (Recommended, Free)
```bash
# 1. Push code to GitHub
git add . && git commit -m "deploy" && git push

# 2. Go to share.streamlit.io
# 3. Connect GitHub repo → main branch → app.py
# 4. Add secrets: OPENAI_API_KEY in the Secrets panel
# 5. Deploy — live in ~5 minutes
```

### Option B — HuggingFace Spaces
```bash
# Create a Space with Streamlit SDK
# Add requirements.txt
# Upload all .py files
# Set OPENAI_API_KEY in Space Secrets
```

### Option C — Render (Free tier)
```bash
# Create render.yaml:
services:
  - type: web
    name: resume-analyzer
    env: python
    buildCommand: pip install -r requirements.txt
    startCommand: streamlit run app.py --server.port=$PORT --server.address=0.0.0.0
```

---

## 🔬 Research-Level Upgrade Path

| Upgrade | Complexity | Impact |
|---|---|---|
| LangChain integration | Medium | Better agent memory, tool use |
| Hybrid search (BM25 + embeddings) | Medium | Higher retrieval precision |
| Fine-tune SBERT on resume pairs | High | Domain-specific embeddings |
| Multi-resume ranking for recruiters | Medium | B2B product direction |
| Job-role recommendation engine | High | Career guidance feature |
| MTEB evaluation benchmarking | Medium | Research paper material |
| Pinecone/Weaviate for production scale | Low | >1M vector support |
| LLM evaluation with RAGAS | Medium | Automated quality scoring |

---

## 📄 License

MIT License — free to use, modify, and deploy for personal and commercial projects.

---

<div align="center">
  Built by <strong>Sumit Kumar</strong> | B.Tech CSE, Centurion University 2024–2028<br>
  <a href="https://github.com/sumitkumar5868">GitHub</a> ·
  <a href="https://linkedin.com/in/sumit-kumar-5254ba324">LinkedIn</a>
</div>
