"""
skills.py — Curated skills taxonomy for AI/ML/DS roles.

This module serves as the ground-truth knowledge base for the skill-gap detector.
It maps role categories to expected skill clusters, which feeds the RAG retriever
with structured context about what recruiters actually look for.
"""

# ---------------------------------------------------------------------------- #
#  MASTER SKILLS TAXONOMY
#  Keys are canonical skill names; values are synonym/alias lists used by the
#  fuzzy/semantic matcher to catch informal or abbreviated mentions in resumes.
# ---------------------------------------------------------------------------- #

SKILLS_TAXONOMY: dict[str, list[str]] = {
    # ── Machine Learning Core ───────────────────────────────────────────────
    "Machine Learning": ["ML", "machine learning algorithms", "supervised learning", "unsupervised learning"],
    "Deep Learning": ["DL", "neural networks", "deep neural networks", "ANN", "artificial neural network"],
    "Reinforcement Learning": ["RL", "reward learning", "policy gradient", "Q-learning", "DQN"],
    "Transfer Learning": ["fine-tuning", "pre-trained models", "domain adaptation"],
    "Model Evaluation": ["cross-validation", "AUC-ROC", "precision-recall", "F1 score", "confusion matrix"],

    # ── NLP / GenAI ─────────────────────────────────────────────────────────
    "Natural Language Processing": ["NLP", "text processing", "language modeling", "computational linguistics"],
    "Large Language Models": ["LLMs", "GPT", "Claude", "Gemini", "language model", "foundation model"],
    "Transformers": ["BERT", "RoBERTa", "T5", "DistilBERT", "attention mechanism", "self-attention"],
    "Retrieval-Augmented Generation": ["RAG", "retrieval augmented", "grounded generation"],
    "Prompt Engineering": ["prompt design", "few-shot prompting", "chain-of-thought", "system prompts"],
    "Text Classification": ["sentiment analysis", "intent detection", "topic classification"],
    "Named Entity Recognition": ["NER", "entity extraction", "information extraction"],
    "Text Summarization": ["abstractive summarization", "extractive summarization"],
    "Embedding Models": ["sentence transformers", "word2vec", "GloVe", "fastText", "text embeddings"],

    # ── Frameworks & Libraries ───────────────────────────────────────────────
    "PyTorch": ["torch", "pytorch lightning", "torchvision"],
    "TensorFlow": ["tf", "keras", "tensorflow 2"],
    "Scikit-learn": ["sklearn", "scikit learn"],
    "Hugging Face": ["transformers library", "datasets library", "HF Hub"],
    "LangChain": ["langchain", "langchain agents", "langchain tools"],
    "LlamaIndex": ["llama index", "GPT index"],
    "Sentence Transformers": ["SBERT", "all-MiniLM", "paraphrase-mpnet"],
    "OpenCV": ["cv2", "computer vision library"],
    "Pandas": ["pd", "dataframe", "data manipulation"],
    "NumPy": ["np", "numerical computing", "array operations"],

    # ── Vector Databases ─────────────────────────────────────────────────────
    "FAISS": ["facebook ai similarity search", "vector index", "ANN search"],
    "ChromaDB": ["chroma", "chroma vector store"],
    "Pinecone": ["pinecone vector db"],
    "Weaviate": ["weaviate db"],
    "Qdrant": ["qdrant vector store"],
    "Milvus": ["milvus db", "zilliz"],

    # ── Data Engineering ─────────────────────────────────────────────────────
    "Data Preprocessing": ["data cleaning", "feature engineering", "ETL", "data wrangling"],
    "Feature Engineering": ["feature extraction", "feature selection", "dimensionality reduction"],
    "Data Visualization": ["matplotlib", "seaborn", "plotly", "tableau", "power BI"],
    "SQL": ["mysql", "postgresql", "sqlite", "database queries", "relational database"],
    "Apache Spark": ["pyspark", "spark streaming", "distributed computing"],

    # ── MLOps / Deployment ───────────────────────────────────────────────────
    "Docker": ["containerization", "dockerfile", "docker-compose"],
    "Kubernetes": ["k8s", "container orchestration"],
    "MLflow": ["ml tracking", "experiment tracking"],
    "FastAPI": ["fast api", "REST API", "API development"],
    "Flask": ["flask web framework", "python web"],
    "Streamlit": ["streamlit app", "streamlit dashboard"],
    "CI/CD": ["github actions", "continuous integration", "jenkins", "automated deployment"],
    "AWS": ["amazon web services", "EC2", "S3", "SageMaker", "Bedrock"],
    "GCP": ["google cloud", "vertex AI", "bigquery"],
    "Azure": ["microsoft azure", "azure ML"],

    # ── Programming Languages ────────────────────────────────────────────────
    "Python": ["python3", "py", "python programming"],
    "R": ["R language", "R programming", "tidyverse", "ggplot2"],
    "JavaScript": ["JS", "typescript", "node.js"],
    "SQL": ["structured query language"],
    "Bash/Shell": ["bash scripting", "linux shell", "unix"],

    # ── Mathematics & Theory ─────────────────────────────────────────────────
    "Statistics": ["statistical analysis", "hypothesis testing", "probability", "bayesian"],
    "Linear Algebra": ["matrix operations", "eigenvalues", "SVD", "PCA"],
    "Calculus": ["gradient descent", "backpropagation", "chain rule", "optimization"],
    "Probability": ["probabilistic models", "distributions", "bayesian inference"],

    # ── Soft / Meta Skills ───────────────────────────────────────────────────
    "Research": ["literature review", "academic research", "paper reading"],
    "Communication": ["technical writing", "documentation", "presentation"],
    "Git": ["version control", "github", "gitlab", "git workflows"],
}


# ---------------------------------------------------------------------------- #
#  ROLE-TO-SKILL CLUSTERS
#  For each target internship role, define the MUST-HAVE and NICE-TO-HAVE skill
#  sets. The scorer uses these weights when computing the match percentage.
# ---------------------------------------------------------------------------- #

ROLE_SKILL_CLUSTERS: dict[str, dict[str, list[str]]] = {
    "Data Science Intern": {
        "must_have": [
            "Python", "Pandas", "NumPy", "Statistics",
            "Machine Learning", "Data Preprocessing", "SQL",
            "Scikit-learn", "Data Visualization",
        ],
        "nice_to_have": [
            "Deep Learning", "Feature Engineering", "Docker",
            "Apache Spark", "R", "Tableau",
        ],
    },
    "ML Engineer Intern": {
        "must_have": [
            "Python", "PyTorch", "Scikit-learn", "Machine Learning",
            "Deep Learning", "Git", "Docker", "FastAPI",
        ],
        "nice_to_have": [
            "MLflow", "Kubernetes", "AWS", "TensorFlow",
            "CI/CD", "Feature Engineering",
        ],
    },
    "NLP Engineer Intern": {
        "must_have": [
            "Python", "Natural Language Processing", "Transformers",
            "Hugging Face", "Text Classification", "Named Entity Recognition",
            "Embedding Models",
        ],
        "nice_to_have": [
            "Large Language Models", "Prompt Engineering", "LangChain",
            "FAISS", "ChromaDB", "Sentence Transformers",
        ],
    },
    "GenAI Engineer Intern": {
        "must_have": [
            "Python", "Large Language Models", "Prompt Engineering",
            "Retrieval-Augmented Generation", "LangChain", "FastAPI",
            "Embedding Models",
        ],
        "nice_to_have": [
            "FAISS", "ChromaDB", "Transformers", "Docker",
            "Streamlit", "LlamaIndex",
        ],
    },
    "AI Research Intern": {
        "must_have": [
            "Python", "PyTorch", "Deep Learning", "Transformers",
            "Research", "Statistics", "Linear Algebra",
        ],
        "nice_to_have": [
            "Reinforcement Learning", "Transfer Learning",
            "Natural Language Processing", "Computer Vision",
        ],
    },
}


def get_all_skills() -> list[str]:
    """Return a flat list of all canonical skill names."""
    return list(SKILLS_TAXONOMY.keys())


def get_synonyms(skill: str) -> list[str]:
    """Return all known aliases for a given canonical skill."""
    return SKILLS_TAXONOMY.get(skill, [])


def get_role_skills(role: str) -> dict[str, list[str]]:
    """Return must_have / nice_to_have clusters for a given role."""
    return ROLE_SKILL_CLUSTERS.get(role, {"must_have": [], "nice_to_have": []})


def available_roles() -> list[str]:
    return list(ROLE_SKILL_CLUSTERS.keys())
