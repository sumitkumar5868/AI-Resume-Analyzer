"""
parser.py — Resume PDF Extraction & Preprocessing Module.

Architecture position:
    PDF file  →  [parser.py]  →  structured dict  →  embeddings.py

This module handles the first stage of the pipeline: converting raw PDF bytes
into clean, structured text that downstream components (embedder, scorer, RAG
engine) can reliably work with.

Why PyMuPDF (fitz)?
  - Fastest pure-Python PDF renderer (~10x faster than pdfplumber)
  - Preserves reading order across multi-column layouts
  - Handles embedded fonts, special characters, and Unicode correctly
  - Used by production systems at scale (Notion, Readwise, etc.)

Section detection strategy:
  We use a lightweight rule-based heuristic (ALL-CAPS lines + keyword anchors)
  rather than a trained classifier. This keeps the module dependency-light and
  avoids latency from an extra model call. A transformer-based section
  classifier is listed as a research-level upgrade in the README.
"""

import re
import io
from typing import Optional

# ── Optional import guard ────────────────────────────────────────────────────
try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False

# Fallback to pdfplumber if PyMuPDF is absent (e.g., Streamlit Cloud free tier)
try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False


# ---------------------------------------------------------------------------- #
#  SECTION ANCHOR KEYWORDS
#  Each section name maps to trigger phrases we search for in the text.
#  We scan for these at the START of a line after uppercasing.
# ---------------------------------------------------------------------------- #

SECTION_ANCHORS: dict[str, list[str]] = {
    "contact":      ["contact", "personal info", "personal information"],
    "summary":      ["summary", "objective", "profile", "about me", "overview"],
    "education":    ["education", "academic background", "academics", "qualification"],
    "experience":   ["experience", "work experience", "employment", "professional experience",
                     "internship", "work history"],
    "skills":       ["skills", "technical skills", "core competencies", "competencies",
                     "tools", "technologies", "stack"],
    "projects":     ["projects", "personal projects", "key projects", "portfolio"],
    "certifications": ["certifications", "certificates", "courses", "online courses",
                       "training", "achievements"],
    "publications": ["publications", "research", "papers", "conference"],
    "awards":       ["awards", "honors", "recognition", "accomplishments"],
    "languages":    ["languages", "spoken languages"],
}


# ---------------------------------------------------------------------------- #
#  NOISE PATTERNS
#  Regex patterns for text that should be stripped before embedding.
# ---------------------------------------------------------------------------- #

NOISE_PATTERNS: list[re.Pattern] = [
    re.compile(r'\s{3,}', re.MULTILINE),               # excessive whitespace
    re.compile(r'[\u2022\u25cf\u25aa\u25ab\u2023]'),   # bullet Unicode chars
    re.compile(r'Page \d+ of \d+', re.IGNORECASE),     # page numbers
    re.compile(r'\(cid:\d+\)'),                         # CID font artifacts
    re.compile(r'[^\x00-\x7F]+', re.UNICODE),          # non-ASCII (configurable)
]

# Keep non-ASCII by default — many Indian/European names need it
STRIP_NON_ASCII = False


# ============================================================================ #
#  CORE EXTRACTION FUNCTIONS
# ============================================================================ #

def extract_text_from_pdf(pdf_source: bytes | str) -> str:
    """
    Extract raw text from a PDF.

    Args:
        pdf_source: Either raw PDF bytes (from st.file_uploader) or a file path.

    Returns:
        A single string with page breaks replaced by newlines.

    Strategy:
        1. Try PyMuPDF (fastest, best layout preservation)
        2. Fall back to pdfplumber (more reliable on scanned PDFs)
        3. Raise if neither is available
    """
    if PYMUPDF_AVAILABLE:
        return _extract_with_pymupdf(pdf_source)
    elif PDFPLUMBER_AVAILABLE:
        return _extract_with_pdfplumber(pdf_source)
    else:
        raise ImportError(
            "Neither PyMuPDF (pymupdf) nor pdfplumber is installed. "
            "Run: pip install pymupdf"
        )


def _extract_with_pymupdf(pdf_source: bytes | str) -> str:
    """Internal: extraction via PyMuPDF."""
    if isinstance(pdf_source, bytes):
        doc = fitz.open(stream=pdf_source, filetype="pdf")
    else:
        doc = fitz.open(pdf_source)

    pages: list[str] = []
    for page in doc:
        # "text" mode preserves reading order; "html" is richer but noisier
        pages.append(page.get_text("text"))

    doc.close()
    return "\n".join(pages)


def _extract_with_pdfplumber(pdf_source: bytes | str) -> str:
    """Internal: extraction via pdfplumber (fallback)."""
    if isinstance(pdf_source, bytes):
        source = io.BytesIO(pdf_source)
    else:
        source = pdf_source

    with pdfplumber.open(source) as pdf:
        return "\n".join(
            page.extract_text() or "" for page in pdf.pages
        )


# ---------------------------------------------------------------------------- #

def clean_text(raw: str) -> str:
    """
    Remove noise from extracted PDF text.

    Steps:
      1. Normalise line endings
      2. Remove bullet Unicode characters (replaced by hyphens)
      3. Remove CID font artifacts
      4. Remove page number patterns
      5. Collapse excessive whitespace
      6. Strip leading/trailing whitespace per line

    Args:
        raw: Raw text string from the PDF extractor.

    Returns:
        Cleaned text ready for section splitting.
    """
    text = raw.replace('\r\n', '\n').replace('\r', '\n')

    # Replace bullet Unicode with a normalised hyphen
    text = re.sub(r'[\u2022\u25cf\u25aa\u25ab\u2023\u2043\u204C]', '-', text)

    # Remove CID font artifacts like (cid:123)
    text = re.sub(r'\(cid:\d+\)', '', text)

    # Remove page number lines like "Page 1 of 3"
    text = re.sub(r'^Page\s+\d+\s+of\s+\d+\s*$', '', text, flags=re.MULTILINE | re.IGNORECASE)

    # Optionally strip non-ASCII
    if STRIP_NON_ASCII:
        text = re.sub(r'[^\x00-\x7F]+', ' ', text)

    # Collapse 3+ consecutive spaces to 2
    text = re.sub(r' {3,}', '  ', text)

    # Strip per-line trailing space
    text = '\n'.join(line.rstrip() for line in text.split('\n'))

    # Collapse 3+ blank lines to 2
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()


# ---------------------------------------------------------------------------- #

def detect_sections(text: str) -> dict[str, str]:
    """
    Split cleaned resume text into labelled sections.

    Algorithm:
        1. Walk through lines.
        2. If a line matches a section anchor (case-insensitive), it becomes the
           current section label.
        3. Subsequent lines are appended to that section's buffer.
        4. Lines before any detected header go into "header" (usually contact info).

    Args:
        text: Cleaned resume text.

    Returns:
        dict mapping section name → section text block.

    Example output:
        {
          "contact":    "John Doe | john@email.com | +91-9876543210",
          "education":  "B.Tech CSE, Centurion University ...",
          "skills":     "Python, PyTorch, NLP, Docker ...",
          "projects":   "TruthScannerPro — ...",
          "experience": "Data Intern at XYZ ...",
        }
    """
    lines = text.split('\n')
    sections: dict[str, list[str]] = {"header": []}
    current_section = "header"

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        matched_section = _match_section_header(stripped)
        if matched_section:
            current_section = matched_section
            if current_section not in sections:
                sections[current_section] = []
        else:
            sections.setdefault(current_section, []).append(stripped)

    # Convert lists to joined text
    return {
        sec: "\n".join(lines_).strip()
        for sec, lines_ in sections.items()
        if lines_  # drop empty sections
    }


def _match_section_header(line: str) -> Optional[str]:
    """
    Return the canonical section name if this line is a section header.

    A line is considered a header when:
      - It is relatively short (< 60 chars)
      - It starts with (or IS) one of the anchor keywords (case-insensitive)
      - OR it is ALL-CAPS and matches an anchor

    Returns None if the line is not a section header.
    """
    # Too long to be a section header
    if len(line) > 60:
        return None

    line_lower = line.lower().strip(':').strip()

    for section, anchors in SECTION_ANCHORS.items():
        for anchor in anchors:
            # Exact or starts-with match
            if line_lower == anchor or line_lower.startswith(anchor):
                return section

    # ALL-CAPS line that loosely matches an anchor
    if line.isupper():
        for section, anchors in SECTION_ANCHORS.items():
            for anchor in anchors:
                if anchor in line.lower():
                    return section

    return None


# ============================================================================ #
#  HIGH-LEVEL API
# ============================================================================ #

def parse_resume(pdf_source: bytes | str) -> dict:
    """
    Full resume parsing pipeline.

    Args:
        pdf_source: Raw PDF bytes or file path string.

    Returns:
        A structured dict:
        {
            "raw_text":   str,   # full cleaned text for embedding
            "sections":   dict,  # section_name → text
            "name":       str,   # best-guess candidate name
            "email":      str,   # extracted email
            "phone":      str,   # extracted phone number
            "linkedin":   str,   # LinkedIn URL
            "github":     str,   # GitHub URL
            "word_count": int,
        }
    """
    raw_text = extract_text_from_pdf(pdf_source)
    clean    = clean_text(raw_text)
    sections = detect_sections(clean)

    return {
        "raw_text":   clean,
        "sections":   sections,
        "name":       _extract_name(sections.get("header", clean[:300])),
        "email":      _extract_email(clean),
        "phone":      _extract_phone(clean),
        "linkedin":   _extract_url(clean, "linkedin"),
        "github":     _extract_url(clean, "github"),
        "word_count": len(clean.split()),
    }


# ---------------------------------------------------------------------------- #
#  CONTACT INFO EXTRACTORS
# ---------------------------------------------------------------------------- #

def _extract_email(text: str) -> str:
    pattern = r'\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Z|a-z]{2,}\b'
    matches = re.findall(pattern, text)
    return matches[0] if matches else ""


def _extract_phone(text: str) -> str:
    # Handles Indian (+91) and generic formats
    pattern = r'(\+?\d[\d\s\-().]{8,14}\d)'
    matches = re.findall(pattern, text)
    # Filter out year-like numbers (4 digits only)
    valid = [m.strip() for m in matches if len(re.sub(r'\D', '', m)) >= 9]
    return valid[0] if valid else ""


def _extract_url(text: str, domain: str) -> str:
    pattern = rf'https?://(?:www\.)?{domain}\.com/[^\s,)>"\']+'
    matches = re.findall(pattern, text, re.IGNORECASE)
    return matches[0] if matches else ""


def _extract_name(header_text: str) -> str:
    """
    Heuristic: the candidate's name is usually the very first non-empty line
    of the resume header, before contact details begin.
    """
    lines = [l.strip() for l in header_text.split('\n') if l.strip()]
    for line in lines:
        # Skip lines that look like contact info
        if '@' in line or re.search(r'\d{8,}', line):
            continue
        # Skip very long lines (likely summaries)
        if len(line) > 50:
            continue
        # Skip lines with obviously non-name keywords
        skip_words = ['resume', 'cv', 'curriculum', 'vitae', 'portfolio']
        if any(w in line.lower() for w in skip_words):
            continue
        return line
    return lines[0] if lines else "Unknown"
