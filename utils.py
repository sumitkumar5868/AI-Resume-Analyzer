"""
utils.py — Shared utility functions for the Resume RAG Analyzer.

Keeps the main modules clean by centralising:
  - Text formatting helpers
  - Progress tracking
  - File I/O helpers
  - Color/badge rendering for Streamlit
  - Logging setup
"""

from __future__ import annotations

import re
import time
import logging
from pathlib import Path
from typing import Optional


# ============================================================================ #
#  LOGGING
# ============================================================================ #

def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure root logger with a clean format."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("resume_rag")


logger = setup_logging()


# ============================================================================ #
#  TEXT HELPERS
# ============================================================================ #

def truncate(text: str, max_chars: int = 300, suffix: str = "...") -> str:
    """Truncate text to max_chars, appending suffix if truncated."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars - len(suffix)] + suffix


def clean_whitespace(text: str) -> str:
    """Collapse multiple spaces/newlines into single spaces."""
    text = re.sub(r'\n+', '\n', text)
    text = re.sub(r' +', ' ', text)
    return text.strip()


def count_words(text: str) -> int:
    return len(text.split())


def extract_years_of_experience(text: str) -> Optional[float]:
    """
    Try to extract years of experience from a text snippet.
    Returns None if not found.
    """
    patterns = [
        r'(\d+\.?\d*)\s*\+?\s*years?\s+(?:of\s+)?experience',
        r'experience\s+of\s+(\d+\.?\d*)\s*\+?\s*years?',
    ]
    for p in patterns:
        match = re.search(p, text, re.IGNORECASE)
        if match:
            return float(match.group(1))
    return None


# ============================================================================ #
#  SCORE / BADGE RENDERING
# ============================================================================ #

def score_to_color(score: float) -> str:
    """Map 0–100 score to a hex color for Streamlit visualisations."""
    if score >= 80: return "#22c55e"   # green
    if score >= 65: return "#f59e0b"   # amber
    if score >= 50: return "#f97316"   # orange
    return "#ef4444"                   # red


def grade_emoji(grade: str) -> str:
    return {
        "A+": "🏆", "A": "✅", "B": "🟡", "C": "🟠", "D": "🔴", "F": "💔"
    }.get(grade, "")


def skill_badge_html(skill: str, matched: bool) -> str:
    """
    Render a colored HTML badge for a skill.
    matched=True → green, matched=False → red.
    """
    color = "#dcfce7" if matched else "#fee2e2"
    border = "#16a34a" if matched else "#dc2626"
    text_color = "#15803d" if matched else "#b91c1c"
    icon = "✓" if matched else "✗"
    return (
        f'<span style="background:{color};border:1px solid {border};'
        f'color:{text_color};padding:3px 10px;border-radius:12px;'
        f'font-size:13px;margin:3px;display:inline-block;">'
        f'{icon} {skill}</span>'
    )


def priority_badge(priority: str) -> str:
    colors = {"HIGH": "#ef4444", "MEDIUM": "#f59e0b", "LOW": "#22c55e"}
    color = colors.get(priority.upper(), "#6b7280")
    return (
        f'<span style="background:{color};color:white;padding:2px 8px;'
        f'border-radius:8px;font-size:11px;font-weight:bold;">{priority}</span>'
    )


# ============================================================================ #
#  FILE I/O HELPERS
# ============================================================================ #

def ensure_dir(path: str) -> Path:
    """Create directory if it doesn't exist; return Path object."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_text_file(path: str) -> str:
    """Read a text file with UTF-8 encoding."""
    return Path(path).read_text(encoding="utf-8")


def write_text_file(path: str, content: str) -> None:
    """Write content to a text file, creating parent dirs as needed."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")


# ============================================================================ #
#  TIMER CONTEXT MANAGER
# ============================================================================ #

class Timer:
    """Simple context manager for timing code blocks."""

    def __init__(self, label: str = ""):
        self.label   = label
        self.elapsed = 0.0

    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed = time.perf_counter() - self._start
        if self.label:
            logger.info(f"{self.label}: {self.elapsed:.2f}s")


# ============================================================================ #
#  VALIDATION HELPERS
# ============================================================================ #

def validate_api_key(key: str, provider: str) -> bool:
    """Basic format validation for API keys."""
    if not key or not key.strip():
        return False
    if provider == "openai":
        return key.startswith("sk-")
    if provider == "gemini":
        return len(key) > 20
    return True


def validate_pdf_bytes(data: bytes) -> bool:
    """Check that uploaded bytes look like a PDF."""
    return data[:4] == b'%PDF'


def sanitise_filename(name: str) -> str:
    """Strip unsafe characters from a filename."""
    return re.sub(r'[^\w\-_.]', '_', name)
