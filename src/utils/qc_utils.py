"""Quality-control utility functions for template and benchmark checks."""

from __future__ import annotations

import re
import unicodedata
import logging
from typing import List

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Script detection helpers
# ---------------------------------------------------------------------------

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_BENGALI_RE = re.compile(r"[\u0980-\u09FF]")
_LATIN_RE = re.compile(r"[A-Za-z]")

SCRIPT_DETECTORS = {
    "hindi": _DEVANAGARI_RE,
    "bengali": _BENGALI_RE,
    "english": _LATIN_RE,
    # Hinglish is Latin-scripted
    "hinglish": _LATIN_RE,
}


def dominant_script(text: str) -> str | None:
    """Return the dominant script label for *text*, or None if empty."""
    if not text.strip():
        return None
    scores = {
        "devanagari": len(_DEVANAGARI_RE.findall(text)),
        "bengali": len(_BENGALI_RE.findall(text)),
        "latin": len(_LATIN_RE.findall(text)),
    }
    best = max(scores, key=scores.get)  # type: ignore[arg-type]
    return best if scores[best] > 0 else None


def has_script_mismatch(text: str, language_variety: str) -> bool:
    """Return True if *text*'s dominant script doesn't match *language_variety*."""
    expected_map = {
        "hindi": "devanagari",
        "bengali": "bengali",
        "english": "latin",
        "hinglish": "latin",
    }
    expected = expected_map.get(language_variety)
    if expected is None:
        return False
    actual = dominant_script(text)
    if actual is None:
        return False
    return actual != expected


# ---------------------------------------------------------------------------
# Known bad pattern registry
# ---------------------------------------------------------------------------

BAD_PATTERNS: List[tuple[str, re.Pattern]] = [
    # Hindi: awkward literal "उत्तर {answer} है" at start of candidate
    ("hindi_awkward_uttar_hai", re.compile(r"^उत्तर\s+.+\s+है", re.UNICODE)),
    # Bengali: overly literal translation artifact
    ("bengali_literal_uttor", re.compile(r"উত্তর\s+.+\s+হয়", re.UNICODE)),
    # Mixed punctuation: Devanagari danda followed by Latin period
    ("mixed_punctuation_danda_period", re.compile(r"।\.")),
    # Duplicated answer tokens (same word repeated consecutively)
    ("duplicated_token", re.compile(r"\b(\w{2,})\s+\1\b", re.UNICODE)),
    # Malformed Unicode: replacement characters
    ("malformed_unicode", re.compile(r"\uFFFD")),
]


def check_bad_patterns(text: str, language_variety: str = "") -> List[str]:
    """Return list of matched bad-pattern names for *text*."""
    flagged: list[str] = []
    for name, pattern in BAD_PATTERNS:
        # Only apply language-specific patterns when relevant
        if name.startswith("hindi") and language_variety and language_variety != "hindi":
            continue
        if name.startswith("bengali") and language_variety and language_variety != "bengali":
            continue
        if pattern.search(text):
            flagged.append(name)
    return flagged


def is_candidate_too_long(text: str, max_length: int = 200) -> bool:
    """Return True if the candidate answer exceeds *max_length* characters."""
    return len(text.strip()) > max_length
