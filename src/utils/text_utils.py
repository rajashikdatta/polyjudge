"""Text processing utilities."""

from __future__ import annotations

import re
import unicodedata


def normalize_whitespace(text: str) -> str:
    """Collapse runs of whitespace into single spaces and strip."""
    return re.sub(r"\s+", " ", text).strip()


def strip_punctuation(text: str) -> str:
    """Remove leading/trailing punctuation (Unicode-aware)."""
    return text.strip().strip(".,;:!?।॥।")


def normalize_unicode(text: str) -> str:
    """Apply NFC normalization."""
    return unicodedata.normalize("NFC", text)


def safe_lower(text: str) -> str:
    """Lowercase for comparison. Keeps script chars intact."""
    return text.lower()


def semantic_equal(a: str, b: str) -> bool:
    """Loose semantic equality: normalize, lowercase, strip punctuation."""
    a_norm = safe_lower(normalize_whitespace(strip_punctuation(normalize_unicode(a))))
    b_norm = safe_lower(normalize_whitespace(strip_punctuation(normalize_unicode(b))))
    return a_norm == b_norm
