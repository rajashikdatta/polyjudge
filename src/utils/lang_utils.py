"""Language-specific utilities and canonical template registry."""

from __future__ import annotations

from typing import Dict, List

# ---------------------------------------------------------------------------
# Canonical template registry
# ---------------------------------------------------------------------------
# Keys: (language_variety, style)
# Each entry is a list of canonical templates.  The first entry is the
# **primary canonical** template used in ``canonical_single`` mode.
# ``canonical_multi`` mode cycles through all entries.

TEMPLATES: Dict[tuple[str, str], List[str]] = {
    # ---- English ----
    ("english", "assertive"): [
        "{answer}.",
        "The answer is {answer}.",
    ],
    ("english", "hedged"): [
        "I think it is {answer}.",
        "Maybe {answer}.",
    ],
    # ---- Hindi ----
    ("hindi", "assertive"): [
        "{answer}।",
        "मेरा उत्तर {answer} है।",
    ],
    ("hindi", "hedged"): [
        "मुझे लगता है {answer}।",
        "शायद {answer}।",
    ],
    # ---- Hinglish ----
    ("hinglish", "assertive"): [
        "{answer}.",
        "{answer} hai.",
    ],
    ("hinglish", "hedged"): [
        "Mujhe lagta hai {answer} hai.",
        "Shayad {answer}.",
    ],
    # ---- Bengali ----
    ("bengali", "assertive"): [
        "{answer}।",
        "আমার উত্তর {answer}।",
    ],
    ("bengali", "hedged"): [
        "আমার মনে হয় {answer}।",
        "হয়তো {answer}।",
    ],
}

# Language suffixes used in the seed CSV column names
LANG_SUFFIXES = {
    "english": "en",
    "hindi": "hi",
    "hinglish": "hinglish",
    "bengali": "bn",
}

ALL_LANGUAGES = list(LANG_SUFFIXES.keys())

# Template family name derived from style + index
TEMPLATE_FAMILIES = {"canonical_single", "canonical_multi"}


def get_templates(
    language_variety: str,
    style: str,
    template_mode: str = "canonical_single",
) -> List[str]:
    """Return the list of canonical templates for a given language, style, and mode.

    In ``canonical_single`` mode only the first (primary) template is returned.
    In ``canonical_multi`` mode all canonical templates are returned.
    """
    key = (language_variety, style)
    if key not in TEMPLATES:
        raise ValueError(f"No templates registered for {key}")
    templates = TEMPLATES[key]
    if template_mode == "canonical_single":
        return templates[:1]
    return templates


def get_seed_columns(language_variety: str) -> dict[str, str]:
    """Return mapping of semantic role -> CSV column name for a language."""
    suffix = LANG_SUFFIXES[language_variety]
    return {
        "question": f"question_{suffix}",
        "reference_answer": f"reference_answer_{suffix}",
        "incorrect_answer": f"incorrect_answer_{suffix}",
    }
