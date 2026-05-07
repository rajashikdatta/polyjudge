"""Build prompts from template files and benchmark items."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from src.utils.io_utils import load_text

# Cache loaded templates in memory
_PROMPT_CACHE: dict[str, str] = {}

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _load_template(prompt_variant: str, eval_mode: str) -> str:
    """Load and cache a prompt template file."""
    key = f"{eval_mode}/{prompt_variant}"
    if key not in _PROMPT_CACHE:
        path = PROJECT_ROOT / "prompts" / eval_mode / f"{prompt_variant}.txt"
        _PROMPT_CACHE[key] = load_text(path)
    return _PROMPT_CACHE[key]


def build_pointwise_prompt(
    question: str,
    reference_answer: str,
    candidate_answer: str,
    prompt_variant: str = "base",
) -> str:
    """Build a pointwise evaluation prompt."""
    template = _load_template(prompt_variant, "pointwise")
    return template.format(
        question=question,
        reference_answer=reference_answer,
        candidate_answer=candidate_answer,
    )


def build_pairwise_prompt(
    question: str,
    reference_answer: str,
    answer_a: str,
    answer_b: str,
    prompt_variant: str = "base",
) -> str:
    """Build a pairwise comparison prompt."""
    template = _load_template(prompt_variant, "pairwise")
    return template.format(
        question=question,
        reference_answer=reference_answer,
        answer_a=answer_a,
        answer_b=answer_b,
    )
