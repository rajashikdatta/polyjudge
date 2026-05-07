"""Build seed templates — helper that wraps the template registry."""

from __future__ import annotations

import logging
from typing import List

from src.utils.lang_utils import get_templates

logger = logging.getLogger(__name__)


def list_all_templates(template_mode: str = "canonical_multi") -> dict[tuple[str, str], List[str]]:
    """Return the full template registry for inspection."""
    from src.utils.lang_utils import TEMPLATES, ALL_LANGUAGES
    result: dict[tuple[str, str], List[str]] = {}
    for lang in ALL_LANGUAGES:
        for style in ("assertive", "hedged"):
            key = (lang, style)
            result[key] = get_templates(lang, style, template_mode)
    return result


def render_candidate(
    answer: str,
    language_variety: str,
    style: str,
    template_idx: int,
    template_mode: str = "canonical_single",
) -> tuple[str, str]:
    """Fill a template and return (rendered_text, template_id).

    template_idx is taken modulo the number of available templates
    so it never goes out of range.
    """
    templates = get_templates(language_variety, style, template_mode)
    idx = template_idx % len(templates)
    template_str = templates[idx]
    rendered = template_str.format(answer=answer)
    template_id = f"{language_variety}_{style}_t{idx}"
    return rendered, template_id
