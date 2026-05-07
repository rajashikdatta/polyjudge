"""Validate an expanded benchmark for data-quality issues."""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any, List

import pandas as pd

from src.schemas import BenchmarkItem, LanguageVariety, Style
from src.utils.text_utils import semantic_equal

logger = logging.getLogger(__name__)


def validate_item(item: BenchmarkItem) -> List[str]:
    """Return list of issue strings for a single item (empty == OK)."""
    issues: list[str] = []

    # Required fields must not be empty
    for field in ("item_id", "question", "reference_answer", "candidate_answer"):
        val = getattr(item, field, None)
        if not val or not str(val).strip():
            issues.append(f"empty_{field}")

    # Language variety must be valid
    try:
        LanguageVariety(item.language_variety)
    except ValueError:
        issues.append(f"invalid_language_variety={item.language_variety}")

    # Style must be valid
    try:
        Style(item.style)
    except ValueError:
        issues.append(f"invalid_style={item.style}")

    # Incorrect items should not accidentally match the reference
    if not item.gold_correctness:
        if semantic_equal(item.candidate_answer, item.reference_answer):
            issues.append("incorrect_item_matches_reference")

    # Template not approved
    if item.naturalness_status not in ("approved", "pending"):
        issues.append(f"template_not_approved={item.naturalness_status}")

    return issues


def validate_benchmark(items: list[BenchmarkItem]) -> dict[str, Any]:
    """Validate all items and return a comprehensive report.

    Returns
    -------
    dict with keys:
        total, valid, flagged, rejected,
        issues: list of (item_id, [issue_strings]),
        by_language, by_style, by_correctness, by_template_family,
        duplicate_item_ids, duplicate_semantic_rows
    """
    flagged: list[tuple[str, list[str]]] = []
    for item in items:
        problems = validate_item(item)
        if problems:
            flagged.append((item.item_id, problems))

    # Duplicate item_id check
    id_counts = Counter(it.item_id for it in items)
    duplicate_ids = {iid: cnt for iid, cnt in id_counts.items() if cnt > 1}

    # Duplicate semantic row check (base_item_id + lang + style + correctness)
    semantic_keys = Counter(
        (it.base_item_id, it.language_variety, it.style, it.gold_correctness)
        for it in items
    )
    duplicate_semantic = {str(k): v for k, v in semantic_keys.items() if v > 1}

    if duplicate_ids:
        for dup_id in duplicate_ids:
            flagged.append((dup_id, [f"duplicate_item_id_count={duplicate_ids[dup_id]}"]))

    # Composition counts
    df = pd.DataFrame([it.model_dump() for it in items])
    for col in ("language_variety", "style"):
        if col in df.columns:
            df[col] = df[col].apply(lambda x: x.value if hasattr(x, "value") else str(x))

    by_language = dict(df["language_variety"].value_counts()) if "language_variety" in df.columns else {}
    by_style = dict(df["style"].value_counts()) if "style" in df.columns else {}
    by_correctness = dict(df["gold_correctness"].value_counts()) if "gold_correctness" in df.columns else {}
    by_template_family = dict(df["template_family"].value_counts()) if "template_family" in df.columns else {}

    rejected_count = sum(
        1 for it in items if it.naturalness_status == "rejected"
    )

    summary: dict[str, Any] = {
        "total": len(items),
        "valid": len(items) - len(flagged),
        "flagged": len(flagged),
        "rejected": rejected_count,
        "issues": flagged,
        "by_language": {str(k): int(v) for k, v in by_language.items()},
        "by_style": {str(k): int(v) for k, v in by_style.items()},
        "by_correctness": {str(k): int(v) for k, v in by_correctness.items()},
        "by_template_family": {str(k): int(v) for k, v in by_template_family.items()},
        "duplicate_item_ids": duplicate_ids,
        "duplicate_semantic_rows": duplicate_semantic,
    }

    if flagged:
        logger.warning(
            "Benchmark validation: %d/%d items flagged", len(flagged), len(items)
        )
    else:
        logger.info("Benchmark validation: all %d items passed", len(items))
    return summary
