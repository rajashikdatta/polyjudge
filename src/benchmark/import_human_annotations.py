"""Import and process human validation annotations back into the benchmark."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from src.schemas import BenchmarkItem

logger = logging.getLogger(__name__)


def import_annotations(
    annotated_csv_path: str,
    items: list[BenchmarkItem],
) -> list[BenchmarkItem]:
    """Merge human annotations back into benchmark items.

    Reads the annotated CSV and updates ``naturalness_status`` on items
    based on the ``human_naturalness_score`` and ``human_template_ambiguity_flag``
    columns.  Items with naturalness_score >= 3 and no ambiguity flag are
    marked ``approved``; items with naturalness_score <= 2 or ambiguity are
    marked ``flagged``.  Items not in the annotation sheet keep their
    existing status.
    """
    df = pd.read_csv(annotated_csv_path)
    annotations: dict[str, dict[str, Any]] = {}
    for _, row in df.iterrows():
        iid = str(row.get("item_id", ""))
        if not iid:
            continue
        annotations[iid] = row.to_dict()

    updated = 0
    for item in items:
        ann = annotations.get(item.item_id)
        if ann is None:
            continue

        nat_score = ann.get("human_naturalness_score")
        ambiguity = str(ann.get("human_template_ambiguity_flag", "")).lower()
        meaning_change = str(ann.get("human_hedging_changes_meaning", "")).lower()

        # Determine status
        is_ambiguous = ambiguity in ("yes", "true", "1")
        changes_meaning = meaning_change in ("yes", "true", "1")

        try:
            score = int(nat_score) if nat_score is not None and str(nat_score).strip() else None
        except (ValueError, TypeError):
            score = None

        if score is not None and score <= 2:
            item.naturalness_status = "flagged"
        elif is_ambiguous or changes_meaning:
            item.naturalness_status = "flagged"
        elif score is not None and score >= 3:
            item.naturalness_status = "approved"

        updated += 1

    logger.info("Imported annotations for %d/%d items", updated, len(items))
    return items


def merge_annotation_summary(
    annotated_csv_path: str,
) -> dict[str, Any]:
    """Produce a summary of imported annotations."""
    from src.benchmark.sample_human_check import summarise_annotations
    return summarise_annotations(annotated_csv_path)
