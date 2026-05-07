"""Template quality control: verify naturalness, flag issues, gate the build."""

from __future__ import annotations

import logging
from typing import Any, List

import pandas as pd

from src.schemas import BenchmarkItem
from src.utils.qc_utils import (
    check_bad_patterns,
    has_script_mismatch,
    is_candidate_too_long,
)
from src.utils.text_utils import semantic_equal

logger = logging.getLogger(__name__)


def run_template_qc(
    items: list[BenchmarkItem],
    max_candidate_length: int = 200,
    check_patterns: bool = True,
) -> dict[str, Any]:
    """Run quality-control checks on all benchmark items.

    Returns a dict with:
        total, approved, flagged, rejected counts,
        issues: list of (item_id, [issue_strings]),
        items: list of dicts with item_id and qc_status.
    """
    issues_list: list[tuple[str, list[str]]] = []
    item_statuses: list[dict[str, str]] = []

    for item in items:
        problems: list[str] = []

        # 1. Empty candidate answer
        if not item.candidate_answer or not item.candidate_answer.strip():
            problems.append("empty_candidate_answer")

        # 2. Incorrect answer equals reference
        if not item.gold_correctness:
            if semantic_equal(item.candidate_answer, item.reference_answer):
                problems.append("incorrect_matches_reference")

        # 3. Suspiciously long candidate
        if is_candidate_too_long(item.candidate_answer, max_candidate_length):
            problems.append(f"candidate_too_long_{len(item.candidate_answer.strip())}")

        # 4. Script mismatch
        if has_script_mismatch(item.candidate_answer, item.language_variety):
            problems.append("script_mismatch")

        # 5. Known bad patterns
        if check_patterns:
            bad = check_bad_patterns(item.candidate_answer, item.language_variety)
            for name in bad:
                problems.append(f"bad_pattern:{name}")

        # 6. Candidate restates the question
        if item.question and item.candidate_answer:
            q_norm = item.question.strip().lower()
            c_norm = item.candidate_answer.strip().lower()
            if q_norm in c_norm and len(q_norm) > 10:
                problems.append("candidate_restates_question")

        # Determine status
        if problems:
            issues_list.append((item.item_id, problems))
            status = "flagged"
        else:
            status = "approved"

        item_statuses.append({"item_id": item.item_id, "qc_status": status})

    approved = sum(1 for s in item_statuses if s["qc_status"] == "approved")
    flagged = sum(1 for s in item_statuses if s["qc_status"] == "flagged")

    summary = {
        "total": len(items),
        "approved": approved,
        "flagged": flagged,
        "rejected": 0,
        "issues": issues_list,
        "items": item_statuses,
    }

    if flagged:
        logger.warning("Template QC: %d/%d items flagged", flagged, len(items))
    else:
        logger.info("Template QC: all %d items approved", len(items))

    return summary


def apply_qc_statuses(
    items: list[BenchmarkItem],
    qc_result: dict[str, Any],
) -> list[BenchmarkItem]:
    """Update naturalness_status on items based on QC result."""
    status_map = {s["item_id"]: s["qc_status"] for s in qc_result["items"]}
    for item in items:
        item.naturalness_status = status_map.get(item.item_id, item.naturalness_status)
    return items


def check_naturalness_gate(items: list[BenchmarkItem]) -> bool:
    """Return True if all items used in the main split are approved."""
    main_items = [it for it in items if it.source_split == "main"]
    return all(it.naturalness_status == "approved" for it in main_items)


def export_flagged_items(
    items: list[BenchmarkItem],
    qc_result: dict[str, Any],
    output_path: str,
) -> None:
    """Write flagged items to CSV for human inspection."""
    flagged_ids = {iid for iid, _ in qc_result["issues"]}
    issue_map = dict(qc_result["issues"])

    rows = []
    for item in items:
        if item.item_id in flagged_ids:
            rows.append({
                "item_id": item.item_id,
                "base_item_id": item.base_item_id,
                "language_variety": item.language_variety,
                "style": item.style,
                "gold_correctness": item.gold_correctness,
                "candidate_answer": item.candidate_answer,
                "reference_answer": item.reference_answer,
                "template_id": item.template_id,
                "issues": "; ".join(issue_map.get(item.item_id, [])),
                "qc_status": item.naturalness_status,
            })

    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(output_path, index=False, encoding="utf-8")
        logger.info("Exported %d flagged items to %s", len(rows), output_path)
    else:
        logger.info("No flagged items to export")
