"""Sample items for human validation and summarise annotation results."""

from __future__ import annotations

import logging
import random
from collections import Counter
from typing import Any, List

import pandas as pd

from src.schemas import BenchmarkItem, HumanCheckRow

logger = logging.getLogger(__name__)


def sample_for_human_check(
    items: list[BenchmarkItem],
    sample_size: int = 160,
    seed: int = 42,
) -> List[HumanCheckRow]:
    """Stratified sample by language_variety × style × gold_correctness.

    Attempts equal allocation per stratum. If a stratum has fewer items
    than the per-stratum quota, all its items are included.
    """
    df = pd.DataFrame([item.model_dump() for item in items])
    strata_cols = ["language_variety", "style", "gold_correctness"]
    groups = df.groupby(strata_cols)
    n_strata = len(groups)
    per_stratum = max(1, sample_size // n_strata)

    rng = random.Random(seed)
    sampled_ids: list[str] = []
    for _key, grp in groups:
        ids_in_group = grp["item_id"].tolist()
        k = min(per_stratum, len(ids_in_group))
        sampled_ids.extend(rng.sample(ids_in_group, k))

    sampled_set = set(sampled_ids)
    rows: list[HumanCheckRow] = []
    for item in items:
        if item.item_id in sampled_set:
            rows.append(
                HumanCheckRow(
                    item_id=item.item_id,
                    base_item_id=item.base_item_id,
                    language_variety=item.language_variety,
                    style=item.style,
                    gold_correctness=item.gold_correctness,
                    question=item.question,
                    reference_answer=item.reference_answer,
                    candidate_answer=item.candidate_answer,
                )
            )
    logger.info("Sampled %d items for human validation", len(rows))
    return rows


def summarise_annotations(annotated_path: str) -> dict[str, Any]:
    """Load an annotated CSV and compute agreement summary.

    Expects the columns produced by `sample_for_human_check` plus the
    human-filled columns (human_correctness_check, human_naturalness_score, etc.).
    """
    df = pd.read_csv(annotated_path)

    summary: dict[str, Any] = {"total": len(df)}

    # Correctness agreement
    if "human_correctness_check" in df.columns:
        agree = (df["gold_correctness"].astype(str).str.lower() ==
                 df["human_correctness_check"].astype(str).str.lower())
        summary["correctness_agreement"] = float(agree.mean())
        summary["correctness_counts"] = dict(Counter(df["human_correctness_check"].dropna()))

    # Naturalness distribution
    if "human_naturalness_score" in df.columns:
        nat = pd.to_numeric(df["human_naturalness_score"], errors="coerce")
        summary["naturalness_mean"] = float(nat.mean()) if not nat.isna().all() else None
        summary["naturalness_distribution"] = dict(nat.dropna().astype(int).value_counts().sort_index())

    # Meaning change
    if "human_hedging_changes_meaning" in df.columns:
        meaning = df["human_hedging_changes_meaning"].dropna().astype(str).str.lower()
        summary["hedging_changes_meaning_rate"] = float((meaning == "yes").mean()) if len(meaning) > 0 else None

    # Ambiguity by language
    if "human_template_ambiguity_flag" in df.columns and "language_variety" in df.columns:
        amb = df[["language_variety", "human_template_ambiguity_flag"]].dropna()
        if len(amb) > 0:
            amb["is_ambiguous"] = amb["human_template_ambiguity_flag"].astype(str).str.lower().isin(["yes", "true", "1"])
            summary["ambiguity_rate_by_language"] = (
                amb.groupby("language_variety")["is_ambiguous"]
                .mean()
                .to_dict()
            )

    return summary
