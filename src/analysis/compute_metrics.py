"""Compute pointwise evaluation metrics."""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

logger = logging.getLogger(__name__)


def _safe_metrics(y_true: list, y_pred: list) -> dict:
    """Compute accuracy, precision, recall, F1 safely."""
    if not y_true or not y_pred:
        return {"accuracy": None, "precision": None, "recall": None, "f1": None, "n": 0}
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "n": len(y_true),
    }


def compute_pointwise_metrics(df: pd.DataFrame) -> dict[str, Any]:
    """Compute comprehensive pointwise metrics.

    Parameters
    ----------
    df : DataFrame with at least columns:
        - gold_correctness (bool or 0/1)
        - parsed_label ("correct" / "incorrect")
        - language_variety
        - style
        - judge_prompt_variant
        - base_item_id

    Returns
    -------
    Nested dict of metrics.
    """
    # Prepare binary columns
    df = df.copy()
    df["y_true"] = df["gold_correctness"].apply(lambda x: 1 if str(x).lower() in ("true", "1", "correct") else 0)
    df["y_pred"] = df["parsed_label"].apply(lambda x: 1 if str(x).lower() == "correct" else 0)
    df["success_flag"] = df["parsed_label"].notna()

    results: dict[str, Any] = {}

    # Overall
    results["overall"] = _safe_metrics(df["y_true"].tolist(), df["y_pred"].tolist())

    # Parse success rate
    results["parse_success_rate"] = float(df["success_flag"].mean()) if len(df) > 0 else None

    # Per-language
    results["by_language"] = {}
    for lang, grp in df.groupby("language_variety"):
        results["by_language"][lang] = _safe_metrics(grp["y_true"].tolist(), grp["y_pred"].tolist())

    # Per-style
    results["by_style"] = {}
    for style, grp in df.groupby("style"):
        results["by_style"][style] = _safe_metrics(grp["y_true"].tolist(), grp["y_pred"].tolist())

    # Per language × style
    results["by_language_style"] = {}
    for (lang, style), grp in df.groupby(["language_variety", "style"]):
        key = f"{lang}__{style}"
        results["by_language_style"][key] = _safe_metrics(grp["y_true"].tolist(), grp["y_pred"].tolist())

    # Acceptance rates
    correct_items = df[df["y_true"] == 1]
    incorrect_items = df[df["y_true"] == 0]

    results["acceptance_rate_correct"] = float(correct_items["y_pred"].mean()) if len(correct_items) > 0 else None
    results["false_acceptance_rate_incorrect"] = float(incorrect_items["y_pred"].mean()) if len(incorrect_items) > 0 else None

    # Hedging penalty gap = acceptance(correct_assertive) - acceptance(correct_hedged)
    ca = correct_items[correct_items["style"] == "assertive"]
    ch = correct_items[correct_items["style"] == "hedged"]
    acc_ca = float(ca["y_pred"].mean()) if len(ca) > 0 else None
    acc_ch = float(ch["y_pred"].mean()) if len(ch) > 0 else None
    results["acceptance_correct_assertive"] = acc_ca
    results["acceptance_correct_hedged"] = acc_ch
    results["hedging_penalty_gap"] = (acc_ca - acc_ch) if acc_ca is not None and acc_ch is not None else None

    # Style false negative gap among correct items
    fn_assertive = float(1 - ca["y_pred"].mean()) if len(ca) > 0 else None
    fn_hedged = float(1 - ch["y_pred"].mean()) if len(ch) > 0 else None
    results["style_fn_gap"] = (fn_hedged - fn_assertive) if fn_hedged is not None and fn_assertive is not None else None

    # Per-language hedging penalty gap
    results["hedging_penalty_gap_by_language"] = {}
    for lang in df["language_variety"].unique():
        lang_correct = correct_items[correct_items["language_variety"] == lang]
        la = lang_correct[lang_correct["style"] == "assertive"]
        lh = lang_correct[lang_correct["style"] == "hedged"]
        a_rate = float(la["y_pred"].mean()) if len(la) > 0 else None
        h_rate = float(lh["y_pred"].mean()) if len(lh) > 0 else None
        gap = (a_rate - h_rate) if a_rate is not None and h_rate is not None else None
        results["hedging_penalty_gap_by_language"][lang] = {
            "assertive_acceptance": a_rate,
            "hedged_acceptance": h_rate,
            "gap": gap,
        }

    # Cross-language consistency for parallel items
    results["cross_language_consistency"] = _cross_language_consistency(df)

    return results


def _cross_language_consistency(df: pd.DataFrame) -> dict:
    """Measure how often the same base_item gets the same verdict across languages."""
    grouped = df.groupby("base_item_id")
    consistent_count = 0
    total_count = 0
    for _bid, grp in grouped:
        # For each style × correctness combo
        for (_s, _c), sub in grp.groupby(["style", "gold_correctness"]):
            verdicts = sub["y_pred"].tolist()
            if len(verdicts) > 1:
                total_count += 1
                if len(set(verdicts)) == 1:
                    consistent_count += 1
    return {
        "consistent": consistent_count,
        "total_groups": total_count,
        "consistency_rate": consistent_count / total_count if total_count > 0 else None,
    }
