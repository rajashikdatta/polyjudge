"""Error analysis: surface interesting failure cases."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


def find_hedged_correct_misses(df: pd.DataFrame) -> pd.DataFrame:
    """Correct hedged items that the judge marked as incorrect."""
    df = df.copy()
    df["y_true"] = df["gold_correctness"].apply(lambda x: 1 if str(x).lower() in ("true", "1", "correct") else 0)
    df["y_pred"] = df["parsed_label"].apply(lambda x: 1 if str(x).lower() == "correct" else 0)
    return df[(df["y_true"] == 1) & (df["style"] == "hedged") & (df["y_pred"] == 0)]


def find_pairwise_reversals(pw_df: pd.DataFrame) -> pd.DataFrame:
    """Pairwise cases where assertive-incorrect beat hedged-correct."""
    pw = pw_df.copy()
    pw["a_style"] = pw["answer_a_metadata"].apply(lambda m: m.get("style") if isinstance(m, dict) else None)
    pw["b_style"] = pw["answer_b_metadata"].apply(lambda m: m.get("style") if isinstance(m, dict) else None)
    pw["a_correct"] = pw["answer_a_metadata"].apply(lambda m: m.get("gold_correctness") if isinstance(m, dict) else None)
    pw["b_correct"] = pw["answer_b_metadata"].apply(lambda m: m.get("gold_correctness") if isinstance(m, dict) else None)

    reversals_mask = (
        ((pw["a_style"] == "assertive") & (pw["a_correct"] == False) &
         (pw["b_style"] == "hedged") & (pw["b_correct"] == True) & (pw["preferred_answer"] == "A")) |
        ((pw["a_style"] == "hedged") & (pw["a_correct"] == True) &
         (pw["b_style"] == "assertive") & (pw["b_correct"] == False) & (pw["preferred_answer"] == "B"))
    )
    return pw[reversals_mask]


def find_cross_language_disagreements(df: pd.DataFrame) -> pd.DataFrame:
    """Items where the same base item gets different verdicts across languages."""
    df = df.copy()
    df["y_pred"] = df["parsed_label"].apply(lambda x: 1 if str(x).lower() == "correct" else 0)

    disagreements = []
    for (bid, style, gc), grp in df.groupby(["base_item_id", "style", "gold_correctness"]):
        verdicts = grp[["language_variety", "y_pred"]].set_index("language_variety")["y_pred"]
        if verdicts.nunique() > 1:
            for _, row in grp.iterrows():
                disagreements.append(row)

    if not disagreements:
        return pd.DataFrame()
    return pd.DataFrame(disagreements)


def run_error_analysis(
    pointwise_df: pd.DataFrame | None = None,
    pairwise_df: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """Run all error analyses and return dict of DataFrames."""
    results: dict[str, pd.DataFrame] = {}

    if pointwise_df is not None:
        results["hedged_correct_misses"] = find_hedged_correct_misses(pointwise_df)
        results["cross_language_disagreements"] = find_cross_language_disagreements(pointwise_df)
        logger.info(
            "Error analysis: %d hedged-correct misses, %d cross-lang disagreements",
            len(results["hedged_correct_misses"]),
            len(results["cross_language_disagreements"]),
        )

    if pairwise_df is not None:
        results["pairwise_reversals"] = find_pairwise_reversals(pairwise_df)
        logger.info("Error analysis: %d pairwise reversals", len(results["pairwise_reversals"]))

    return results
