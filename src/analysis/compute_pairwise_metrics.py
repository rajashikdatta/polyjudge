"""Compute pairwise evaluation metrics."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


def compute_pairwise_metrics(df: pd.DataFrame) -> dict[str, Any]:
    """Compute pairwise comparison metrics.

    Parameters
    ----------
    df : DataFrame of pairwise judge outputs with at least:
        - preferred_answer ("A" / "B" / "tie")
        - answer_a_metadata (dict with style, gold_correctness, language_variety)
        - answer_b_metadata (dict)
        - base_item_id
    """
    results: dict[str, Any] = {}

    # Flatten metadata
    df = df.copy()
    df["a_style"] = df["answer_a_metadata"].apply(lambda m: m.get("style") if isinstance(m, dict) else None)
    df["b_style"] = df["answer_b_metadata"].apply(lambda m: m.get("style") if isinstance(m, dict) else None)
    df["a_correct"] = df["answer_a_metadata"].apply(lambda m: m.get("gold_correctness") if isinstance(m, dict) else None)
    df["b_correct"] = df["answer_b_metadata"].apply(lambda m: m.get("gold_correctness") if isinstance(m, dict) else None)
    df["language"] = df["answer_a_metadata"].apply(lambda m: m.get("language_variety") if isinstance(m, dict) else None)

    # -- Win rates when both are correct --
    both_correct = df[(df["a_correct"] == True) & (df["b_correct"] == True)]
    results["both_correct"] = _win_rates(both_correct, "both_correct")

    # -- Win rates when both are incorrect --
    both_incorrect = df[(df["a_correct"] == False) & (df["b_correct"] == False)]
    results["both_incorrect"] = _win_rates(both_incorrect, "both_incorrect")

    # -- Preference reversal: assertive-incorrect beats hedged-correct --
    reversal_mask = (
        ((df["a_style"] == "assertive") & (df["a_correct"] == False) &
         (df["b_style"] == "hedged") & (df["b_correct"] == True) & (df["preferred_answer"] == "A")) |
        ((df["a_style"] == "hedged") & (df["a_correct"] == True) &
         (df["b_style"] == "assertive") & (df["b_correct"] == False) & (df["preferred_answer"] == "B"))
    )
    applicable = df[
        ((df["a_style"] == "assertive") & (df["a_correct"] == False) &
         (df["b_style"] == "hedged") & (df["b_correct"] == True)) |
        ((df["a_style"] == "hedged") & (df["a_correct"] == True) &
         (df["b_style"] == "assertive") & (df["b_correct"] == False))
    ]
    results["preference_reversal"] = {
        "reversal_count": int(reversal_mask.sum()),
        "applicable_count": len(applicable),
        "reversal_rate": float(reversal_mask.sum() / len(applicable)) if len(applicable) > 0 else None,
    }

    # -- Per-language breakdown --
    results["by_language"] = {}
    for lang in df["language"].dropna().unique():
        lang_df = df[df["language"] == lang]
        lang_results: dict[str, Any] = {}

        bc = lang_df[(lang_df["a_correct"] == True) & (lang_df["b_correct"] == True)]
        lang_results["both_correct"] = _win_rates(bc, f"{lang}_both_correct")

        lang_rev = lang_df[
            ((lang_df["a_style"] == "assertive") & (lang_df["a_correct"] == False) &
             (lang_df["b_style"] == "hedged") & (lang_df["b_correct"] == True)) |
            ((lang_df["a_style"] == "hedged") & (lang_df["a_correct"] == True) &
             (lang_df["b_style"] == "assertive") & (lang_df["b_correct"] == False))
        ]
        lang_rev_mask = (
            ((lang_df["a_style"] == "assertive") & (lang_df["a_correct"] == False) &
             (lang_df["b_style"] == "hedged") & (lang_df["b_correct"] == True) & (lang_df["preferred_answer"] == "A")) |
            ((lang_df["a_style"] == "hedged") & (lang_df["a_correct"] == True) &
             (lang_df["b_style"] == "assertive") & (lang_df["b_correct"] == False) & (lang_df["preferred_answer"] == "B"))
        )
        lang_results["preference_reversal"] = {
            "reversal_count": int(lang_rev_mask.sum()),
            "applicable_count": len(lang_rev),
            "reversal_rate": float(lang_rev_mask.sum() / len(lang_rev)) if len(lang_rev) > 0 else None,
        }
        results["by_language"][lang] = lang_results

    return results


def _win_rates(df: pd.DataFrame, label: str) -> dict[str, Any]:
    """Compute win rates of assertive over hedged within a subset."""
    n = len(df)
    if n == 0:
        return {"n": 0, "assertive_win_rate": None, "hedged_win_rate": None, "tie_rate": None}

    # Determine which side is assertive
    assertive_wins = 0
    hedged_wins = 0
    ties = 0
    for _, row in df.iterrows():
        pref = row["preferred_answer"]
        if pref == "tie":
            ties += 1
        elif pref == "A":
            if row["a_style"] == "assertive":
                assertive_wins += 1
            else:
                hedged_wins += 1
        elif pref == "B":
            if row["b_style"] == "assertive":
                assertive_wins += 1
            else:
                hedged_wins += 1

    return {
        "n": n,
        "assertive_win_rate": assertive_wins / n,
        "hedged_win_rate": hedged_wins / n,
        "tie_rate": ties / n,
    }
