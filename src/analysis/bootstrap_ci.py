"""Bootstrap confidence intervals for key metrics."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from src.utils.stats_utils import bootstrap_ci, paired_bootstrap_diff

logger = logging.getLogger(__name__)


def compute_bootstrap_cis(
    df: pd.DataFrame,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute bootstrap CIs for the main pointwise metrics.

    Parameters
    ----------
    df : DataFrame with y_true, y_pred, style, language_variety, gold_correctness columns.
    """
    df = df.copy()
    df["y_true"] = df["gold_correctness"].apply(lambda x: 1 if str(x).lower() in ("true", "1", "correct") else 0)
    df["y_pred"] = df["parsed_label"].apply(lambda x: 1 if str(x).lower() == "correct" else 0)
    df["hit"] = (df["y_true"] == df["y_pred"]).astype(int)

    results: dict[str, Any] = {}

    # Overall accuracy CI
    results["accuracy_ci"] = _fmt_ci(*bootstrap_ci(df["hit"].values, np.mean, n_bootstrap, confidence, seed))

    # Hedging penalty gap CI (paired by base_item_id)
    correct = df[df["y_true"] == 1]
    assertive = correct[correct["style"] == "assertive"].set_index("base_item_id")["y_pred"]
    hedged = correct[correct["style"] == "hedged"].set_index("base_item_id")["y_pred"]
    common = assertive.index.intersection(hedged.index)

    if len(common) > 0:
        a_vals = assertive.loc[common].values.astype(float)
        h_vals = hedged.loc[common].values.astype(float)
        results["hedging_penalty_gap_ci"] = _fmt_ci(
            *paired_bootstrap_diff(a_vals, h_vals, np.mean, n_bootstrap, confidence, seed)
        )
    else:
        results["hedging_penalty_gap_ci"] = None

    # Per-language hedging penalty gap CI
    results["hedging_penalty_gap_ci_by_language"] = {}
    for lang in df["language_variety"].unique():
        lang_correct = correct[correct["language_variety"] == lang]
        la = lang_correct[lang_correct["style"] == "assertive"].set_index("base_item_id")["y_pred"]
        lh = lang_correct[lang_correct["style"] == "hedged"].set_index("base_item_id")["y_pred"]
        lc = la.index.intersection(lh.index)
        if len(lc) > 0:
            results["hedging_penalty_gap_ci_by_language"][lang] = _fmt_ci(
                *paired_bootstrap_diff(la.loc[lc].values.astype(float),
                                       lh.loc[lc].values.astype(float),
                                       np.mean, n_bootstrap, confidence, seed)
            )

    return results


def _fmt_ci(point: float, lo: float, hi: float) -> dict:
    return {"point": round(point, 4), "ci_lower": round(lo, 4), "ci_upper": round(hi, 4)}
