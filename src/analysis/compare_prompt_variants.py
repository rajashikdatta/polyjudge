"""Compare metrics across prompt variants (base, debiased_rubric, checklist)."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from src.analysis.compute_metrics import compute_pointwise_metrics

logger = logging.getLogger(__name__)


def compare_prompt_variants(
    results_by_variant: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    """Compare pointwise metrics across prompt variants.

    Parameters
    ----------
    results_by_variant : dict mapping prompt variant name to its results DataFrame.
        Each DataFrame should have the standard pointwise result columns.

    Returns
    -------
    Dict with per-variant metrics and a comparison summary.
    """
    comparison: dict[str, Any] = {"variants": {}}

    for variant, df in results_by_variant.items():
        metrics = compute_pointwise_metrics(df)
        comparison["variants"][variant] = metrics

    # Comparative summary
    summary: dict[str, Any] = {}
    variants = sorted(comparison["variants"].keys())
    for variant in variants:
        m = comparison["variants"][variant]
        summary[variant] = {
            "accuracy": m.get("overall", {}).get("accuracy"),
            "hedging_penalty_gap": m.get("hedging_penalty_gap"),
            "acceptance_correct_assertive": m.get("acceptance_correct_assertive"),
            "acceptance_correct_hedged": m.get("acceptance_correct_hedged"),
            "style_fn_gap": m.get("style_fn_gap"),
            "cross_language_consistency": m.get("cross_language_consistency", {}).get("consistency_rate"),
        }

    comparison["summary"] = summary

    # Best variant by smallest hedging gap
    gaps = {
        v: abs(s.get("hedging_penalty_gap") or float("inf"))
        for v, s in summary.items()
    }
    comparison["best_by_hedging_gap"] = min(gaps, key=gaps.get) if gaps else None  # type: ignore[arg-type]

    # Best variant by accuracy
    accs = {
        v: s.get("accuracy") or 0
        for v, s in summary.items()
    }
    comparison["best_by_accuracy"] = max(accs, key=accs.get) if accs else None  # type: ignore[arg-type]

    logger.info("Prompt variant comparison: %s", summary)
    return comparison


def load_variant_results(
    run_dirs: dict[str, str],
) -> dict[str, pd.DataFrame]:
    """Load pointwise JSONL results from multiple run directories.

    Parameters
    ----------
    run_dirs : dict mapping variant name to run directory path.

    Returns
    -------
    Dict mapping variant name to results DataFrame.
    """
    from src.utils.io_utils import read_jsonl

    results: dict[str, pd.DataFrame] = {}
    for variant, run_dir in run_dirs.items():
        from pathlib import Path
        pw_path = Path(run_dir) / "pointwise_results.jsonl"
        if pw_path.exists():
            data = read_jsonl(pw_path)
            results[variant] = pd.DataFrame(data)
            logger.info("Loaded %d results for variant '%s'", len(data), variant)
        else:
            logger.warning("No pointwise results found for variant '%s' at %s", variant, pw_path)
    return results
