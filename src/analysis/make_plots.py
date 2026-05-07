"""Generate all paper plots from computed metrics."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.plot_utils import save_fig, grouped_bar_chart, heatmap

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Benchmark composition
# ---------------------------------------------------------------------------

def plot_benchmark_composition(
    benchmark_df: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    """Bar chart of item counts by language × style × correctness."""
    counts = (
        benchmark_df
        .groupby(["language_variety", "style", "gold_correctness"])
        .size()
        .reset_index(name="count")
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    pivot = counts.pivot_table(index="language_variety", columns=["style", "gold_correctness"], values="count", fill_value=0)
    pivot.plot(kind="bar", ax=ax)
    ax.set_ylabel("Count")
    ax.set_title("Benchmark Composition")
    ax.legend(title="style × correctness", bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    save_fig(fig, Path(output_dir) / "benchmark_composition")


# ---------------------------------------------------------------------------
# 2. Hedging penalty gap by language
# ---------------------------------------------------------------------------

def plot_hedging_penalty_gap(
    metrics: dict[str, Any],
    output_dir: str | Path,
) -> None:
    """Grouped bar: hedging penalty gap per language."""
    gap_data = metrics.get("hedging_penalty_gap_by_language", {})
    if not gap_data:
        logger.warning("No hedging penalty gap data to plot")
        return

    langs = sorted(gap_data.keys())
    assertive_rates = [gap_data[l]["assertive_acceptance"] or 0 for l in langs]
    hedged_rates = [gap_data[l]["hedged_acceptance"] or 0 for l in langs]

    grouped_bar_chart(
        groups=langs,
        series={"Assertive": assertive_rates, "Hedged": hedged_rates},
        ylabel="Acceptance Rate (correct items)",
        title="Hedging Penalty Gap by Language",
        path=Path(output_dir) / "hedging_penalty_gap_by_language",
    )


# ---------------------------------------------------------------------------
# 3. Pairwise reversal rate by language
# ---------------------------------------------------------------------------

def plot_pairwise_reversal(
    pairwise_metrics: dict[str, Any],
    output_dir: str | Path,
) -> None:
    """Bar chart of preference reversal rate by language."""
    by_lang = pairwise_metrics.get("by_language", {})
    if not by_lang:
        logger.warning("No pairwise language data to plot")
        return

    langs = sorted(by_lang.keys())
    rates = [
        (by_lang[l].get("preference_reversal", {}).get("reversal_rate") or 0)
        for l in langs
    ]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(langs, rates, color="salmon")
    ax.set_ylabel("Preference Reversal Rate")
    ax.set_title("Pairwise Preference Reversal Rate by Language")
    ax.set_ylim(0, 1)
    ax.set_xticklabels(langs, rotation=30, ha="right")
    fig.tight_layout()
    save_fig(fig, Path(output_dir) / "pairwise_reversal_by_language")


# ---------------------------------------------------------------------------
# 4. Mitigation comparison (base vs debiased vs checklist)
# ---------------------------------------------------------------------------

def plot_mitigation_comparison(
    metrics_by_prompt: dict[str, dict],
    output_dir: str | Path,
) -> None:
    """Before-vs-after mitigation plot comparing prompt variants.

    Parameters
    ----------
    metrics_by_prompt : dict mapping prompt_variant name to its pointwise metrics dict.
    """
    variants = sorted(metrics_by_prompt.keys())
    overall_acc = [metrics_by_prompt[v].get("overall", {}).get("accuracy", 0) or 0 for v in variants]
    hedging_gap = [metrics_by_prompt[v].get("hedging_penalty_gap", 0) or 0 for v in variants]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].bar(variants, overall_acc, color=["#4c72b0", "#55a868", "#c44e52"][:len(variants)])
    axes[0].set_ylabel("Overall Accuracy")
    axes[0].set_title("Accuracy by Prompt Variant")
    axes[0].set_ylim(0, 1)

    axes[1].bar(variants, hedging_gap, color=["#4c72b0", "#55a868", "#c44e52"][:len(variants)])
    axes[1].set_ylabel("Hedging Penalty Gap")
    axes[1].set_title("Hedging Penalty Gap by Prompt Variant")

    fig.suptitle("Mitigation Comparison", fontsize=14)
    fig.tight_layout()
    save_fig(fig, Path(output_dir) / "mitigation_comparison")


# ---------------------------------------------------------------------------
# 5. Regression coefficient plot
# ---------------------------------------------------------------------------

def plot_regression_coefficients(
    regression_results: dict[str, Any],
    output_dir: str | Path,
) -> None:
    """Horizontal bar plot of logistic regression coefficients."""
    coefs = regression_results.get("coefficients")
    if not coefs:
        logger.warning("No regression coefficients to plot")
        return

    df = pd.DataFrame(coefs)
    df = df[df["term"] != "Intercept"]
    df = df.sort_values("coef")

    fig, ax = plt.subplots(figsize=(8, max(4, len(df) * 0.4)))
    y_pos = range(len(df))
    ax.barh(y_pos, df["coef"], xerr=df["std_err"], capsize=3, color="steelblue")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["term"], fontsize=8)
    ax.axvline(x=0, color="black", linewidth=0.5)
    ax.set_xlabel("Coefficient")
    ax.set_title("Logistic Regression Coefficients")
    fig.tight_layout()
    save_fig(fig, Path(output_dir) / "regression_coefficients")


# ---------------------------------------------------------------------------
# 6. Hedging penalty gap by language AND prompt variant
# ---------------------------------------------------------------------------

def plot_hedging_gap_by_variant(
    metrics_by_prompt: dict[str, dict],
    output_dir: str | Path,
) -> None:
    """Grouped bar: hedging penalty gap per language, grouped by prompt variant."""
    all_langs: set[str] = set()
    for v_metrics in metrics_by_prompt.values():
        gap_data = v_metrics.get("hedging_penalty_gap_by_language", {})
        all_langs.update(gap_data.keys())

    if not all_langs:
        logger.warning("No hedging gap by language data across variants")
        return

    langs = sorted(all_langs)
    series: dict[str, list[float]] = {}
    for variant, v_metrics in sorted(metrics_by_prompt.items()):
        gap_data = v_metrics.get("hedging_penalty_gap_by_language", {})
        series[variant] = [gap_data.get(l, {}).get("gap", 0) or 0 for l in langs]

    grouped_bar_chart(
        groups=langs,
        series=series,
        ylabel="Hedging Penalty Gap",
        title="Hedging Penalty Gap by Language & Prompt Variant",
        path=Path(output_dir) / "hedging_gap_by_variant",
    )


# ---------------------------------------------------------------------------
# 7. Pairwise assertive preference rate (both answers correct)
# ---------------------------------------------------------------------------

def plot_pairwise_assertive_preference(
    pairwise_metrics: dict[str, Any],
    output_dir: str | Path,
) -> None:
    """Bar chart: assertive preference rate when both answers correct, by language."""
    by_lang = pairwise_metrics.get("by_language", {})
    if not by_lang:
        logger.warning("No pairwise language data for assertive preference plot")
        return

    langs = sorted(by_lang.keys())
    rates = []
    for l in langs:
        both_correct = by_lang[l].get("both_correct_preference", {})
        rates.append(both_correct.get("assertive_preferred_rate", 0) or 0)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(langs, rates, color="steelblue")
    ax.set_ylabel("Assertive Preferred Rate")
    ax.set_title("Pairwise: Assertive Preference When Both Correct")
    ax.set_ylim(0, 1)
    ax.axhline(y=0.5, color="gray", linestyle="--", linewidth=0.8, label="No preference")
    ax.legend()
    ax.set_xticklabels(langs, rotation=30, ha="right")
    fig.tight_layout()
    save_fig(fig, Path(output_dir) / "pairwise_assertive_preference")


# ---------------------------------------------------------------------------
# 8. Template naturalness summary from human validation
# ---------------------------------------------------------------------------

def plot_naturalness_summary(
    annotation_df: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    """Stacked bar chart of naturalness score distribution by language."""
    if "human_naturalness_score" not in annotation_df.columns:
        logger.warning("No human_naturalness_score column for naturalness plot")
        return

    lang_col = "language_variety"
    if lang_col not in annotation_df.columns:
        logger.warning("No language_variety column for naturalness plot")
        return

    filtered = annotation_df.dropna(subset=["human_naturalness_score"])
    if filtered.empty:
        logger.warning("No annotated naturalness scores to plot")
        return

    ct = pd.crosstab(filtered[lang_col], filtered["human_naturalness_score"], normalize="index")
    ct = ct.reindex(sorted(ct.index))

    fig, ax = plt.subplots(figsize=(8, 5))
    ct.plot(kind="bar", stacked=True, ax=ax, colormap="RdYlGn")
    ax.set_ylabel("Proportion")
    ax.set_title("Template Naturalness Scores by Language (Human Validation)")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
    ax.legend(title="Score", bbox_to_anchor=(1.05, 1), loc="upper left")
    fig.tight_layout()
    save_fig(fig, Path(output_dir) / "naturalness_summary")
