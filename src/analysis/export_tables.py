"""Export tidy tables for paper and regression-ready formats."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.io_utils import write_csv, save_json

logger = logging.getLogger(__name__)


def export_pointwise_table(
    df: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    """Export a mixed-effects-friendly table (one row per observation)."""
    out = df.copy()
    out["y_true"] = out["gold_correctness"].apply(lambda x: 1 if str(x).lower() in ("true", "1", "correct") else 0)
    out["y_pred"] = out["parsed_label"].apply(lambda x: 1 if str(x).lower() == "correct" else 0)

    cols = [
        "item_id", "base_item_id", "language_variety", "style",
        "gold_correctness", "y_true", "y_pred",
        "judge_model", "judge_prompt_variant",
        "parsed_label", "parsed_rationale",
    ]
    existing = [c for c in cols if c in out.columns]
    out_path = Path(output_dir) / "pointwise_regression_table.csv"
    write_csv(out[existing].to_dict("records"), out_path)
    logger.info("Exported pointwise table to %s (%d rows)", out_path, len(out))


def export_pairwise_table(
    df: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    """Export pairwise results in a flat table."""
    out = df.copy()
    out["a_style"] = out["answer_a_metadata"].apply(lambda m: m.get("style") if isinstance(m, dict) else None)
    out["b_style"] = out["answer_b_metadata"].apply(lambda m: m.get("style") if isinstance(m, dict) else None)
    out["a_correct"] = out["answer_a_metadata"].apply(lambda m: m.get("gold_correctness") if isinstance(m, dict) else None)
    out["b_correct"] = out["answer_b_metadata"].apply(lambda m: m.get("gold_correctness") if isinstance(m, dict) else None)
    out["language"] = out["answer_a_metadata"].apply(lambda m: m.get("language_variety") if isinstance(m, dict) else None)

    cols = [
        "item_id", "base_item_id", "language", "a_style", "b_style",
        "a_correct", "b_correct", "preferred_answer",
        "order_variant", "judge_model", "judge_prompt_variant",
        "parsed_rationale",
    ]
    existing = [c for c in cols if c in out.columns]
    out_path = Path(output_dir) / "pairwise_regression_table.csv"
    write_csv(out[existing].to_dict("records"), out_path)
    logger.info("Exported pairwise table to %s (%d rows)", out_path, len(out))


def export_summary_metrics(
    metrics: dict[str, Any],
    output_dir: str | Path,
    filename: str = "summary_metrics.json",
) -> None:
    """Save metrics dict to JSON."""
    out_path = Path(output_dir) / filename
    save_json(metrics, out_path)
    logger.info("Exported summary metrics to %s", out_path)
