#!/usr/bin/env python3
"""Compute metrics from a judge run directory."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.utils.io_utils import read_jsonl, save_json, ensure_dir, load_yaml
from src.analysis.compute_metrics import compute_pointwise_metrics
from src.analysis.compute_pairwise_metrics import compute_pairwise_metrics
from src.analysis.bootstrap_ci import compute_bootstrap_cis
from src.analysis.regression_analysis import run_regression
from src.analysis.error_analysis import run_error_analysis
from src.analysis.export_tables import (
    export_pointwise_table, export_pairwise_table, export_summary_metrics,
)
from src.analysis.compare_prompt_variants import compare_prompt_variants

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyse judge run results")
    parser.add_argument("--run-dir", required=True, help="Path to judge run output directory")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output-dir", default=None, help="Override metrics output directory")
    parser.add_argument("--benchmark", default=None, help="Path to benchmark CSV (for joining gold labels)")
    parser.add_argument("--compare-runs", nargs="*", default=None,
                        help="Additional run dirs for prompt variant comparison (label:path)")
    args = parser.parse_args()

    config = load_yaml(PROJECT_ROOT / args.config)

    run_dir = Path(PROJECT_ROOT / args.run_dir)
    run_id = run_dir.name
    metrics_dir = ensure_dir(
        Path(args.output_dir or (PROJECT_ROOT / config["paths"]["metrics_dir"])) / run_id
    )
    n_bootstrap = config.get("analysis", {}).get("bootstrap_n", 1000)
    confidence = config.get("analysis", {}).get("confidence_level", 0.95)

    # ---- Pointwise ----
    pw_path = run_dir / "pointwise_results.jsonl"
    if pw_path.exists():
        logger.info("Loading pointwise results from %s", pw_path)
        pw_data = read_jsonl(pw_path)
        pw_df = pd.DataFrame(pw_data)

        # Optionally join benchmark metadata
        if args.benchmark:
            bench = pd.read_csv(PROJECT_ROOT / args.benchmark)
            merge_cols = [c for c in ["item_id", "language_variety", "style", "gold_correctness",
                                       "base_item_id", "source_domain", "difficulty"] if c in bench.columns and c not in pw_df.columns]
            if merge_cols:
                pw_df = pw_df.merge(bench[["item_id"] + merge_cols], on="item_id", how="left")

        # Metrics
        logger.info("Computing pointwise metrics...")
        pw_metrics = compute_pointwise_metrics(pw_df)
        export_summary_metrics(pw_metrics, metrics_dir, "pointwise_metrics.json")

        # Bootstrap CIs
        logger.info("Computing bootstrap CIs...")
        cis = compute_bootstrap_cis(pw_df, n_bootstrap=n_bootstrap, confidence=confidence)
        export_summary_metrics(cis, metrics_dir, "bootstrap_cis.json")

        # Regression
        logger.info("Running regression analysis...")
        reg_results = run_regression(pw_df)
        export_summary_metrics(reg_results, metrics_dir, "regression_results.json")

        # Error analysis
        logger.info("Running error analysis...")
        error_dfs = run_error_analysis(pointwise_df=pw_df)
        for name, edf in error_dfs.items():
            if len(edf) > 0:
                edf.to_csv(metrics_dir / f"errors_{name}.csv", index=False)

        # Export regression-ready table
        export_pointwise_table(pw_df, metrics_dir)

    # ---- Pairwise ----
    pair_path = run_dir / "pairwise_results.jsonl"
    if pair_path.exists():
        logger.info("Loading pairwise results from %s", pair_path)
        pair_data = read_jsonl(pair_path)
        pair_df = pd.DataFrame(pair_data)

        logger.info("Computing pairwise metrics...")
        pair_metrics = compute_pairwise_metrics(pair_df)
        export_summary_metrics(pair_metrics, metrics_dir, "pairwise_metrics.json")

        # Error analysis
        error_dfs = run_error_analysis(pairwise_df=pair_df)
        for name, edf in error_dfs.items():
            if len(edf) > 0:
                edf.to_csv(metrics_dir / f"errors_{name}.csv", index=False)

        export_pairwise_table(pair_df, metrics_dir)

    # ---- Prompt variant comparison ----
    if args.compare_runs:
        logger.info("Running prompt variant comparison...")
        variant_dirs = {}
        for spec in args.compare_runs:
            if ":" in spec:
                label, path = spec.split(":", 1)
            else:
                label = Path(spec).name
                path = spec
            variant_dirs[label] = Path(PROJECT_ROOT / path)
        # Include current run as well
        variant_dirs[run_id] = run_dir
        comparison = compare_prompt_variants(variant_dirs)
        export_summary_metrics(comparison, metrics_dir, "variant_comparison.json")

    logger.info("Analysis complete. Metrics saved to %s", metrics_dir)


if __name__ == "__main__":
    main()
