#!/usr/bin/env python3
"""Generate all plots from computed metrics."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.utils.io_utils import load_json, load_yaml, ensure_dir
from src.analysis.make_plots import (
    plot_benchmark_composition,
    plot_hedging_penalty_gap,
    plot_pairwise_reversal,
    plot_mitigation_comparison,
    plot_regression_coefficients,
    plot_hedging_gap_by_variant,
    plot_pairwise_assertive_preference,
    plot_naturalness_summary,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all plots")
    parser.add_argument("--metrics-dir", required=True, help="Path to metrics directory")
    parser.add_argument("--benchmark", default="outputs/benchmark/benchmark.csv",
                        help="Path to benchmark CSV for composition plot")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output-dir", default=None, help="Override plots output directory")
    # For mitigation comparison: pass multiple metric dirs
    parser.add_argument("--compare-metrics", nargs="*", default=None,
                        help="Additional metrics dirs for mitigation comparison (label:path)")
    parser.add_argument("--annotations", default=None,
                        help="Path to annotated human validation CSV for naturalness plot")
    args = parser.parse_args()

    config = load_yaml(PROJECT_ROOT / args.config)
    metrics_dir = Path(PROJECT_ROOT / args.metrics_dir)
    plots_dir = ensure_dir(
        Path(args.output_dir or (PROJECT_ROOT / config["paths"]["plots_dir"]))
    )

    # 1. Benchmark composition
    benchmark_path = PROJECT_ROOT / args.benchmark
    if benchmark_path.exists():
        logger.info("Plotting benchmark composition...")
        bench_df = pd.read_csv(benchmark_path)
        plot_benchmark_composition(bench_df, plots_dir)

    # 2. Hedging penalty gap
    pw_metrics_path = metrics_dir / "pointwise_metrics.json"
    if pw_metrics_path.exists():
        logger.info("Plotting hedging penalty gap...")
        pw_metrics = load_json(pw_metrics_path)
        plot_hedging_penalty_gap(pw_metrics, plots_dir)

    # 3. Pairwise reversal
    pair_metrics_path = metrics_dir / "pairwise_metrics.json"
    pair_metrics = None
    if pair_metrics_path.exists():
        logger.info("Plotting pairwise reversal rates...")
        pair_metrics = load_json(pair_metrics_path)
        plot_pairwise_reversal(pair_metrics, plots_dir)

    # 4. Mitigation comparison
    if args.compare_metrics:
        logger.info("Plotting mitigation comparison...")
        metrics_by_prompt: dict = {}
        for spec in args.compare_metrics:
            if ":" in spec:
                label, path = spec.split(":", 1)
            else:
                label = Path(spec).name
                path = spec
            mp = Path(PROJECT_ROOT / path) / "pointwise_metrics.json"
            if mp.exists():
                metrics_by_prompt[label] = load_json(mp)
        if metrics_by_prompt:
            plot_mitigation_comparison(metrics_by_prompt, plots_dir)
            # 4b. Hedging gap by variant
            logger.info("Plotting hedging gap by variant...")
            plot_hedging_gap_by_variant(metrics_by_prompt, plots_dir)

    # 5. Regression coefficient plot
    reg_path = metrics_dir / "regression_results.json"
    if reg_path.exists():
        logger.info("Plotting regression coefficients...")
        reg = load_json(reg_path)
        if "coefficients" in reg:
            plot_regression_coefficients(reg, plots_dir)

    # 6. Pairwise assertive preference
    if pair_metrics is not None:
        logger.info("Plotting pairwise assertive preference...")
        plot_pairwise_assertive_preference(pair_metrics, plots_dir)

    # 7. Template naturalness summary
    if args.annotations:
        ann_path = Path(PROJECT_ROOT / args.annotations)
        if ann_path.exists():
            logger.info("Plotting naturalness summary from annotations...")
            ann_df = pd.read_csv(ann_path)
            plot_naturalness_summary(ann_df, plots_dir)

    logger.info("All plots saved to %s", plots_dir)


if __name__ == "__main__":
    main()
