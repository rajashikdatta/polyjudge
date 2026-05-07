#!/usr/bin/env python3
"""Run template quality-control checks on the benchmark."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.schemas import BenchmarkItem
from src.utils.io_utils import read_csv, read_jsonl, save_json, load_yaml
from src.benchmark.template_qc import (
    run_template_qc,
    apply_qc_statuses,
    export_flagged_items,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run template QC on the benchmark")
    parser.add_argument("--benchmark", default="outputs/benchmark/benchmark.csv",
                        help="Path to expanded benchmark CSV")
    parser.add_argument("--config", default="configs/benchmark.yaml",
                        help="Benchmark config file")
    parser.add_argument("--output-dir", default="outputs/benchmark",
                        help="Directory for QC output files")
    args = parser.parse_args()

    config = load_yaml(PROJECT_ROOT / args.config)
    tqc = config.get("template_qc", {})
    max_len = tqc.get("max_candidate_length", 200)
    check_patterns = tqc.get("check_bad_patterns", True)

    benchmark_path = PROJECT_ROOT / args.benchmark
    logger.info("Loading benchmark from %s", benchmark_path)
    if str(benchmark_path).endswith(".jsonl"):
        rows = read_jsonl(benchmark_path)
    else:
        rows = read_csv(benchmark_path)
    items = [BenchmarkItem(**row) for row in rows]
    logger.info("Loaded %d items", len(items))

    # Run QC
    qc_result = run_template_qc(items, max_candidate_length=max_len, check_patterns=check_patterns)

    # Apply statuses back
    items = apply_qc_statuses(items, qc_result)

    # Save report
    output_dir = Path(PROJECT_ROOT / args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    report = {k: v for k, v in qc_result.items() if k != "items"}
    save_json(report, output_dir / "template_qc_report.json")
    logger.info("QC report: total=%d, approved=%d, flagged=%d",
                qc_result["total"], qc_result["approved"], qc_result["flagged"])

    # Export flagged items
    if qc_result["flagged"] > 0:
        export_flagged_items(items, qc_result, str(output_dir / "template_qc_flagged.csv"))

    # Print summary
    for item_id, issues in qc_result["issues"][:20]:
        logger.warning("  %s: %s", item_id, issues)
    if len(qc_result["issues"]) > 20:
        logger.warning("  ... and %d more", len(qc_result["issues"]) - 20)


if __name__ == "__main__":
    main()
