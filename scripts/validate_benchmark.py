#!/usr/bin/env python3
"""Validate the benchmark and produce a validation report."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.schemas import BenchmarkItem
from src.benchmark.validate_benchmark import validate_benchmark
from src.utils.io_utils import read_csv, read_jsonl, save_json

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate benchmark")
    parser.add_argument("--benchmark", default="outputs/benchmark/benchmark.csv",
                        help="Path to expanded benchmark CSV")
    parser.add_argument("--output-dir", default="outputs/benchmark",
                        help="Directory for output files")
    args = parser.parse_args()

    output_dir = Path(PROJECT_ROOT / args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load benchmark
    benchmark_path = PROJECT_ROOT / args.benchmark
    logger.info("Loading benchmark from %s", benchmark_path)
    if str(benchmark_path).endswith(".jsonl"):
        rows = read_jsonl(benchmark_path)
    else:
        rows = read_csv(benchmark_path)
    items = [BenchmarkItem(**row) for row in rows]
    logger.info("Loaded %d items", len(items))

    # Validate
    report = validate_benchmark(items)

    # Save report
    save_json(report, output_dir / "validation_report.json")
    logger.info(
        "Validation: total=%d, valid=%d, flagged=%d, rejected=%d",
        report["total"], report["valid"], report["flagged"], report.get("rejected", 0),
    )

    # Print composition
    for key in ("by_language", "by_style", "by_correctness", "by_template_family"):
        if key in report and report[key]:
            logger.info("  %s: %s", key, report[key])

    # Print first issues
    for item_id, issues in report["issues"][:20]:
        logger.warning("  %s: %s", item_id, issues)
    if len(report["issues"]) > 20:
        logger.warning("  ... and %d more", len(report["issues"]) - 20)

    if report.get("duplicate_item_ids"):
        logger.warning("Duplicate item_ids: %s", report["duplicate_item_ids"])
    if report.get("duplicate_semantic_rows"):
        logger.warning("Duplicate semantic rows: %s", report["duplicate_semantic_rows"])


if __name__ == "__main__":
    main()
