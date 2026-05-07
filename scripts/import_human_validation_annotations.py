#!/usr/bin/env python3
"""Import human validation annotations back into the benchmark."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.schemas import BenchmarkItem
from src.benchmark.import_human_annotations import import_annotations, merge_annotation_summary
from src.utils.io_utils import read_csv, read_jsonl, write_csv, write_jsonl, save_json

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Import human validation annotations")
    parser.add_argument("--annotations", required=True,
                        help="Path to annotated CSV file")
    parser.add_argument("--benchmark", default="outputs/benchmark/benchmark.csv",
                        help="Path to current benchmark CSV")
    parser.add_argument("--output-dir", default="outputs/benchmark",
                        help="Directory for updated benchmark files")
    args = parser.parse_args()

    annotations_path = str(PROJECT_ROOT / args.annotations)
    benchmark_path = PROJECT_ROOT / args.benchmark
    output_dir = Path(PROJECT_ROOT / args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load benchmark
    logger.info("Loading benchmark from %s", benchmark_path)
    if str(benchmark_path).endswith(".jsonl"):
        rows = read_jsonl(benchmark_path)
    else:
        rows = read_csv(benchmark_path)
    items = [BenchmarkItem(**row) for row in rows]
    logger.info("Loaded %d items", len(items))

    # Import annotations
    items = import_annotations(annotations_path, items)

    # Summarise
    summary = merge_annotation_summary(annotations_path)
    save_json(summary, output_dir / "annotation_summary.json")
    logger.info("Annotation summary: %s", summary)

    # Write updated benchmark
    items_dicts = [item.model_dump() for item in items]
    write_csv(items_dicts, output_dir / "benchmark.csv")
    write_jsonl(items_dicts, output_dir / "benchmark.jsonl")
    logger.info("Updated benchmark written to %s", output_dir)

    # Report naturalness status distribution
    from collections import Counter
    status_counts = Counter(it.naturalness_status for it in items)
    logger.info("Naturalness status distribution: %s", dict(status_counts))


if __name__ == "__main__":
    main()
