#!/usr/bin/env python3
"""Export a stratified sample of benchmark items for human validation."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.schemas import BenchmarkItem
from src.benchmark.sample_human_check import sample_for_human_check
from src.utils.io_utils import read_csv, read_jsonl, write_csv, load_yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export human validation sample")
    parser.add_argument("--benchmark", default="outputs/benchmark/benchmark.csv",
                        help="Path to expanded benchmark CSV")
    parser.add_argument("--sample-size", type=int, default=None,
                        help="Number of items to sample (default from config)")
    parser.add_argument("--output-dir", default="outputs/human_validation",
                        help="Directory for output files")
    parser.add_argument("--config", default="configs/benchmark.yaml")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = load_yaml(PROJECT_ROOT / args.config)
    val_cfg = config.get("validation", {})
    sample_size = args.sample_size or val_cfg.get("paper_sample_size", 160)

    benchmark_path = PROJECT_ROOT / args.benchmark
    logger.info("Loading benchmark from %s", benchmark_path)
    if str(benchmark_path).endswith(".jsonl"):
        rows = read_jsonl(benchmark_path)
    else:
        rows = read_csv(benchmark_path)
    items = [BenchmarkItem(**row) for row in rows]
    logger.info("Loaded %d items", len(items))

    # Sample
    check_rows = sample_for_human_check(items, sample_size=sample_size, seed=args.seed)

    # Write
    output_dir = Path(PROJECT_ROOT / args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "human_validation_sample.csv"
    write_csv([r.model_dump() for r in check_rows], out_path)
    logger.info("Wrote %d rows for human validation to %s", len(check_rows), out_path)


if __name__ == "__main__":
    main()
