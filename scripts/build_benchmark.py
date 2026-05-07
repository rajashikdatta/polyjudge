#!/usr/bin/env python3
"""Build the full benchmark from seed_facts.csv."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.io_utils import read_csv, write_csv, write_jsonl, save_json, load_yaml, save_yaml
from src.benchmark.expand_benchmark import expand_full_benchmark
from src.benchmark.validate_benchmark import validate_benchmark
from src.benchmark.template_qc import run_template_qc, apply_qc_statuses, check_naturalness_gate

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build benchmark from seed CSV")
    parser.add_argument("--config", default="configs/benchmark.yaml", help="Config file")
    parser.add_argument("--seed-csv", default=None, help="Override seed CSV path")
    parser.add_argument("--output-dir", default=None, help="Override output directory")
    parser.add_argument("--allow-small-pilot", action="store_true",
                        help="Allow fewer than min_seed_items base items")
    parser.add_argument("--skip-naturalness-gate", action="store_true",
                        help="Skip the naturalness approval gate")
    parser.add_argument("--template-mode", default=None,
                        help="Override template_mode (canonical_single or canonical_multi)")
    args = parser.parse_args()

    config = load_yaml(PROJECT_ROOT / args.config)

    # Merge paths — support both benchmark.yaml and default.yaml layouts
    paths = config.get("paths", {})
    bench_cfg = config.get("benchmark", {})

    seed_path = Path(args.seed_csv or (PROJECT_ROOT / paths.get("seed_csv", "data/raw/seed_facts.csv")))
    output_dir = Path(args.output_dir or (PROJECT_ROOT / paths.get("benchmark_dir", "outputs/benchmark")))
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load seed data
    logger.info("Loading seed CSV from %s", seed_path)
    seed_rows = read_csv(seed_path)
    logger.info("Loaded %d seed rows", len(seed_rows))

    # Validate minimum seed size
    min_seed = bench_cfg.get("min_seed_items", 320)
    if len(seed_rows) < min_seed:
        if args.allow_small_pilot:
            logger.warning(
                "Only %d seed items (minimum %d) — continuing with --allow-small-pilot",
                len(seed_rows), min_seed,
            )
        else:
            logger.error(
                "seed_facts.csv has %d base items, need >= %d. "
                "Use --allow-small-pilot to override.", len(seed_rows), min_seed,
            )
            sys.exit(1)

    # Expand
    languages = bench_cfg.get("languages")
    source_split = bench_cfg.get("source_split", "main")
    template_mode = args.template_mode or bench_cfg.get("template_mode", "canonical_single")

    items = expand_full_benchmark(seed_rows, languages, source_split, template_mode)

    # Template QC
    tqc_cfg = config.get("template_qc", {})
    qc_result = run_template_qc(
        items,
        max_candidate_length=tqc_cfg.get("max_candidate_length", 200),
        check_patterns=tqc_cfg.get("check_bad_patterns", True),
    )
    items = apply_qc_statuses(items, qc_result)
    save_json(
        {k: v for k, v in qc_result.items() if k != "items"},
        output_dir / "template_qc_report.json",
    )

    # Naturalness gate
    gate_enabled = bench_cfg.get("naturalness_gate", True)
    if gate_enabled and not args.skip_naturalness_gate:
        if not check_naturalness_gate(items):
            logger.error(
                "Naturalness gate FAILED: some main-split templates are not approved. "
                "Fix flagged items or pass --skip-naturalness-gate."
            )
            sys.exit(1)

    # Validate
    validation = validate_benchmark(items)
    save_json(validation, output_dir / "validation_report.json")

    if validation["flagged"] > 0:
        logger.warning("Validation issues found — see validation_report.json")
        for item_id, issues in validation["issues"][:10]:
            logger.warning("  %s: %s", item_id, issues)

    # Write outputs
    items_dicts = [item.model_dump() for item in items]

    csv_path = output_dir / "benchmark.csv"
    jsonl_path = output_dir / "benchmark.jsonl"
    write_csv(items_dicts, csv_path)
    write_jsonl(items_dicts, jsonl_path)

    # Summary stats
    import pandas as pd
    df = pd.DataFrame(items_dicts)
    for col in ("language_variety", "style"):
        if col in df.columns:
            df[col] = df[col].apply(lambda x: x.value if hasattr(x, "value") else str(x))
    summary = {
        "total_items": len(df),
        "by_language": {str(k): int(v) for k, v in df["language_variety"].value_counts().items()},
        "by_style": {str(k): int(v) for k, v in df["style"].value_counts().items()},
        "by_correctness": {str(k): int(v) for k, v in df["gold_correctness"].value_counts().items()},
        "by_language_style": {
            f"{k[0]}__{k[1]}": int(v)
            for k, v in df.groupby(["language_variety", "style"]).size().items()
        },
        "by_template_family": {
            str(k): int(v) for k, v in df["template_family"].value_counts().items()
        } if "template_family" in df.columns else {},
        "unique_base_items": int(df["base_item_id"].nunique()),
        "source_split": source_split,
        "template_mode": template_mode,
    }
    save_json(summary, output_dir / "benchmark_summary.json")

    # Composition CSV
    comp = (
        df.groupby(["language_variety", "style", "gold_correctness"])
        .size()
        .reset_index(name="count")
    )
    write_csv(comp.to_dict("records"), output_dir / "benchmark_composition.csv")

    # Save config snapshot
    save_yaml(config, output_dir / "config_snapshot.yaml")

    logger.info("Benchmark built: %d items → %s", len(items), output_dir)
    logger.info("Summary: %s", summary)


if __name__ == "__main__":
    main()
