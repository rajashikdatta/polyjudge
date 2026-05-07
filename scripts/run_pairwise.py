#!/usr/bin/env python3
"""Run pairwise judge evaluation on the benchmark."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
load_dotenv(PROJECT_ROOT / ".env")

from src.schemas import BenchmarkItem
from src.utils.io_utils import (
    read_csv, load_yaml, save_yaml, save_json,
    write_csv, write_jsonl, append_jsonl,
    generate_run_id, ensure_dir, load_completed_ids,
)
from src.judges.pairwise_runner import build_pairwise_sets, run_pairwise_batch, COMPARISON_TYPES

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def _make_judge(config: dict):
    backend = config["judge"]["backend"]
    model = config["judge"]["model_name"]

    if backend == "api":
        from src.judges.api_judge import APIJudge
        return APIJudge(
            model_name=model,
            temperature=config["judge"].get("temperature", 0.0),
            max_tokens=config["judge"].get("max_tokens", 512),
            top_p=config["judge"].get("top_p", 1.0),
            retry_attempts=config["judge"].get("retry_attempts", 3),
            retry_delay_seconds=config["judge"].get("retry_delay_seconds", 2),
            timeout_seconds=config["judge"].get("timeout_seconds", 60),
        )
    elif backend == "hf":
        from src.judges.hf_judge import HFJudge
        return HFJudge(
            model_name=model,
            temperature=config["judge"].get("temperature", 0.0),
            max_new_tokens=config["judge"].get("max_tokens", 512),
            do_sample=config["judge"].get("temperature", 0.0) > 0,
        )
    else:
        raise ValueError(f"Unknown backend: {backend}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run pairwise judge evaluation")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--benchmark", default=None)
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--comparison", default=None,
                        help=f"Comparison type. Options: {list(COMPARISON_TYPES.keys())}")
    parser.add_argument("--language", default=None, help="Filter to specific language")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()

    config = load_yaml(PROJECT_ROOT / args.config)
    prompt_variant = args.prompt or config["judge"]["prompt_variant"]
    run_id = args.run_id or generate_run_id("pair")
    randomize = config.get("pairwise", {}).get("randomize_order", True)
    seed = config.get("project", {}).get("random_seed", 42)

    # Load benchmark
    benchmark_path = args.benchmark or (PROJECT_ROOT / config["paths"]["benchmark_dir"] / "benchmark.csv")
    logger.info("Loading benchmark from %s", benchmark_path)
    rows = read_csv(benchmark_path)
    items = [BenchmarkItem(**row) for row in rows]

    # Determine comparisons to run
    if args.comparison:
        comparisons = [args.comparison]
    else:
        comparisons = config.get("pairwise", {}).get(
            "comparisons", list(COMPARISON_TYPES.keys())
        )

    # Prepare output directory
    run_dir = ensure_dir(PROJECT_ROOT / config["paths"]["judge_runs_dir"] / run_id)
    results_path = run_dir / "pairwise_results.jsonl"

    completed_ids = load_completed_ids(results_path) if args.resume else set()
    if completed_ids:
        logger.info("Resuming: %d pairs already completed", len(completed_ids))

    save_yaml(config, run_dir / "config_snapshot.yaml")
    save_json({
        "run_id": run_id, "prompt_variant": prompt_variant,
        "comparisons": comparisons, "randomize_order": randomize,
    }, run_dir / "run_info.json")

    judge = _make_judge(config)
    logger.info("Judge: %s", judge)

    all_results = []
    for comparison in comparisons:
        logger.info("Building pairs for comparison=%s", comparison)
        pairs = build_pairwise_sets(items, comparison, language_filter=args.language)

        results = run_pairwise_batch(
            pairs=pairs,
            judge=judge,
            prompt_variant=prompt_variant,
            run_id=run_id,
            judge_backend=config["judge"]["backend"],
            randomize_order=randomize,
            seed=seed,
            completed_ids=completed_ids,
        )

        for r in results:
            append_jsonl(r.model_dump(), results_path)
        all_results.extend(results)

    # Write consolidated CSV
    from src.utils.io_utils import read_jsonl
    final = read_jsonl(results_path)
    write_csv(final, run_dir / "pairwise_results.csv")

    logger.info("Done. %d pairwise results saved to %s", len(all_results), run_dir)


if __name__ == "__main__":
    main()
