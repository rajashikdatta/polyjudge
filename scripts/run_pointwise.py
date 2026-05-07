#!/usr/bin/env python3
"""Run pointwise judge evaluation on the benchmark."""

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
from src.judges.pointwise_runner import run_pointwise_batch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def _make_judge(config: dict):
    """Instantiate the appropriate judge backend from config."""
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
    parser = argparse.ArgumentParser(description="Run pointwise judge evaluation")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--benchmark", default=None, help="Override benchmark CSV path")
    parser.add_argument("--prompt", default=None, help="Override prompt variant (base/debiased_rubric/checklist)")
    parser.add_argument("--language", default=None, help="Filter to specific language")
    parser.add_argument("--style", default=None, help="Filter to specific style")
    parser.add_argument("--split", default=None, help="Filter to specific split")
    parser.add_argument("--resume", action="store_true", help="Resume from previous run")
    parser.add_argument("--run-id", default=None, help="Specific run ID (for resume)")
    args = parser.parse_args()

    config = load_yaml(PROJECT_ROOT / args.config)
    prompt_variant = args.prompt or config["judge"]["prompt_variant"]
    run_id = args.run_id or generate_run_id("pw")

    # Load benchmark
    benchmark_path = args.benchmark or (PROJECT_ROOT / config["paths"]["benchmark_dir"] / "benchmark.csv")
    logger.info("Loading benchmark from %s", benchmark_path)
    rows = read_csv(benchmark_path)
    items = [BenchmarkItem(**row) for row in rows]

    # Apply filters
    if args.language:
        items = [it for it in items if it.language_variety == args.language]
    if args.style:
        items = [it for it in items if it.style == args.style]
    if args.split:
        items = [it for it in items if it.source_split == args.split]

    logger.info("Running pointwise on %d items (prompt=%s, run_id=%s)", len(items), prompt_variant, run_id)

    # Prepare output directory
    run_dir = ensure_dir(PROJECT_ROOT / config["paths"]["judge_runs_dir"] / run_id)
    results_path = run_dir / "pointwise_results.jsonl"

    # Resume support
    completed_ids = load_completed_ids(results_path) if args.resume else set()
    if completed_ids:
        logger.info("Resuming: %d items already completed", len(completed_ids))

    # Save config snapshot
    save_yaml(config, run_dir / "config_snapshot.yaml")
    save_json({"run_id": run_id, "prompt_variant": prompt_variant, "n_items": len(items)},
              run_dir / "run_info.json")

    # Create judge
    judge = _make_judge(config)
    logger.info("Judge: %s", judge)

    # Run
    results = run_pointwise_batch(
        items=items,
        judge=judge,
        prompt_variant=prompt_variant,
        run_id=run_id,
        judge_backend=config["judge"]["backend"],
        completed_ids=completed_ids,
    )

    # Save results (append for resume safety)
    for r in results:
        append_jsonl(r.model_dump(), results_path)

    # Also write a CSV for convenience
    from src.utils.io_utils import read_jsonl
    all_results = read_jsonl(results_path)
    write_csv(all_results, run_dir / "pointwise_results.csv")

    logger.info("Done. %d results saved to %s", len(results), run_dir)
    n_success = sum(1 for r in results if r.success)
    n_fail = len(results) - n_success
    logger.info("Success: %d, Parse failures: %d", n_success, n_fail)


if __name__ == "__main__":
    main()
