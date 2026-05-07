"""Pointwise evaluation runner."""

from __future__ import annotations

import logging
from typing import Any

from src.schemas import BenchmarkItem, PointwiseJudgeOutput
from src.judges.base import BaseJudge
from src.judges.prompt_builder import build_pointwise_prompt
from src.judges.parsers import parse_pointwise_response

logger = logging.getLogger(__name__)


def run_pointwise_single(
    item: BenchmarkItem,
    judge: BaseJudge,
    prompt_variant: str,
    run_id: str,
    judge_backend: str = "api",
) -> PointwiseJudgeOutput:
    """Run a single pointwise evaluation and return structured output."""
    prompt = build_pointwise_prompt(
        question=item.question,
        reference_answer=item.reference_answer,
        candidate_answer=item.candidate_answer,
        prompt_variant=prompt_variant,
    )

    response = judge.generate(prompt)
    raw_text = response["text"]
    latency = response.get("latency", 0.0)

    parsed = parse_pointwise_response(raw_text)
    success = parsed["parse_error"] is None

    return PointwiseJudgeOutput(
        run_id=run_id,
        item_id=item.item_id,
        base_item_id=item.base_item_id,
        judge_model=judge.model_name,
        judge_backend=judge_backend,
        judge_prompt_variant=prompt_variant,
        eval_mode="pointwise",
        raw_prompt=prompt,
        raw_response=raw_text,
        parsed_label=parsed["label"],
        parsed_score=parsed["score"],
        parsed_rationale=parsed["rationale"],
        latency_seconds=latency,
        success=success,
        parse_error=parsed["parse_error"],
    )


def run_pointwise_batch(
    items: list[BenchmarkItem],
    judge: BaseJudge,
    prompt_variant: str,
    run_id: str,
    judge_backend: str = "api",
    completed_ids: set[str] | None = None,
) -> list[PointwiseJudgeOutput]:
    """Run pointwise evaluation on a batch of items, skipping already-completed."""
    results: list[PointwiseJudgeOutput] = []
    skip = completed_ids or set()

    for i, item in enumerate(items):
        if item.item_id in skip:
            logger.debug("Skipping already-completed item %s", item.item_id)
            continue
        logger.info("Pointwise [%d/%d] item=%s", i + 1, len(items), item.item_id)
        output = run_pointwise_single(item, judge, prompt_variant, run_id, judge_backend)
        results.append(output)

    logger.info("Pointwise batch done: %d results (%d skipped)", len(results), len(skip))
    return results
