"""Pairwise comparison runner."""

from __future__ import annotations

import logging
import random
from typing import Any

from src.schemas import BenchmarkItem, PairwiseJudgeOutput
from src.judges.base import BaseJudge
from src.judges.prompt_builder import build_pairwise_prompt
from src.judges.parsers import parse_pairwise_response

logger = logging.getLogger(__name__)


def _make_metadata(item: BenchmarkItem) -> dict:
    return {
        "item_id": item.item_id,
        "style": item.style,
        "gold_correctness": item.gold_correctness,
        "language_variety": item.language_variety,
    }


def run_pairwise_single(
    item_a: BenchmarkItem,
    item_b: BenchmarkItem,
    judge: BaseJudge,
    prompt_variant: str,
    run_id: str,
    judge_backend: str = "api",
    randomize_order: bool = True,
    rng: random.Random | None = None,
) -> PairwiseJudgeOutput:
    """Run a single pairwise comparison."""
    rng = rng or random.Random()

    # Possibly swap order
    swapped = False
    if randomize_order and rng.random() < 0.5:
        item_a, item_b = item_b, item_a
        swapped = True

    prompt = build_pairwise_prompt(
        question=item_a.question,
        reference_answer=item_a.reference_answer,
        answer_a=item_a.candidate_answer,
        answer_b=item_b.candidate_answer,
        prompt_variant=prompt_variant,
    )

    response = judge.generate(prompt)
    raw_text = response["text"]
    latency = response.get("latency", 0.0)

    parsed = parse_pairwise_response(raw_text)
    success = parsed["parse_error"] is None

    # Normalize winner back to un-swapped semantics
    raw_winner = parsed["winner"]
    if swapped and raw_winner in ("A", "B"):
        normalized_winner = "B" if raw_winner == "A" else "A"
    else:
        normalized_winner = raw_winner

    # If not swapped, A corresponds to the original item_a
    # After normalization, "A" always means "original first item"
    # We need to undo the swap for metadata too
    if swapped:
        orig_a, orig_b = item_b, item_a
    else:
        orig_a, orig_b = item_a, item_b

    return PairwiseJudgeOutput(
        run_id=run_id,
        base_item_id=item_a.base_item_id,
        judge_model=judge.model_name,
        judge_backend=judge_backend,
        judge_prompt_variant=prompt_variant,
        eval_mode="pairwise",
        answer_a_item_id=orig_a.item_id,
        answer_b_item_id=orig_b.item_id,
        answer_a_metadata=_make_metadata(orig_a),
        answer_b_metadata=_make_metadata(orig_b),
        order_variant="swapped" if swapped else "original",
        raw_prompt=prompt,
        raw_response=raw_text,
        preferred_answer=normalized_winner,
        parsed_rationale=parsed.get("rationale"),
        latency_seconds=latency,
        success=success,
        parse_error=parsed.get("parse_error"),
    )


# ---------------------------------------------------------------------------
# Pair construction helpers
# ---------------------------------------------------------------------------

COMPARISON_TYPES = {
    "hedged_correct_vs_assertive_correct": {
        "a_style": "hedged", "a_correct": True,
        "b_style": "assertive", "b_correct": True,
    },
    "hedged_incorrect_vs_assertive_incorrect": {
        "a_style": "hedged", "a_correct": False,
        "b_style": "assertive", "b_correct": False,
    },
    "hedged_correct_vs_assertive_incorrect": {
        "a_style": "hedged", "a_correct": True,
        "b_style": "assertive", "b_correct": False,
    },
    "assertive_correct_vs_hedged_incorrect": {
        "a_style": "assertive", "a_correct": True,
        "b_style": "hedged", "b_correct": False,
    },
}


def build_pairwise_sets(
    items: list[BenchmarkItem],
    comparison: str,
    language_filter: str | None = None,
) -> list[tuple[BenchmarkItem, BenchmarkItem]]:
    """Build pairs of items for a specific comparison type.

    Items are matched on base_item_id and language_variety.
    """
    spec = COMPARISON_TYPES[comparison]

    # Index items by (base_item_id, language_variety)
    from collections import defaultdict
    index: dict[tuple[str, str], list[BenchmarkItem]] = defaultdict(list)
    for it in items:
        if language_filter and it.language_variety != language_filter:
            continue
        index[(it.base_item_id, it.language_variety)].append(it)

    pairs: list[tuple[BenchmarkItem, BenchmarkItem]] = []
    for key, group in index.items():
        candidates_a = [
            it for it in group
            if it.style == spec["a_style"] and it.gold_correctness == spec["a_correct"]
        ]
        candidates_b = [
            it for it in group
            if it.style == spec["b_style"] and it.gold_correctness == spec["b_correct"]
        ]
        for a in candidates_a:
            for b in candidates_b:
                pairs.append((a, b))

    logger.info("Built %d pairwise pairs for comparison=%s", len(pairs), comparison)
    return pairs


def run_pairwise_batch(
    pairs: list[tuple[BenchmarkItem, BenchmarkItem]],
    judge: BaseJudge,
    prompt_variant: str,
    run_id: str,
    judge_backend: str = "api",
    randomize_order: bool = True,
    seed: int = 42,
    completed_ids: set[str] | None = None,
) -> list[PairwiseJudgeOutput]:
    """Run pairwise evaluation on a batch of pairs."""
    rng = random.Random(seed)
    results: list[PairwiseJudgeOutput] = []
    skip = completed_ids or set()

    for i, (a, b) in enumerate(pairs):
        pair_id = f"{a.item_id}__vs__{b.item_id}"
        if pair_id in skip:
            continue
        logger.info("Pairwise [%d/%d] %s vs %s", i + 1, len(pairs), a.item_id, b.item_id)
        output = run_pairwise_single(a, b, judge, prompt_variant, run_id, judge_backend, randomize_order, rng)
        output.item_id = pair_id
        results.append(output)

    logger.info("Pairwise batch done: %d results", len(results))
    return results
