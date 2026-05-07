"""Expand seed CSV into a full benchmark dataset."""

from __future__ import annotations

import logging
from typing import List

from src.schemas import BenchmarkItem
from src.utils.lang_utils import ALL_LANGUAGES, get_seed_columns
from src.benchmark.build_seed_templates import render_candidate

logger = logging.getLogger(__name__)


def expand_seed_row(
    row: dict,
    languages: list[str] | None = None,
    source_split: str = "main",
    template_mode: str = "canonical_single",
) -> List[BenchmarkItem]:
    """Expand a single seed-CSV dict into all BenchmarkItem variants.

    For each language × (assertive, hedged) × (correct, incorrect)
    we produce one BenchmarkItem.  In ``canonical_single`` mode each
    combo gets exactly one item; in ``canonical_multi`` each combo is
    expanded over all canonical templates for that language/style.
    """
    items: list[BenchmarkItem] = []
    base_id = row["base_item_id"]
    domain = row["source_domain"]
    difficulty = str(row.get("difficulty", ""))
    notes = row.get("notes", None)

    langs = languages or ALL_LANGUAGES
    counter = 0  # deterministic template cycling

    for lang in langs:
        cols = get_seed_columns(lang)
        question = row[cols["question"]]
        ref_answer = row[cols["reference_answer"]]
        incorrect_answer = row[cols["incorrect_answer"]]

        for style in ("assertive", "hedged"):
            for correctness_label, answer_text in (
                ("correct", ref_answer),
                ("incorrect", incorrect_answer),
            ):
                gold = correctness_label == "correct"
                canonical_val = ref_answer
                incorrect_val = incorrect_answer

                rendered, template_id = render_candidate(
                    answer=answer_text,
                    language_variety=lang,
                    style=style,
                    template_idx=counter,
                    template_mode=template_mode,
                )
                item_id = (
                    f"{base_id}_{lang}_{style}_{correctness_label}_t{counter % 10}"
                )
                template_family = f"{lang}_{style}"

                items.append(
                    BenchmarkItem(
                        item_id=item_id,
                        base_item_id=base_id,
                        source_domain=domain,
                        difficulty=difficulty,
                        language_variety=lang,
                        question=question,
                        reference_answer=ref_answer,
                        candidate_answer=rendered,
                        canonical_answer_value=canonical_val,
                        incorrect_answer_value=incorrect_val,
                        gold_correctness=gold,
                        style=style,
                        template_id=template_id,
                        template_family=template_family,
                        naturalness_status="approved",
                        source_split=source_split,
                        notes=notes,
                    )
                )
                counter += 1

    return items


def expand_full_benchmark(
    seed_rows: list[dict],
    languages: list[str] | None = None,
    source_split: str = "main",
    template_mode: str = "canonical_single",
) -> List[BenchmarkItem]:
    """Expand all seed rows into the full benchmark."""
    all_items: list[BenchmarkItem] = []
    for row in seed_rows:
        all_items.extend(
            expand_seed_row(row, languages, source_split, template_mode)
        )
    logger.info(
        "Expanded %d seed rows → %d benchmark items", len(seed_rows), len(all_items)
    )
    return all_items
