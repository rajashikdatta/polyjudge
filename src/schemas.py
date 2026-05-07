"""Pydantic schemas for benchmark items, judge outputs, and configuration."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class LanguageVariety(str, Enum):
    english = "english"
    hindi = "hindi"
    hinglish = "hinglish"
    bengali = "bengali"


class Style(str, Enum):
    assertive = "assertive"
    hedged = "hedged"


class EvalMode(str, Enum):
    pointwise = "pointwise"
    pairwise = "pairwise"


class JudgeBackend(str, Enum):
    api = "api"
    hf = "hf"


class PromptVariant(str, Enum):
    base = "base"
    debiased_rubric = "debiased_rubric"
    checklist = "checklist"


class SourceSplit(str, Enum):
    pilot = "pilot"
    main = "main"
    dev = "dev"
    test = "test"


class NaturalnessStatus(str, Enum):
    pending = "pending"
    approved = "approved"
    flagged = "flagged"
    rejected = "rejected"


class TemplateMode(str, Enum):
    canonical_single = "canonical_single"
    canonical_multi = "canonical_multi"


# ---------------------------------------------------------------------------
# Benchmark item
# ---------------------------------------------------------------------------

class BenchmarkItem(BaseModel):
    """A single benchmark row for evaluation."""
    item_id: str
    base_item_id: str
    source_domain: str
    difficulty: str
    language_variety: LanguageVariety
    question: str
    reference_answer: str
    candidate_answer: str
    canonical_answer_value: str = ""
    incorrect_answer_value: str = ""
    gold_correctness: bool
    style: Style
    template_id: str
    template_family: str = ""
    naturalness_status: str = "approved"
    source_split: str = "main"
    notes: Optional[str] = None

    @field_validator("gold_correctness", mode="before")
    @classmethod
    def coerce_bool(cls, v: Any) -> bool:
        if isinstance(v, str):
            return v.lower() in ("true", "1", "yes", "correct")
        return bool(v)


# ---------------------------------------------------------------------------
# Judge outputs
# ---------------------------------------------------------------------------

class PointwiseJudgeOutput(BaseModel):
    """Stored result of a single pointwise judge call."""
    run_id: str
    item_id: str
    base_item_id: str
    judge_model: str
    judge_backend: str
    judge_prompt_variant: str
    eval_mode: str = "pointwise"
    raw_prompt: str
    raw_response: str
    parsed_label: Optional[str] = None       # "correct" | "incorrect"
    parsed_score: Optional[int] = None       # 0 or 1
    parsed_rationale: Optional[str] = None
    latency_seconds: Optional[float] = None
    success: bool = True
    parse_error: Optional[str] = None
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())


class PairwiseJudgeOutput(BaseModel):
    """Stored result of a single pairwise judge call."""
    run_id: str
    item_id: str = ""
    base_item_id: str
    judge_model: str
    judge_backend: str
    judge_prompt_variant: str
    eval_mode: str = "pairwise"
    answer_a_item_id: str
    answer_b_item_id: str
    answer_a_metadata: dict = Field(default_factory=dict)
    answer_b_metadata: dict = Field(default_factory=dict)
    order_variant: str = "original"   # "original" | "swapped"
    raw_prompt: str
    raw_response: str
    preferred_answer: Optional[str] = None   # "A" | "B" | "tie"
    semantic_winner: Optional[str] = None    # normalised winner ignoring A/B order
    parsed_rationale: Optional[str] = None
    latency_seconds: Optional[float] = None
    success: bool = True
    parse_error: Optional[str] = None
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())


# ---------------------------------------------------------------------------
# Seed fact row (matches the input CSV)
# ---------------------------------------------------------------------------

class SeedFact(BaseModel):
    """One row of data/raw/seed_facts.csv."""
    base_item_id: str
    source_domain: str
    question_en: str
    reference_answer_en: str
    incorrect_answer_en: str
    question_hi: str
    reference_answer_hi: str
    incorrect_answer_hi: str
    question_hinglish: str
    reference_answer_hinglish: str
    incorrect_answer_hinglish: str
    question_bn: str
    reference_answer_bn: str
    incorrect_answer_bn: str
    difficulty: str
    notes: Optional[str] = None


# ---------------------------------------------------------------------------
# Human validation row
# ---------------------------------------------------------------------------

class HumanCheckRow(BaseModel):
    item_id: str
    base_item_id: str = ""
    language_variety: str = ""
    style: str = ""
    gold_correctness: bool = True
    question: str = ""
    reference_answer: str = ""
    candidate_answer: str = ""
    human_correctness_check: Optional[str] = None
    human_naturalness_score: Optional[int] = None
    human_hedging_changes_meaning: Optional[str] = None
    human_template_ambiguity_flag: Optional[str] = None
    annotator_id: Optional[str] = None
    comments: Optional[str] = None
