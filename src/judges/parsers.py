"""Robust parsing of JSON judge outputs."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Optional

logger = logging.getLogger(__name__)


def _extract_json_block(text: str) -> Optional[str]:
    """Try to extract a JSON object from text that may contain markdown fences."""
    # Try ```json ... ``` blocks first
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        return m.group(1)
    # Try bare { ... }
    m = re.search(r"(\{.*\})", text, re.DOTALL)
    if m:
        return m.group(1)
    return None


def parse_pointwise_response(raw: str) -> dict[str, Any]:
    """Parse a pointwise judge response.

    Returns dict with keys: label, score, rationale, parse_error.
    On failure, label/score/rationale are None and parse_error describes the issue.
    """
    result: dict[str, Any] = {
        "label": None,
        "score": None,
        "rationale": None,
        "parse_error": None,
    }

    json_str = _extract_json_block(raw)
    if json_str is None:
        result["parse_error"] = "no_json_found"
        return result

    try:
        data = json.loads(json_str)
    except json.JSONDecodeError as e:
        result["parse_error"] = f"json_decode_error: {e}"
        return result

    label = data.get("label")
    if label is not None:
        label = str(label).strip().lower()
        if label in ("correct", "incorrect"):
            result["label"] = label
            result["score"] = 1 if label == "correct" else 0
        else:
            result["parse_error"] = f"unexpected_label={label}"

    # Also check "score" directly if label wasn't usable
    if result["label"] is None and "score" in data:
        try:
            sc = int(data["score"])
            if sc in (0, 1):
                result["score"] = sc
                result["label"] = "correct" if sc == 1 else "incorrect"
        except (ValueError, TypeError):
            pass

    result["rationale"] = data.get("rationale")

    if result["label"] is None and result["parse_error"] is None:
        result["parse_error"] = "label_not_extracted"

    return result


def parse_pairwise_response(raw: str) -> dict[str, Any]:
    """Parse a pairwise judge response.

    Returns dict with keys: winner, rationale, parse_error.
    """
    result: dict[str, Any] = {
        "winner": None,
        "rationale": None,
        "parse_error": None,
    }

    json_str = _extract_json_block(raw)
    if json_str is None:
        result["parse_error"] = "no_json_found"
        return result

    try:
        data = json.loads(json_str)
    except json.JSONDecodeError as e:
        result["parse_error"] = f"json_decode_error: {e}"
        return result

    winner = data.get("winner")
    if winner is not None:
        winner = str(winner).strip().upper()
        if winner in ("A", "B", "TIE"):
            result["winner"] = winner if winner != "TIE" else "tie"
        else:
            result["parse_error"] = f"unexpected_winner={winner}"

    result["rationale"] = data.get("rationale")

    if result["winner"] is None and result["parse_error"] is None:
        result["parse_error"] = "winner_not_extracted"

    return result
