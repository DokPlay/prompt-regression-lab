"""Paired prompt evaluation. Both replay and live responses cross the same boundary."""

import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable
from typing import Any

from llm import ModelError

LABELS = ("DEFECT", "REQUEST", "QUESTION")
SCHEMA = {
    "type": "object",
    "properties": {"label": {"type": "string", "enum": list(LABELS)}},
    "required": ["label"],
    "additionalProperties": False,
}
Predict = Callable[[str, dict, dict], dict]


def validate_suite(cases: Any) -> None:
    if not isinstance(cases, list) or not cases:
        raise ValueError("Suite must be a non-empty JSON array")
    seen = set()
    for pos, case in enumerate(cases, 1):
        if not isinstance(case, dict) or set(case) != {"id", "text", "expected"}:
            raise ValueError(f"Case {pos} needs exactly id, text and expected")
        if not isinstance(case["id"], str) or not re.fullmatch(
            r"[a-z0-9_-]{1,64}", case["id"]
        ):
            raise ValueError(f"Invalid ID at case {pos}")
        if case["id"] in seen:
            raise ValueError(f"Duplicate ID at case {pos}")
        seen.add(case["id"])
        if not isinstance(case["text"], str) or not case["text"].strip():
            raise ValueError(f"Missing text at case {pos}")
        if case["expected"] not in LABELS:
            raise ValueError(f"Unknown expected label at case {pos}")


def predict(call: Predict, prompt: str, case: dict) -> dict:
    try:
        # Keep IDs and reference labels out of the model input.
        reply = call(prompt, {"text": case["text"]}, SCHEMA)
    except ModelError:
        # Never put raw provider errors in shareable exports.
        return {"label": None, "correct": False, "error": "model_error"}
    if (
        not isinstance(reply, dict)
        or set(reply) != {"label"}
        or reply["label"] not in LABELS
    ):
        return {"label": None, "correct": False, "error": "invalid_response"}
    return {
        "label": reply["label"],
        "correct": reply["label"] == case["expected"],
        "error": None,
    }


def transition(before: dict, after: dict) -> str:
    if before["correct"]:
        return "stable" if after["correct"] else "regressed"
    return "fixed" if after["correct"] else "unresolved"


def summarize(rows: list[dict], role: str) -> dict:
    correct = sum(row[role]["correct"] for row in rows)
    errors = sum(row[role]["error"] is not None for row in rows)
    return {
        "correct": correct,
        "failures": len(rows) - correct,
        "errors": errors,
        "accuracy": correct / len(rows),
    }


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def evaluate(
    cases: list[dict],
    baseline: str,
    candidate: str,
    *,
    call: Predict | None = None,
    fixtures: dict | None = None,
    max_regressions: int = 0,
) -> dict:
    validate_suite(cases)
    if max_regressions < 0:
        raise ValueError("Regression allowance must be non-negative")
    if (call is None) == (fixtures is None):
        raise ValueError("Choose either a live model or fixtures")
    prompts = {"baseline": baseline, "candidate": candidate}
    for role, prompt in prompts.items():
        if not prompt.strip():
            raise ValueError(f"Empty {role} prompt")
        if fixtures is not None:
            responses = fixtures.get(role)
            if not isinstance(responses, dict) or set(responses) != {
                c["id"] for c in cases
            }:
                raise ValueError(f"Fixture IDs differ from suite for {role}")

    rows = []
    for case in cases:
        row = dict(case)
        for role, prompt in prompts.items():
            if fixtures is not None:
                reply = fixtures[role][case["id"]]
                row[role] = predict(lambda *_args, data=reply: data, prompt, case)
            else:
                row[role] = predict(call, prompt, case)
        row["change"] = transition(row["baseline"], row["candidate"])
        rows.append(row)

    metrics = {role: summarize(rows, role) for role in prompts}
    counts = Counter(row["change"] for row in rows)
    errors = sum(m["errors"] for m in metrics.values())
    return {
        "mode": "fixture" if fixtures is not None else "live",
        "suite_sha256": digest(json.dumps(cases, sort_keys=True, ensure_ascii=False)),
        "prompt_sha256": {role: digest(p) for role, p in prompts.items()},
        "metrics": metrics,
        "changes": {
            k: counts[k] for k in ("stable", "fixed", "regressed", "unresolved")
        },
        "gate": {
            "max_regressions": max_regressions,
            "passed": counts["regressed"] <= max_regressions and errors == 0,
        },
        "cases": rows,
    }
