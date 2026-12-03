"""Score every target field, including missing output; corroborate citations independently."""

import json
import re
from pathlib import Path
from typing import Any

from .corpus import FIELDS, Row
from .prompt import SCHEMA


def audit_calls(path: Path) -> list[Row]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def valid_field(key: str, value: Any) -> bool:
    prop = SCHEMA[key]
    if value is None:
        return "null" in prop["type"]
    if key == "initial_release_year":
        return type(value) is int
    if key == "is_actively_maintained":
        return type(value) is bool
    if key == "supported_platforms":
        return (
            isinstance(value, list)
            and all(isinstance(v, str) and v in prop["items"]["enum"] for v in value)
            and len(set(value)) == len(value)
        )
    return (
        isinstance(value, str)
        and ("enum" not in prop or value in prop["enum"])
        and ("pattern" not in prop or re.fullmatch(prop["pattern"], value) is not None)
    )


def normalize(v: Any) -> Any:
    if isinstance(v, str):
        return v.strip().casefold()
    if isinstance(v, list):
        return sorted({normalize(x) for x in v})
    return v


def score(raw: str, truth: Row, audit: Path, ok: bool = True) -> Row:
    return score_receipt(raw, truth, audit_calls(audit), ok)


def score_receipt(raw: str, truth: Row, calls: list[Row], ok: bool) -> Row:
    """Score live or archived server evidence without relying on model-reported visits."""
    text = raw.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", text, re.S | re.I)
    try:
        obj = json.loads(fenced[1] if fenced else text)
    except ValueError:
        obj = None
    completed = ok and isinstance(obj, dict)
    obj = obj if ok and isinstance(obj, dict) else {}
    refs = obj.get("field_sources")
    shape = isinstance(refs, dict)
    refs = refs if isinstance(refs, dict) else {}
    shape = (
        shape
        and set(obj) == set(SCHEMA)
        and all(
            k in FIELDS and isinstance(v, list) and v and all(isinstance(u, str) for u in v)
            for k, v in refs.items()
        )
    )
    fetched = {r["url"] for r in calls if r["tool"] == "fetch" and r["found"]}
    correct = fill = hall = precision = drops = 0
    eligible = sum(truth[k] is not None for k in FIELDS)
    for k in FIELDS:
        pred = obj.get(k)
        expected = truth[k]
        valid = k in obj and valid_field(k, pred)
        cited = refs.get(k, [])
        cited = set(u for u in cited if isinstance(u, str)) if isinstance(cited, list) else set()
        shape = shape and valid and (pred is None or bool(cited))
        if pred is None:
            correct += int(valid and expected is None)
            continue
        hall += int(expected is None)
        precision += int(
            k == "latest_release_date"
            and isinstance(expected, str)
            and len(expected) == 7
            and isinstance(pred, str)
            and bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", pred.strip()))
        )
        supported = (
            bool(cited)
            and cited <= fetched
            and cited <= set(truth["field_sources"].get(k, []))
            and all(isinstance(u, str) for u in refs[k])
        )
        drops += int(not supported)
        match = valid and supported and normalize(expected) == normalize(pred)
        correct += int(match)
        fill += int(match)
    return dict(
        eligible_accuracy=correct / len(FIELDS),
        grounded_factual_fill=fill / eligible,
        hallucination_rate=hall / (len(FIELDS) - eligible) if eligible < len(FIELDS) else 0.0,
        fabricated_precision_count=precision,
        ungrounded_drop_count=drops,
        schema_valid=bool(shape),
        completed=completed,
        correct=correct,
        eligible_facts=eligible,
        grounded_correct=fill,
        null_fields=len(FIELDS) - eligible,
        hallucinations=hall,
    )
