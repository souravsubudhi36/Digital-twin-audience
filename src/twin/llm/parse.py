"""Tolerant parser for LLM twin answers.

Structured outputs should already guarantee valid JSON, but the parser still handles
code fences, prose around the JSON, string booleans, missing or out-of-range
probabilities and missing items, and it reports every problem instead of dropping it.
"""
from __future__ import annotations

import json
import re

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)
TRUE = {"true", "yes", "y", "1", "buy", "would buy"}
FALSE = {"false", "no", "n", "0", "not buy", "would not buy"}


def _extract_json(text: str):
    text = text.strip()
    m = _FENCE.search(text)
    if m:
        text = m.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
    if not starts:
        raise ValueError("no JSON found")
    start = min(starts)
    end = max(text.rfind("}"), text.rfind("]"))
    return json.loads(text[start:end + 1])


def _as_bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    s = str(v).strip().lower()
    if s in TRUE:
        return True
    if s in FALSE:
        return False
    return None


def _as_prob(v):
    try:
        x = float(str(v).strip().rstrip("%"))
    except (TypeError, ValueError):
        return None
    if isinstance(v, str) and v.strip().endswith("%") or 1 < x <= 100:
        x /= 100
    return min(max(x, 0.0), 1.0)


def parse_decision(obj: dict) -> tuple[dict | None, str | None]:
    buy = _as_bool(obj.get("buy"))
    prob = _as_prob(obj.get("probability"))
    if buy is None and prob is None:
        return None, "missing buy and probability"
    if prob is None:
        prob = 1.0 if buy else 0.0
    if buy is None:
        buy = prob >= 0.5
    return {"buy": bool(buy), "probability": prob, "reason": str(obj.get("reason", ""))[:500]}, None


def parse_decisions(text: str, expected_ids: list[str]) -> tuple[dict[str, dict], list[str]]:
    """Batched answer -> ({id: decision}, errors). Accepts {"decisions": [...]} or a bare list."""
    try:
        data = _extract_json(text)
    except (ValueError, json.JSONDecodeError) as e:
        return {}, [f"unparseable JSON: {e}"]
    items = data.get("decisions", data.get("items")) if isinstance(data, dict) else data
    if not isinstance(items, list):
        return {}, ["no decision list"]
    out, errors = {}, []
    for i, obj in enumerate(items):
        if not isinstance(obj, dict):
            errors.append(f"item {i}: not an object")
            continue
        did = str(obj.get("id", "")).strip()
        if did not in expected_ids and i < len(expected_ids) and not did:
            did = expected_ids[i]  # positional fallback when the id is missing
        if did not in expected_ids:
            errors.append(f"item {i}: unknown id {did!r}")
            continue
        d, err = parse_decision(obj)
        if err:
            errors.append(f"{did}: {err}")
        elif did in out:
            errors.append(f"{did}: duplicate")
        else:
            out[did] = d
    errors += [f"{i}: missing" for i in expected_ids if i not in out]
    return out, errors


def parse_single(text: str) -> tuple[dict | None, str | None]:
    try:
        data = _extract_json(text)
    except (ValueError, json.JSONDecodeError) as e:
        return None, f"unparseable JSON: {e}"
    if isinstance(data, list) and data:
        data = data[0]
    if not isinstance(data, dict):
        return None, "not an object"
    return parse_decision(data)
