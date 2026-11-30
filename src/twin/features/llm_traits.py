"""H1: one LLM call per person reads the persona text (waves 1-3, non-holdout, including
open-ended answers) and scores 10 consumer-relevant latent traits 1-10 with a one-line
justification. The scores become extra person features for S2 / S3.

The system prompt and persona block are identical to the LLM-twin prompts (M4), so the
cached persona prefix can be shared.
"""
from __future__ import annotations

import json

import pandas as pd

from twin.llm.parse import _extract_json
from twin.llm.prompts import SYSTEM, _persona_block

TRAITS = {
    "price_consciousness": "how strongly price drives their purchases",
    "deal_seeking": "how much they hunt for discounts, coupons and bargains",
    "brand_loyalty": "how much they stick to familiar brands",
    "novelty_seeking": "how much they like trying new products",
    "health_orientation": "how much health and nutrition guide their choices",
    "environmental_concern": "how much environmental impact guides their choices",
    "impulsiveness": "how often they buy on impulse",
    "quality_focus": "how much they prioritise quality over cost",
    "convenience_focus": "how much they value convenience and saving time",
    "social_influence": "how much others' opinions and trends affect what they buy",
}

_TRAIT = {"type": "object", "properties": {"score": {"type": "integer"}, "justification": {"type": "string"}},
          "required": ["score", "justification"], "additionalProperties": False}
SCHEMA = {"type": "object", "properties": {k: _TRAIT for k in TRAITS}, "required": list(TRAITS),
          "additionalProperties": False}

TASK = ("## Task\nBased only on the persona profile above, rate this person as a grocery shopper on each trait below, "
        "from 1 (very low) to 10 (very high). Give each score a one-line justification that cites what in the "
        "profile supports it. If the profile says little about a trait, give your best estimate near the middle.\n\n"
        + "\n".join(f"- {k}: {v}" for k, v in TRAITS.items()))


def trait_request(model: str, persona: str, effort: str = "low", max_tokens: int = 4000) -> dict:
    return {"model": model, "max_tokens": max_tokens, "system": SYSTEM,
            "messages": [{"role": "user", "content": [_persona_block(persona, "full"), {"type": "text", "text": TASK}]}],
            "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA}}}


def parse_traits(text: str) -> tuple[dict | None, str | None]:
    try:
        d = _extract_json(text)
    except (ValueError, json.JSONDecodeError) as e:
        return None, f"unparseable: {e}"
    out, missing = {}, []
    for k in TRAITS:
        v = d.get(k) if isinstance(d, dict) else None
        s = v.get("score") if isinstance(v, dict) else v
        try:
            out[k] = min(max(float(s), 1.0), 10.0)
            out[k + "_why"] = (v.get("justification", "") if isinstance(v, dict) else "")[:300]
        except (TypeError, ValueError):
            missing.append(k)
    return (out, None) if not missing else (out or None, f"missing traits: {missing}")


def trait_frame(records: dict[int, dict]) -> pd.DataFrame:
    """{pid: parsed} -> numeric trait frame (pid index, llm_<trait> columns)."""
    df = pd.DataFrame.from_dict(records, orient="index")
    return df[[k for k in TRAITS]].add_prefix("llm_").astype(float)
