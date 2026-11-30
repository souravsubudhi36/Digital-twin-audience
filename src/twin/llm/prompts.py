"""Prompts for the LLM twins.

Layout (prompt-cache friendly): a fixed system prompt, then the persona block (with a
cache breakpoint), then the task text. Every variant for the same person therefore
shares the cached persona prefix.

* persona block: L1 = the person's official waves 1-3 *non-holdout* persona text;
  L2 = demographics only.
* phrasing "P1" (paper style, first person): answer as the individual, consistent with
  their past answers. "P2": third-person prediction by a consumer-behaviour analyst.
* order "survey": products in the order this person actually saw them (their slots);
  "reversed": the opposite order.
* mode "batch": all 40 products in one call; "single": one product per call.

Product wording, prices and options copy the original survey question.
"""
from __future__ import annotations

import pandas as pd

SYSTEM = ("You take part in a research study that simulates survey respondents. Read the persona "
          "profile carefully and follow the task instructions exactly.")

PERSONA_HEADER = {
    "full": "## Persona profile\nThe person answered the following survey questions in earlier survey waves:\n\n",
    "demographics": "## Persona profile\nThe only information available about the person is their demographics:\n\n",
}

INTRO = {
    "P1": ("## Task\nAnswer the questions below as the individual described in the persona profile above would "
           "answer them. Stay consistent with their past answers, personality, values, habits and budget.\n\n"
           "For each product: Please consider the following product category. Suppose you are in a grocery "
           "store, and you see the following product in that category at the price shown. Would you or would you "
           "not purchase the product?"),
    "P2": ("## Task\nYou are an expert in consumer behaviour. Using everything the profile above reveals about this "
           "specific person, predict how they answered a shopping question. For each product they were told: "
           "\"Suppose you are in a grocery store, and you see the following product at the price shown. Would you or "
           "would you not purchase the product?\" They could answer \"Yes, I would purchase the product\" or "
           "\"No, I would not purchase the product\"."),
}

OUTRO_BATCH = {
    "P1": ("\n\nReturn one entry per product, in the order listed, with: id; buy (true if you would purchase the "
           "product, false if not); probability (your probability, from 0 to 1, that you would purchase it); and "
           "reason (one short sentence, in the person's own voice)."),
    "P2": ("\n\nReturn one entry per product, in the order listed, with: id; buy (true if this person answered Yes); "
           "probability (from 0 to 1, how likely it is that this person answered Yes); and reason (one short "
           "sentence explaining the prediction)."),
}

OUTRO_SINGLE = {
    "P1": ("\n\nReturn: buy (true if you would purchase the product, false if not); probability (your probability, "
           "from 0 to 1, that you would purchase it); and reason (one short sentence, in the person's own voice)."),
    "P2": ("\n\nReturn: buy (true if this person answered Yes); probability (from 0 to 1, how likely it is that this "
           "person answered Yes); and reason (one short sentence explaining the prediction)."),
}

_DECISION = {"type": "object",
             "properties": {"buy": {"type": "boolean"}, "probability": {"type": "number"}, "reason": {"type": "string"}},
             "required": ["buy", "probability", "reason"], "additionalProperties": False}
_ITEM = {"type": "object",
         "properties": {"id": {"type": "string"}, **_DECISION["properties"]},
         "required": ["id", "buy", "probability", "reason"], "additionalProperties": False}
SCHEMA_BATCH = {"type": "object", "properties": {"decisions": {"type": "array", "items": _ITEM}},
                "required": ["decisions"], "additionalProperties": False}
SCHEMA_SINGLE = _DECISION

DEMOGRAPHIC_FIELDS = [
    ("region", "Region of the United States"), ("sex", "Sex assigned at birth"), ("age_band", "Age"),
    ("education", "Highest level of schooling"), ("race", "Race or origin"), ("citizen", "US citizen"),
    ("marital_status", "Marital status"), ("religion", "Religion"),
    ("religious_attendance", "Attendance at religious services"), ("party", "Political party"),
    ("income_band", "Household income"), ("ideology", "Political ideology"),
    ("household_size", "Household size"), ("employment", "Employment status"),
]


def demographics_text(person: pd.Series) -> str:
    return "\n".join(f"{label}: {person[col]}" for col, label in DEMOGRAPHIC_FIELDS if pd.notna(person.get(col)))


def price_str(price: float) -> str:
    return f"${price:,.2f}"


def product_line(item_id: str, row) -> str:
    return (f"[{item_id}] Product category: {row.category}. Product: {row.product_name}. "
            f"The product is priced at: {price_str(row.price)}.")


def order_items(items: pd.DataFrame, order: str) -> pd.DataFrame:
    """items: one person's 40 pricing rows joined with products (needs slot)."""
    s = items.sort_values("slot")
    return s.iloc[::-1] if order == "reversed" else s


def _persona_block(persona: str, kind: str) -> dict:
    return {"type": "text", "text": PERSONA_HEADER[kind] + persona, "cache_control": {"type": "ephemeral"}}


def batch_request(model: str, persona: str, kind: str, items: pd.DataFrame, phrasing: str, order: str,
                  effort: str, max_tokens: int) -> tuple[dict, dict[str, str]]:
    """Returns (request kwargs, {item id -> product_id})."""
    items = order_items(items, order)
    ids = {f"item{n + 1}": pid for n, pid in enumerate(items.product_id)}
    lines = "\n".join(product_line(i, r) for i, r in zip(ids, items.itertuples()))
    task = INTRO[phrasing] + "\n\nProducts:\n" + lines + OUTRO_BATCH[phrasing]
    req = {"model": model, "max_tokens": max_tokens, "system": SYSTEM,
           "messages": [{"role": "user", "content": [_persona_block(persona, kind), {"type": "text", "text": task}]}],
           "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA_BATCH}}}
    return req, ids


def single_request(model: str, persona: str, kind: str, row, phrasing: str, effort: str, max_tokens: int) -> dict:
    task = INTRO[phrasing] + "\n\nProduct:\n" + product_line("item1", row) + OUTRO_SINGLE[phrasing]
    return {"model": model, "max_tokens": max_tokens, "system": SYSTEM,
            "messages": [{"role": "user", "content": [_persona_block(persona, kind), {"type": "text", "text": task}]}],
            "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA_SINGLE}}}
