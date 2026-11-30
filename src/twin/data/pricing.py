"""Build the `pricing` and `products` tables from the wave_split JSON.

Key facts (see docs/DATA_NOTES.md):
- `QID9_k` is a *display slot*, not a product: product order was randomized per person,
  so the same QID shows different products to different people. Product identity is
  parsed from the question text.
- Each person sees each of the 40 products once at a random *price level*: price =
  ref_price x {0, 0.2, 0.4, ..., 2.0} (11 levels, each shown equally often). The
  reference price (multiplier 1.0) is product-specific ($0.88 cat food .. $29.99 ham).
- Wave 4 repeats the exact same product/slot/price per person.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from twin.data.load import PRICING_BLOCK, load_catalog, load_wave_split

PRICE_RE = re.compile(
    r"product category: (?P<category>.*?)\. Suppose you are in a grocery store, and you see "
    r"the following product in that category: (?P<product>.*?)\. The product is priced at: "
    r"\$(?P<price>[\d,]+\.\d\d)\.",
    re.S,
)
YES = "Yes, I would purchase the product"
NO = "No, I would not purchase the product"


def parse_pricing_question(text: str) -> tuple[str, str, float]:
    m = PRICE_RE.search(text)
    if not m:
        raise ValueError(f"cannot parse pricing question: {text[:200]!r}")
    return m["category"].strip(), m["product"].strip(), float(m["price"].replace(",", ""))


def _answer_to_buy(ans: dict | None) -> int:
    text = (ans or {}).get("SelectedText")
    if text == YES:
        return 1
    if text == NO:
        return 0
    raise ValueError(f"unexpected pricing answer: {ans!r}")


def _iter_pricing(blocks_json: str):
    for block in json.loads(blocks_json):
        if block["BlockName"].strip() != PRICING_BLOCK:
            continue
        for q in block["Questions"]:
            if q["QuestionType"] == "MC":
                yield q


def product_catalog(catalog_dir: Path) -> pd.DataFrame:
    """Canonical product list, ordered as in question_catalog.json -> product_id P01..P40."""
    rows = []
    for q in load_catalog(catalog_dir):
        if q["BlockName"].strip() == PRICING_BLOCK and q["QuestionType"] == "MC":
            cat, prod, _ = parse_pricing_question(q["QuestionText"])
            rows.append(dict(category=cat, product_name=prod))
    df = pd.DataFrame(rows)
    df.insert(0, "product_id", [f"P{i + 1:02d}" for i in range(len(df))])
    df["description"] = df["category"] + ": " + df["product_name"]
    return df


def build_pricing(wave_split_dir: Path, catalog_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (pricing, products).

    pricing: pid, product_id, slot, price, bought_w3, bought_w4
    """
    products = product_catalog(catalog_dir)
    name_to_id = dict(zip(products["product_name"], products["product_id"]))
    ws = load_wave_split(wave_split_dir, columns=["pid", "wave4_Q_wave1_3_A", "wave4_Q_wave4_A"])

    rows = []
    for pid, r in ws.iterrows():
        w4 = {q["QuestionID"]: q for q in _iter_pricing(r["wave4_Q_wave4_A"])}
        for q in _iter_pricing(r["wave4_Q_wave1_3_A"]):
            cat, prod, price = parse_pricing_question(q["QuestionText"])
            q4 = w4[q["QuestionID"]]
            cat4, prod4, price4 = parse_pricing_question(q4["QuestionText"])
            if (prod4, price4) != (prod, price):
                raise ValueError(f"pid {pid} {q['QuestionID']}: wave 4 condition differs from wave 3")
            rows.append(
                dict(
                    pid=int(pid),
                    product_id=name_to_id[prod],
                    slot=int(q["QuestionID"].split("_")[1]),
                    price=price,
                    bought_w3=_answer_to_buy(q.get("Answers")),
                    bought_w4=_answer_to_buy(q4.get("Answers")),
                )
            )
    pricing = pd.DataFrame(rows).sort_values(["pid", "product_id"]).reset_index(drop=True)
    pricing["is_free"] = (pricing["price"] == 0).astype(int)
    pricing, products = add_price_levels(pricing, products)
    return pricing, products


def add_price_levels(pricing: pd.DataFrame, products: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recover each product's 10 paid price levels and its reference price (level 5,
    multiplier 1.0); add price_level (0..10) and price_ratio (= level / 5)."""
    refs, levels = {}, {}
    for pid, s in pricing[pricing.price > 0].groupby("product_id").price:
        lv = np.sort(s.unique())
        if len(lv) != 10 or not np.allclose(lv / lv[4], np.arange(1, 11) / 5, atol=0.02):
            raise ValueError(f"{pid}: unexpected price levels {lv}")
        refs[pid], levels[pid] = float(lv[4]), lv
    lvl = np.zeros(len(pricing), dtype=int)
    for i, (pid, price) in enumerate(zip(pricing.product_id, pricing.price)):
        if price > 0:
            lvl[i] = int(np.argmin(np.abs(levels[pid] - price))) + 1
    pricing = pricing.assign(price_level=lvl, price_ratio=lvl / 5.0, ref_price=pricing.product_id.map(refs))
    products = products.assign(ref_price=products.product_id.map(refs))
    return pricing, products
