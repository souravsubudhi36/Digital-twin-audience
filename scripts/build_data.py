"""Milestone 1: build tidy tables in data/processed/ and print/save sanity checks."""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from twin.config import load_data_config
from twin.data import persons as P
from twin.data.pricing import build_pricing
from twin.data.splits import person_folds, product_folds, smoke_sample
from twin.features.traits import score_traits

PRICE_BINS = [-0.01, 0, 1, 2, 5, 10, 20, 40, 60]


def sanity(pricing: pd.DataFrame, products: pd.DataFrame, persons: pd.DataFrame) -> dict:
    p = pricing
    agree = (p.bought_w3 == p.bought_w4)
    by_bucket = (
        p.assign(price_bucket=pd.cut(p.price, PRICE_BINS).astype(str))
        .groupby("price_bucket", sort=False)
        .agg(n=("bought_w3", "size"), buy_rate_w3=("bought_w3", "mean"), buy_rate_w4=("bought_w4", "mean"),
             retest_agreement=("bought_w3", lambda s: agree[s.index].mean()))
    )
    by_bucket = by_bucket.loc[[str(b) for b in pd.cut(pd.Series(PRICE_BINS[1:]), PRICE_BINS).cat.categories]]
    by_level = (
        p.assign(agree=agree.values).groupby("price_ratio")
        .agg(n=("bought_w3", "size"), buy_rate_w3=("bought_w3", "mean"), retest_agreement=("agree", "mean"))
    )
    per_person = p.groupby("pid").agg(buy_rate=("bought_w3", "mean"), agree=("bought_w3", lambda s: agree[s.index].mean()))
    per_product = (
        p.merge(products[["product_id", "category"]], on="product_id")
        .assign(agree=agree.values)
        .groupby(["product_id", "category"])
        .agg(ref_price=("ref_price", "first"), buy_rate_w3=("bought_w3", "mean"), buy_rate_free=("bought_w3", lambda s: s[p.loc[s.index, "is_free"] == 1].mean()),
             retest_agreement=("agree", "mean"))
        .sort_values("buy_rate_w3")
    )
    # Pricing test-retest is the ceiling. For binary items the Twin-2K-500 accuracy
    # metric reduces to exact match, so it equals the agreement rate.
    return {
        "n_persons": int(p.pid.nunique()),
        "n_persons_in_persons_table": int(len(persons)),
        "n_products": int(p.product_id.nunique()),
        "rows_per_person": sorted(p.groupby("pid").size().unique().tolist()),
        "n_rows": int(len(p)),
        "price_min": float(p.price.min()),
        "price_max": float(p.price.max()),
        "price_median": float(p.price.median()),
        "n_distinct_prices": int(p.price.nunique()),
        "share_zero_price": float(p.is_free.mean()),
        "zero_price_rows_per_person": {int(k): int(v) for k, v in p.groupby("pid").is_free.sum().value_counts().sort_index().items()},
        "buy_rate_w3": float(p.bought_w3.mean()),
        "buy_rate_w4": float(p.bought_w4.mean()),
        "buy_rate_by_price_bucket": by_bucket.round(4).reset_index().to_dict(orient="records"),
        "buy_rate_by_price_ratio": by_level.round(4).reset_index().to_dict(orient="records"),
        "ref_price_range": [float(products.ref_price.min()), float(products.ref_price.max())],
        "test_retest_agreement": float(agree.mean()),
        "test_retest_agreement_free": float(agree[p.is_free == 1].mean()),
        "test_retest_agreement_paid": float(agree[p.is_free == 0].mean()),
        "test_retest_balanced_accuracy": float(
            0.5 * ((p.bought_w4[p.bought_w3 == 1] == 1).mean() + (p.bought_w4[p.bought_w3 == 0] == 0).mean())
        ),
        "person_buy_rate_quantiles": per_person.buy_rate.quantile([0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]).round(3).to_dict(),
        "person_retest_agreement_quantiles": per_person.agree.quantile([0, 0.1, 0.5, 0.9, 1]).round(3).to_dict(),
        "per_product": per_product.round(3).reset_index().to_dict(orient="records"),
    }


def to_markdown(s: dict) -> str:
    lines = ["# Milestone 1 sanity checks", ""]
    for k, v in s.items():
        if k in ("buy_rate_by_price_bucket", "buy_rate_by_price_ratio", "per_product"):
            continue
        lines.append(f"- **{k}**: {v}")
    lines += ["", "## Buy rate by price bucket (wave 3 ground truth)", "", pd.DataFrame(s["buy_rate_by_price_bucket"]).to_markdown(index=False)]
    lines += ["", "## Buy rate by price level (price / reference price)", "", pd.DataFrame(s["buy_rate_by_price_ratio"]).to_markdown(index=False)]
    lines += ["", "## Per product (sorted by buy rate)", "", pd.DataFrame(s["per_product"]).to_markdown(index=False), ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    a = ap.parse_args()
    c = load_data_config(a.config)
    c.processed_dir.mkdir(parents=True, exist_ok=True)
    c.results_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    pricing, products = build_pricing(c.wave_split_dir, c.catalog_dir)
    persons = P.build_persons(c.catalog_dir)
    person_items = P.build_person_items(c.catalog_dir)
    persona_text = P.build_persona_text(c.wave_split_dir)
    traits = score_traits(P.persona_numeric(c.catalog_dir)).reset_index()
    hb = P.build_hb_tasks(c.catalog_dir)

    folds = person_folds(persons.pid.to_numpy(), c.n_person_folds, c.seed)
    pfolds = product_folds(products.product_id.tolist(), c.n_product_folds, c.seed)
    smoke = smoke_sample(persons.pid.to_numpy(), c.smoke_n_persons, c.seed)
    folds["smoke"] = folds.pid.isin(smoke)

    out = c.processed_dir
    pricing.to_parquet(out / "pricing.parquet", index=False)
    products.to_parquet(out / "products.parquet", index=False)
    persons.to_parquet(out / "persons.parquet", index=False)
    person_items.to_parquet(out / "person_items.parquet", index=False)
    persona_text.to_parquet(out / "persona_text.parquet", index=False)
    traits.to_parquet(out / "trait_scores.parquet", index=False)
    hb.to_parquet(out / "hb_tasks.parquet", index=False)
    folds.to_parquet(out / "person_folds.parquet", index=False)
    pfolds.to_parquet(out / "product_folds.parquet", index=False)

    s = sanity(pricing, products, persons)
    s["n_person_items_rows"] = int(len(person_items))
    s["n_persona_item_columns"] = int(person_items.item_id.nunique())
    s["n_trait_scores"] = int(traits.shape[1] - 1)
    s["n_hb_rows"] = int(len(hb))
    s["build_seconds"] = round(time.time() - t0, 1)
    (c.results_dir / "sanity.json").write_text(json.dumps(s, indent=2, default=float))
    (c.results_dir / "sanity.md").write_text(to_markdown(s))
    (c.results_dir / "config.json").write_text(json.dumps({k: str(v) for k, v in c.__dict__.items()}, indent=2))
    print(to_markdown(s))


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
