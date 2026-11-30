"""Fail if any holdout item (H&B tasks or pricing) can reach a person's features."""
import re

import pandas as pd

from twin.data.load import HOLDOUT_SOURCE, PRICING_BLOCK, load_catalog
from twin.data.persons import DEMOGRAPHICS, holdout_columns, persona_columns, persona_numeric
from twin.features.traits import scored_columns


def _holdout_probe_strings(catalog_dir, min_len=40):
    probes = set()
    for q in load_catalog(catalog_dir):
        if q["source"] != HOLDOUT_SOURCE:
            continue
        for s in [q.get("QuestionText", "")] + q.get("Rows", []) + q.get("Statements", []):
            s = (s or "").strip()
            if len(s) >= min_len:
                probes.add(s[:80])
    # Pricing questions carry per-person prices, so also probe the fixed template text.
    probes |= {"Would you or would you not purchase this product", "The product is priced at",
               "Yes, I would purchase the product"}
    return sorted(probes)


def test_persona_and_holdout_columns_disjoint(cfg):
    assert not set(persona_columns(cfg.catalog_dir)) & set(holdout_columns(cfg.catalog_dir))


def test_person_items_contain_no_holdout_items(cfg, load):
    items = load("person_items")
    hold = set(holdout_columns(cfg.catalog_dir))
    assert not set(items.item_id) & hold
    assert not (items.block == PRICING_BLOCK).any()
    assert set(items.item_id) <= set(persona_columns(cfg.catalog_dir))


def test_trait_scorer_reads_only_persona_columns(cfg):
    pcols = persona_columns(cfg.catalog_dir)
    used = scored_columns(pcols)
    assert used <= set(pcols), sorted(used - set(pcols))[:10]
    assert not used & set(holdout_columns(cfg.catalog_dir))
    assert not set(persona_numeric(cfg.catalog_dir).columns) & set(holdout_columns(cfg.catalog_dir))


def test_demographics_are_persona_items(cfg):
    assert set(DEMOGRAPHICS) <= set(persona_columns(cfg.catalog_dir))


def test_feature_tables_have_no_holdout_columns(cfg, load):
    hold = set(holdout_columns(cfg.catalog_dir))
    for name in ["persons", "trait_scores"]:
        cols = set(load(name).columns)
        assert not cols & hold, name
        assert not {c for c in cols if re.search(r"bought|price|QID9_", c)}, name


def test_persona_text_has_no_holdout_text(cfg, load):
    texts = load("persona_text").persona_text
    probes = _holdout_probe_strings(cfg.catalog_dir)
    assert len(probes) > 50
    for pid, t in zip(load("persona_text").pid, texts):
        for p in probes:
            assert p not in t, f"holdout text leaked into persona of pid {pid}: {p!r}"


def test_persona_text_has_no_product_names(load):
    names = load("products").product_name
    texts = load("persona_text").persona_text
    sample = texts.iloc[::25]  # product names are long and specific; a sample suffices
    for n in names:
        assert not sample.str.contains(n, regex=False).any(), n
