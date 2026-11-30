"""Build `persons`, `person_items`, `persona_text` and `hb_tasks` tables.

Only non-holdout waves 1-3 items (catalog source == wave1_3_persona_json) go into
person features. Holdout items (heuristics & biases tasks and pricing) are kept
separately in `hb_tasks` / `pricing` and never mixed into features.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from twin.data.load import (
    HOLDOUT_SOURCE,
    PERSONA_SOURCE,
    PRICING_BLOCK,
    catalog_columns,
    column_meta,
    load_responses,
    load_wave_split,
)

DEMOGRAPHICS = {
    "QID11": "region",
    "QID12": "sex",
    "QID13": "age_band",
    "QID14": "education",
    "QID15": "race",
    "QID16": "citizen",
    "QID17": "marital_status",
    "QID18": "religion",
    "QID19": "religious_attendance",
    "QID20": "party",
    "QID21": "income_band",
    "QID22": "ideology",
    "QID23": "household_size",
    "QID24": "employment",
}
# Demographics whose numeric code is ordinal (higher = more); the rest are nominal.
ORDINAL_DEMOGRAPHICS = ["age_band", "education", "income_band", "ideology", "household_size"]


def persona_columns(catalog_dir: Path) -> list[str]:
    return catalog_columns(catalog_dir, PERSONA_SOURCE)


def holdout_columns(catalog_dir: Path) -> list[str]:
    return catalog_columns(catalog_dir, HOLDOUT_SOURCE)


def persona_numeric(catalog_dir: Path) -> pd.DataFrame:
    """Wide numeric responses restricted to persona (non-holdout) columns."""
    df = load_responses(catalog_dir, "wave1_3", label=False)
    return df[persona_columns(catalog_dir)]


def build_persons(catalog_dir: Path) -> pd.DataFrame:
    num = load_responses(catalog_dir, "wave1_3", label=False)
    lab = load_responses(catalog_dir, "wave1_3", label=True)
    out = pd.DataFrame(index=num.index)
    for qid, name in DEMOGRAPHICS.items():
        out[name] = lab[qid].astype("string")
        out[f"{name}_code"] = num[qid].astype("Int64")
    # Ideology is coded 1=very conservative .. 5=very liberal; keep as-is and document.
    return out.reset_index()


def build_person_items(catalog_dir: Path) -> pd.DataFrame:
    """Long table of every non-holdout waves 1-3 item answered by each person."""
    cols = persona_columns(catalog_dir)
    num = load_responses(catalog_dir, "wave1_3", label=False)[cols]
    lab = load_responses(catalog_dir, "wave1_3", label=True)[cols]
    meta = column_meta(catalog_dir).set_index("item_id")

    raw = lab.astype("string").reset_index().melt(id_vars="pid", var_name="item_id", value_name="answer_raw")
    nums = (
        num.apply(pd.to_numeric, errors="coerce")
        .reset_index()
        .melt(id_vars="pid", var_name="item_id", value_name="answer_numeric")
    )
    long = raw.merge(nums, on=["pid", "item_id"])
    long = long[long["answer_raw"].notna() | long["answer_numeric"].notna()]
    m = meta.loc[long["item_id"], ["qid", "block", "qtype", "question_text", "row_label"]].reset_index(drop=True)
    long = pd.concat([long.reset_index(drop=True), m], axis=1)
    return long[["pid", "item_id", "qid", "block", "qtype", "question_text", "row_label", "answer_raw", "answer_numeric"]]


def build_persona_text(wave_split_dir: Path) -> pd.DataFrame:
    """Official waves 1-3 persona text (non-holdout) from the wave_split config."""
    ws = load_wave_split(wave_split_dir, columns=["pid", "wave1_3_persona_text"])
    return ws.rename(columns={"wave1_3_persona_text": "persona_text"}).reset_index()


def build_hb_tasks(catalog_dir: Path) -> pd.DataFrame:
    """(Stretch) Heuristics & biases holdout answers, waves 1-3 and wave 4, long format.

    `condition` is the block name; for between-subject experiments each person sees
    only one condition, so rows with no answer in either wave are dropped.
    """
    meta = column_meta(catalog_dir)
    meta = meta[(meta["source"] == HOLDOUT_SOURCE) & (meta["block"] != PRICING_BLOCK)]
    cols = meta["item_id"].tolist()
    w3 = load_responses(catalog_dir, "wave1_3", label=False)
    w4 = load_responses(catalog_dir, "wave4", label=False)
    missing_w4 = [c for c in cols if c not in w4.columns]
    a3 = w3[cols].reset_index().melt(id_vars="pid", var_name="item_id", value_name="answer_w3")
    a4 = w4.reindex(columns=cols).reset_index().melt(id_vars="pid", var_name="item_id", value_name="answer_w4")
    long = a3.merge(a4, on=["pid", "item_id"], how="outer")
    long = long[long["answer_w3"].notna() | long["answer_w4"].notna()]
    long = long.merge(meta[["item_id", "qid", "block", "qtype"]].rename(columns={"block": "condition"}), on="item_id")
    long.attrs["items_missing_in_wave4"] = missing_w4
    return long.reset_index(drop=True)
