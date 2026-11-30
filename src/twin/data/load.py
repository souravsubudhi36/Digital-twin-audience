"""Raw-data loaders for Twin-2K-500 (catalog, response CSVs, wave_split personas)."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd

PERSONA_SOURCE = "wave1_3_persona_json"   # non-holdout waves 1-3 items
HOLDOUT_SOURCE = "wave4_Q_wave1_3_A"      # holdout items (H&B tasks + pricing)
PRICING_BLOCK = "Product Preferences - Pricing"


@lru_cache(maxsize=4)
def load_catalog(catalog_dir: Path) -> tuple[dict, ...]:
    with open(catalog_dir / "question_catalog.json") as f:
        return tuple(json.load(f))


def catalog_columns(catalog_dir: Path, source: str) -> list[str]:
    """All CSV columns belonging to catalog entries from `source`."""
    cols: list[str] = []
    for q in load_catalog(catalog_dir):
        if q["source"] == source:
            cols.extend(q["csv_columns"])
    return cols


def column_meta(catalog_dir: Path) -> pd.DataFrame:
    """One row per CSV column: qid, block, type, question text, row/statement label."""
    rows = []
    for q in load_catalog(catalog_dir):
        labels = q.get("Rows") or q.get("Statements") or []
        ids = q.get("RowsID") or q.get("StatementsID") or []
        by_id = {f"{q['QuestionID']}_{i}": lab for i, lab in zip(ids, labels)}
        for c in q["csv_columns"]:
            rows.append(
                dict(
                    item_id=c,
                    qid=q["QuestionID"],
                    block=q["BlockName"].strip(),
                    qtype=q["QuestionType"],
                    selector=q.get("Settings", {}).get("Selector", ""),
                    source=q["source"],
                    question_text=q.get("QuestionText", ""),
                    row_label=by_id.get(c, ""),
                )
            )
    return pd.DataFrame(rows)


def load_responses(catalog_dir: Path, which: str = "wave1_3", label: bool = False) -> pd.DataFrame:
    name = f"{which}_response{'_label' if label else ''}.csv"
    return pd.read_csv(catalog_dir / name, low_memory=False).set_index("pid").sort_index()


def load_wave_split(wave_split_dir: Path, columns: list[str] | None = None) -> pd.DataFrame:
    files = sorted(wave_split_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet chunks in {wave_split_dir}; run `make data` first")
    df = pd.concat([pd.read_parquet(f, columns=columns) for f in files], ignore_index=True)
    return df.set_index("pid").sort_index()
