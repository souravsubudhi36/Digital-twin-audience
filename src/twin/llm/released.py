"""Released LLM simulation outputs shipped with Twin-2K-500 (GPT-4.1 / 4.1-mini / Gemini).

The formatted CSVs hold pricing answers in columns `{k}_Q295` (k = display slot 1..40,
1 = would buy, 2 = would not). Product identity is not in the file, so answers are
mapped to products via our pricing table on (pid, slot). Row 0 is a description row.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SIM_DIR = "LLM_simulation_results"
SPEC_DIR = "llm_simulations_all_specifications"
MAIN_DIR = "GPT4.1-mini-simulation-llm-vs-human"


def read_formatted_pricing(path: Path) -> pd.DataFrame:
    """Long table (pid, slot, answer) with answer 1 = buy, 0 = no buy, NaN = missing."""
    d = pd.read_csv(path, low_memory=False).iloc[1:]  # drop description row
    cols = [c for c in d.columns if c.endswith("_Q295")]
    long = d[["TWIN_ID", *cols]].melt(id_vars="TWIN_ID", var_name="col", value_name="raw")
    long["pid"] = pd.to_numeric(long.TWIN_ID, errors="coerce").astype("Int64")
    long["slot"] = long.col.str.split("_").str[0].astype(int)
    raw = pd.to_numeric(long.raw, errors="coerce")
    long["answer"] = np.where(raw == 1, 1.0, np.where(raw == 2, 0.0, np.nan))
    return long[["pid", "slot", "answer"]].dropna(subset=["pid"]).astype({"pid": int})


def list_specs(raw_dir: Path) -> dict[str, Path]:
    """Spec name -> LLM-imputed formatted CSV."""
    base = Path(raw_dir) / SIM_DIR
    out = {"Text Persona (main release) - GPT4.1-mini": base / MAIN_DIR / "responses_llm_imputed_formatted.csv"}
    for d in sorted((base / SPEC_DIR).iterdir()):
        f = d / "csv_comparison" / "csv_formatted" / "responses_llm_imputed_formatted.csv"
        if f.exists():
            out[d.name] = f
    return out


def human_reference(raw_dir: Path) -> dict[str, Path]:
    base = Path(raw_dir) / SIM_DIR / MAIN_DIR
    return {"wave1_3": base / "responses_wave1_3_formatted.csv", "wave4": base / "responses_wave4_formatted.csv"}


def released_predictions(raw_dir: Path, pricing: pd.DataFrame) -> pd.DataFrame:
    """One row per (spec, pid, product) with the released LLM answer joined to our pricing rows."""
    frames = []
    for spec, path in list_specs(raw_dir).items():
        a = read_formatted_pricing(path)
        frames.append(pricing.merge(a, on=["pid", "slot"], how="left").assign(spec=spec))
    return pd.concat(frames, ignore_index=True)
