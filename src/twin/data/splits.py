"""Person-level and product-level fold assignments (seeded, reproducible)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def person_folds(pids: list[int] | np.ndarray, n_folds: int, seed: int) -> pd.DataFrame:
    """Each person gets exactly one fold in [0, n_folds). Splits are by person."""
    pids = np.sort(np.asarray(pids))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(pids))
    fold = np.empty(len(pids), dtype=int)
    fold[order] = np.arange(len(pids)) % n_folds
    return pd.DataFrame({"pid": pids, "person_fold": fold})


def product_folds(product_ids: list[str], n_folds: int, seed: int) -> pd.DataFrame:
    """Regime C: each product held out in exactly one fold (40 products / 5 = 8 per fold)."""
    ids = np.sort(np.asarray(product_ids))
    rng = np.random.default_rng(seed + 1)
    order = rng.permutation(len(ids))
    fold = np.empty(len(ids), dtype=int)
    fold[order] = np.arange(len(ids)) % n_folds
    return pd.DataFrame({"product_id": ids, "product_fold": fold})


def smoke_sample(pids: list[int] | np.ndarray, n: int, seed: int) -> list[int]:
    rng = np.random.default_rng(seed + 2)
    return sorted(int(p) for p in rng.choice(np.asarray(pids), size=n, replace=False))


def llm_sample(persons: pd.DataFrame, folds: pd.DataFrame, smoke_pids: list[int], n_per_fold: int,
               seed: int, strata: tuple[str, ...] = ("age_band", "income_band")) -> list[int]:
    """Person sample for paid LLM runs: n_per_fold persons from every person fold, always
    containing the smoke persons, stratified on demographics only (never on outcomes)."""
    rng = np.random.default_rng(seed + 3)
    d = persons[["pid", *strata]].merge(folds[["pid", "person_fold"]], on="pid")
    d["stratum"] = d[list(strata)].astype(str).agg("|".join, axis=1)
    chosen = []
    for _, g in d.groupby("person_fold"):
        keep = list(g.pid[g.pid.isin(smoke_pids)])
        rest = g[~g.pid.isin(keep)]
        need = n_per_fold - len(keep)
        # proportional allocation by stratum (largest remainder), then random within stratum
        share = rest.stratum.value_counts() / len(rest) * need
        alloc = np.floor(share).astype(int)
        alloc[(share - alloc).sort_values(ascending=False).index[: need - alloc.sum()]] += 1
        for s, n in alloc.items():
            pool = rest.pid[rest.stratum == s].to_numpy()
            keep += list(rng.choice(pool, size=min(n, len(pool)), replace=False))
        chosen += keep
    return sorted(int(p) for p in chosen)
