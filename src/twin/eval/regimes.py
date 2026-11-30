"""Evaluation regimes A (cold-start persons), B (warm-start persons), C (new products).

Each split yields a `Split` with train rows, test rows and (regime B) the revealed rows
of the test persons. Splits are always by person; test persons never appear in train.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd


@dataclass
class Split:
    regime: str
    fold: int
    k: int | None
    train: pd.DataFrame
    test: pd.DataFrame
    revealed: pd.DataFrame | None = None  # regime B only: test persons' revealed rows

    @property
    def name(self) -> str:
        return f"{self.regime}{'' if self.k is None else f'_k{self.k}'}"


def load_eval_frame(processed_dir) -> pd.DataFrame:
    """Pricing rows with fold assignments. y = wave 3 (truth), y_retest = wave 4."""
    p = pd.read_parquet(processed_dir / "pricing.parquet")
    pf = pd.read_parquet(processed_dir / "person_folds.parquet")
    prf = pd.read_parquet(processed_dir / "product_folds.parquet")
    df = p.merge(pf, on="pid").merge(prf, on="product_id")
    return df.rename(columns={"bought_w3": "y", "bought_w4": "y_retest"})


def reveal_mask(df: pd.DataFrame, k: int, seed: int) -> np.ndarray:
    """Per person, reveal k items stratified by price: sort the person's 40 items by
    price, cut into k equal strata, pick one at random from each stratum."""
    rng = np.random.default_rng(seed)
    mask = np.zeros(len(df), dtype=bool)
    order = df.reset_index(drop=True).sort_values(["pid", "price", "product_id"])
    for _, idx in order.groupby("pid", sort=True).indices.items():
        rows = order.index.to_numpy()[idx]
        strata = np.array_split(rows, k)
        mask[[s[rng.integers(len(s))] for s in strata]] = True
    return mask


def regime_a(df: pd.DataFrame, n_folds: int) -> Iterator[Split]:
    for f in range(n_folds):
        te = df.person_fold == f
        yield Split("A", f, None, df[~te], df[te])


def regime_b(df: pd.DataFrame, n_folds: int, ks=(5, 10, 20), seed: int = 0) -> Iterator[Split]:
    for k in ks:
        for f in range(n_folds):
            te = df.person_fold == f
            test_all = df[te].reset_index(drop=True)
            m = reveal_mask(test_all, k, seed + 1000 * k + f)
            yield Split("B", f, k, df[~te], test_all[~m], test_all[m])


def regime_c(df: pd.DataFrame, n_folds: int) -> Iterator[Split]:
    """Fold f pairs person fold f with product fold f: train on other persons x other
    products; test on fold-f persons x held-out products (strict cold start on both)."""
    for f in range(n_folds):
        te_p, te_j = df.person_fold == f, df.product_fold == f
        yield Split("C", f, None, df[~te_p & ~te_j], df[te_p & te_j])


def all_splits(df: pd.DataFrame, cfg: dict, regimes=("A", "B", "C")) -> Iterator[Split]:
    n = cfg["n_person_folds"]
    if "A" in regimes:
        yield from regime_a(df, n)
    if "B" in regimes:
        yield from regime_b(df, n, tuple(cfg["warm_ks"]), cfg["seed"])
    if "C" in regimes:
        yield from regime_c(df, n)
