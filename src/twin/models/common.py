"""Shared utilities for statistical twins: fit caching, inner person splits and a
generic warm-start wrapper (person intercept from revealed decisions)."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from twin.eval.regimes import reveal_mask
from twin.models.baselines import Model, person_offsets

EPS = 1e-4


def train_signature(train: pd.DataFrame) -> str:
    """Identifies a training set (persons x products) so fits can be reused across
    splits that share it (regime A and all k of regime B share each fold's train set)."""
    h = hashlib.sha1()
    h.update(np.sort(train["pid"].unique()).tobytes())
    h.update(",".join(sorted(train["product_id"].unique())).encode())
    h.update(str(len(train)).encode())
    return h.hexdigest()[:16]


def inner_person_split(train: pd.DataFrame, frac_val: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split training rows by person (never by row) for tuning."""
    pids = np.sort(train["pid"].unique())
    rng = np.random.default_rng(seed)
    val = set(rng.choice(pids, size=int(round(frac_val * len(pids))), replace=False).tolist())
    m = train["pid"].isin(val)
    return train[~m], train[m]


def to_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(p, EPS, 1 - EPS))


class CachedModel(Model):
    """Base for cold-start models with an expensive fit. Subclasses implement
    `_fit(train)` -> state and `_decision(state, test)` -> logits."""

    def __init__(self):
        self._cache: dict[str, object] = {}
        self._state = None

    def fit(self, train):
        key = train_signature(train)
        if key not in self._cache:
            self._cache[key] = self._fit(train)
        self._state = self._cache[key]
        return self

    def decision(self, test: pd.DataFrame) -> np.ndarray:
        return self._decision(self._state, test)

    def predict(self, test, revealed=None):
        return expit(self.decision(test))

    # to implement
    def _fit(self, train):  # pragma: no cover
        raise NotImplementedError

    def _decision(self, state, test):  # pragma: no cover
        raise NotImplementedError


class WarmOffset(Model):
    """Regime B: base model logit + per-person intercept learned from revealed
    decisions (MAP, Gaussian prior). Prior scale tau is tuned on an inner split of
    training persons: fit the base on inner-train persons, predict inner-validation
    persons cold, simulate reveals of size k, pick tau with the best log loss."""

    TAU_GRID = (0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)

    def __init__(self, base: CachedModel, inner_base: CachedModel, k: int, seed: int):
        self.base, self.inner_base, self.k, self.seed = base, inner_base, k, seed
        self.name = base.name + "_warm"

    def fit(self, train):
        tr, va = inner_person_split(train, 0.2, self.seed + 11)
        self.inner_base.fit(tr)
        va = va.reset_index(drop=True)
        m = reveal_mask(va, self.k, self.seed + 13)
        eta = self.inner_base.decision(va)
        pids, pidx = np.unique(va["pid"].to_numpy(), return_inverse=True)
        y = va["y"].to_numpy(float)
        best = None
        for tau in self.TAU_GRID:
            d = person_offsets(eta[m], y[m], pidx[m], len(pids), tau)
            p = np.clip(expit(eta[~m] + d[pidx[~m]]), 1e-6, 1 - 1e-6)
            ll = -np.mean(y[~m] * np.log(p) + (1 - y[~m]) * np.log(1 - p))
            if best is None or ll < best[0]:
                best = (ll, tau)
        self.tau = best[1]
        self.base.fit(train)
        return self

    def predict(self, test, revealed=None):
        if revealed is None:
            raise ValueError(f"{self.name} needs revealed rows (regime B)")
        pids = np.union1d(test["pid"].unique(), revealed["pid"].unique())
        pos = {p: i for i, p in enumerate(pids)}
        d = person_offsets(self.base.decision(revealed), revealed["y"].to_numpy(float),
                           revealed["pid"].map(pos).to_numpy(), len(pids), self.tau)
        return expit(self.base.decision(test) + d[test["pid"].map(pos).to_numpy()])
