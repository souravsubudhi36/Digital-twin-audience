"""Baselines B0-B2 (+ B2s, B2w).

- B0 random: p = 0.5.
- B1 population rate: training buy rate.
- B2 "average shopper": logistic regression on product fixed effects + price terms
  (price, log(1+price), zero-price flag, price ratio = price / product reference
  price, ratio^2). No person information.
- B2s: B2 plus product-specific price-ratio slopes (a stronger average-shopper bar).
- B2w (regime B only): B2s plus a per-person intercept estimated from that person's
  revealed decisions (MAP with a Gaussian prior; prior scale tuned on training persons).

For products unseen in training (regime C), B2/B2s fall back to a model with price
terms + log(reference price): product identity is unavailable for a new product, but
its regular (reference) price is treated as a known product attribute.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

from twin.eval.regimes import reveal_mask


class Model:
    name = "base"

    def fit(self, train: pd.DataFrame) -> "Model":
        return self

    def predict(self, test: pd.DataFrame, revealed: pd.DataFrame | None = None) -> np.ndarray:
        raise NotImplementedError


class B0Random(Model):
    name = "B0_random"

    def predict(self, test, revealed=None):
        return np.full(len(test), 0.5)


class B1PopulationRate(Model):
    name = "B1_population_rate"

    def fit(self, train):
        self.rate = float(train["y"].mean())
        return self

    def predict(self, test, revealed=None):
        return np.full(len(test), self.rate)


def _price_feats(df: pd.DataFrame) -> np.ndarray:
    price, ratio = df["price"].to_numpy(float), df["price_ratio"].to_numpy(float)
    return np.column_stack([price / 10.0, np.log1p(price), (price == 0).astype(float), ratio, ratio**2])


def _new_product_feats(df: pd.DataFrame) -> np.ndarray:
    return np.column_stack([_price_feats(df), np.log(df["ref_price"].to_numpy(float))])


class B2ProductPrice(Model):
    name = "B2_product_price"

    def __init__(self, product_slopes: bool = False, C: float = 1.0):
        self.product_slopes = product_slopes
        self.C = C
        if product_slopes:
            self.name = "B2s_product_price_slopes"

    def _design(self, df: pd.DataFrame) -> np.ndarray:
        idx = df["product_id"].map(self.pindex).to_numpy()
        n, J = len(df), len(self.products)
        onehot = np.zeros((n, J))
        onehot[np.arange(n), idx] = 1.0
        parts = [onehot, _price_feats(df)]
        if self.product_slopes:
            parts.append(onehot * df["price_ratio"].to_numpy(float)[:, None])
        return np.hstack(parts)

    def fit(self, train):
        self.products = sorted(train["product_id"].unique())
        self.pindex = {p: i for i, p in enumerate(self.products)}
        self.model = LogisticRegression(C=self.C, max_iter=2000).fit(self._design(train), train["y"])
        self.price_only = LogisticRegression(C=self.C, max_iter=2000).fit(_new_product_feats(train), train["y"])
        return self

    def decision(self, test: pd.DataFrame) -> np.ndarray:
        """Logit of P(buy); price + reference-price fallback for products not seen in training."""
        out = self.price_only.decision_function(_new_product_feats(test))
        seen = test["product_id"].isin(self.pindex).to_numpy()
        if seen.any():
            out[seen] = self.model.decision_function(self._design(test[seen]))
        return out

    def predict(self, test, revealed=None):
        return expit(self.decision(test))


def person_offsets(eta: np.ndarray, y: np.ndarray, pidx: np.ndarray, n_persons: int, tau: float, iters: int = 25) -> np.ndarray:
    """MAP per-person intercept delta_i: maximize sum_j loglik(eta_j + delta_i) - delta_i^2/(2 tau^2)."""
    d = np.zeros(n_persons)
    for _ in range(iters):
        p = expit(eta + d[pidx])
        g = np.bincount(pidx, weights=y - p, minlength=n_persons) - d / tau**2
        h = np.bincount(pidx, weights=p * (1 - p), minlength=n_persons) + 1 / tau**2
        d = d + g / h
    return d


class B2WarmOffset(Model):
    """B2s + person intercept learned from revealed decisions (regime B)."""

    name = "B2w_warm_offset"
    TAU_GRID = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)

    def __init__(self, k: int, seed: int = 0):
        self.k, self.seed = k, seed

    def fit(self, train):
        self.base = B2ProductPrice(product_slopes=True).fit(train)
        # tune tau on training persons with simulated reveals of the same size k
        tr = train.reset_index(drop=True)
        m = reveal_mask(tr, self.k, self.seed + 7)
        eta = self.base.decision(tr)
        pids, pidx = np.unique(tr["pid"].to_numpy(), return_inverse=True)
        y = tr["y"].to_numpy(float)
        best = None
        for tau in self.TAU_GRID:
            d = person_offsets(eta[m], y[m], pidx[m], len(pids), tau)
            p = np.clip(expit(eta[~m] + d[pidx[~m]]), 1e-6, 1 - 1e-6)
            ll = -np.mean(y[~m] * np.log(p) + (1 - y[~m]) * np.log(1 - p))
            if best is None or ll < best[0]:
                best = (ll, tau)
        self.tau = best[1]
        return self

    def predict(self, test, revealed=None):
        if revealed is None:
            raise ValueError("B2w needs revealed rows (regime B)")
        pids = np.union1d(test["pid"].unique(), revealed["pid"].unique())
        pos = {p: i for i, p in enumerate(pids)}
        r_idx = revealed["pid"].map(pos).to_numpy()
        d = person_offsets(self.base.decision(revealed), revealed["y"].to_numpy(float), r_idx, len(pids), self.tau)
        return expit(self.base.decision(test) + d[test["pid"].map(pos).to_numpy()])


def baseline_models(regime: str, k: int | None, seed: int) -> list[Model]:
    models: list[Model] = [B0Random(), B1PopulationRate(), B2ProductPrice(), B2ProductPrice(product_slopes=True)]
    if regime == "B":
        models.append(B2WarmOffset(k=k, seed=seed))
    return models


__all__ = ["Model", "B0Random", "B1PopulationRate", "B2ProductPrice", "B2WarmOffset", "baseline_models", "logit"]
