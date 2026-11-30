"""S1: k-nearest-neighbour twin.

For a test person i, find the k most similar training persons (cosine similarity on
standardized trait + demographic features). Prediction for product j at price ratio r:

    p_ij = b_ij + sum_n K(r - r_nj) (y_nj - b_nj) / (sum_n K(r - r_nj) + lambda)

where b is the average-shopper model (B2s) and K a Gaussian kernel on price ratio, so
neighbours who saw the same product at a similar price count most. For new products
(regime C) neighbours have no data on j, so their average residual over all their
products (general buying tendency) is used instead. k, kernel width h and shrinkage
lambda are tuned on an inner split of training persons.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from twin.features.person import Standardizer
from twin.models.baselines import B2ProductPrice
from twin.models.common import EPS, CachedModel, inner_person_split, to_logit

GRID_K = (50, 100, 200, 400, 800)
GRID_H = (0.2, 0.4, 0.8)
GRID_LAMBDA = (2.0, 5.0, 10.0, 20.0)


class _Index:
    """Training persons' residual / price-ratio matrices (persons x products)."""

    def __init__(self, train: pd.DataFrame, feats: pd.DataFrame):
        self.base = B2ProductPrice(product_slopes=True).fit(train)
        self.pids = np.sort(train.pid.unique())
        self.products = sorted(train.product_id.unique())
        pi = {p: i for i, p in enumerate(self.pids)}
        ji = {p: j for j, p in enumerate(self.products)}
        self.pindex, self.jindex = pi, ji
        n, J = len(self.pids), len(self.products)
        self.res = np.full((n, J), np.nan)
        self.ratio = np.full((n, J), np.nan)
        r, c = train.pid.map(pi).to_numpy(), train.product_id.map(ji).to_numpy()
        self.res[r, c] = train.y.to_numpy(float) - self.base.predict(train)
        self.ratio[r, c] = train.price_ratio.to_numpy(float)
        self.general = np.nanmean(self.res, axis=1)
        self.n_obs = np.sum(~np.isnan(self.res), axis=1)
        self.std = Standardizer().fit(feats.loc[self.pids])
        Z = self.std.transform(feats.loc[self.pids]).to_numpy(float)
        self.Z = Z / np.linalg.norm(Z, axis=1, keepdims=True)

    def neighbours(self, feats: pd.DataFrame, pids: np.ndarray, kmax: int) -> np.ndarray:
        Zt = self.std.transform(feats.loc[pids]).to_numpy(float)
        Zt /= np.linalg.norm(Zt, axis=1, keepdims=True)
        S = Zt @ self.Z.T
        kmax = min(kmax, len(self.pids))
        top = np.argpartition(-S, kmax - 1, axis=1)[:, :kmax]
        order = np.argsort(-np.take_along_axis(S, top, axis=1), axis=1)
        return np.take_along_axis(top, order, axis=1)  # (n_test_persons, kmax), most similar first

    def predict(self, test: pd.DataFrame, nbrs: dict, k: int, h: float, lam: float) -> np.ndarray:
        b = self.base.predict(test)
        N = np.stack([nbrs[p][:k] for p in test.pid.to_numpy()])  # (rows, k)
        j = test.product_id.map(self.jindex)
        seen = j.notna().to_numpy()
        adj = np.zeros(len(test))
        if seen.any():
            jj = j[seen].astype(int).to_numpy()
            res = self.res[N[seen], jj[:, None]]
            rr = self.ratio[N[seen], jj[:, None]]
            K = np.exp(-0.5 * ((rr - test.price_ratio.to_numpy(float)[seen][:, None]) / h) ** 2)
            K = np.where(np.isnan(res), 0.0, K)
            adj[seen] = np.nansum(K * np.nan_to_num(res), axis=1) / (K.sum(axis=1) + lam)
        if (~seen).any():
            Nn = N[~seen]
            tot = np.sum(self.general[Nn] * self.n_obs[Nn], axis=1)
            adj[~seen] = tot / (self.n_obs[Nn].sum(axis=1) + lam)
        return np.clip(b + adj, EPS, 1 - EPS)


class S1KNN(CachedModel):
    name = "S1_knn"

    def __init__(self, feats: pd.DataFrame, seed: int = 0):
        super().__init__()
        self.feats, self.seed = feats, seed

    def _fit(self, train):
        tr, va = inner_person_split(train, 0.2, self.seed + 21)
        idx = _Index(tr, self.feats)
        va_pids = np.sort(va.pid.unique())
        nb = dict(zip(va_pids, idx.neighbours(self.feats, va_pids, max(GRID_K))))
        y = va.y.to_numpy(float)
        best = None
        grid_k = sorted({min(k, len(idx.pids)) for k in GRID_K})
        for k, h, lam in itertools.product(grid_k, GRID_H, GRID_LAMBDA):
            p = idx.predict(va, nb, k, h, lam)
            ll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
            if best is None or ll < best[0]:
                best = (ll, dict(k=k, h=h, lam=lam))
        return {"index": _Index(train, self.feats), "params": best[1], "inner_logloss": best[0]}

    def _decision(self, state, test):
        idx: _Index = state["index"]
        pids = np.sort(test.pid.unique())
        nb = dict(zip(pids, idx.neighbours(self.feats, pids, state["params"]["k"])))
        return to_logit(idx.predict(test, nb, **state["params"]))
