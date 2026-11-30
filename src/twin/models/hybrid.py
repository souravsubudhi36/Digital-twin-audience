"""Hybrid twins that combine a statistical model with the LLM twin (L1).

H3 / H5 (stacking and calibrated blend)
    A statistical base model gives p_stat for each test row (fit on all training persons,
    as in M3); the LLM twin gives p_llm. A small combiner turns (p_stat, p_llm, ...) into
    the final probability:
      H5 blend:   p = sigmoid(w1*logit p_stat + w2*logit p_llm + c)
      H3 stack:   gradient-boosted trees on [logit p_stat, logit p_llm, price terms] with
                  monotone-increasing constraints on both logits.
    The combiner is trained only on *training* persons of the LLM sample, using
    nested out-of-fold base predictions: for outer test fold f and each other fold g, the
    base model is fit on persons outside {f, g} (and, for regime C, products outside
    product folds {f, g}) and predicts the sample persons of fold g. No outcome of a
    fold-f person ever reaches the combiner or the base model it is trained on.

H4 (LLM as Bayesian prior)
    S3's person effects (u_i: general propensity, b_i: extra price sensitivity) normally
    start from the population prior N(Z_i Gamma, sigma). H4 moves that prior towards the
    values implied by the LLM twin's 40 stated probabilities: a person-level logistic
    curve is fit to L1's probabilities (given S3's product parameters), and a linear
    calibration of those LLM-implied values against the person effects estimated from
    real decisions of training sample persons gives the prior shift and the reduced
    prior spread. Regime B then updates this prior with the revealed decisions exactly as
    S3 does (importance weighting); no refit of S3 is needed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from twin.models.baselines import Model
from twin.models.bayes import S3Bayes
from twin.models.common import inner_person_split, to_logit


def _combo_features(rows: pd.DataFrame, p_stat: np.ndarray, p_llm: np.ndarray, kind: str) -> pd.DataFrame:
    X = pd.DataFrame({"logit_stat": to_logit(p_stat), "logit_llm": to_logit(p_llm)})
    if kind == "gbm":
        X["price_ratio"] = rows.price_ratio.to_numpy(float)
        X["is_free"] = (rows.price.to_numpy(float) == 0).astype(float)
        X["log_ref_price"] = np.log(rows.ref_price.to_numpy(float))
    return X


def _logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


class StackHybrid(Model):
    """H3 (kind='gbm') or H5 (kind='logit'). `nested`: rows with columns pid, product_id,
    regime, outer_fold, p (nested out-of-fold base predictions). `llm`: Series indexed by
    (pid, product_id) with the LLM twin's probability."""

    def __init__(self, name: str, base: Model, nested: pd.DataFrame, llm: pd.Series, frame: pd.DataFrame,
                 regime: str, kind: str, seed: int = 0):
        self.name, self.base, self.nested, self.llm, self.regime, self.kind, self.seed = \
            name, base, nested, llm, regime, kind, seed
        self.frame = frame.set_index(["pid", "product_id"])
        self.weights: list[dict] = []

    def _llm(self, rows):
        idx = pd.MultiIndex.from_arrays([rows.pid.to_numpy(), rows.product_id.to_numpy()])
        p = self.llm.reindex(idx).to_numpy(float)
        if np.isnan(p).any():
            raise ValueError(f"{self.name}: LLM prediction missing for {np.isnan(p).sum()} rows")
        return p

    def fit(self, train):
        folds = set(range(5)) - set(train.person_fold.unique())
        assert len(folds) == 1, "expected exactly one held-out person fold"
        f = folds.pop()
        tr = self.nested[(self.nested.outer_fold == f) & (self.nested.regime == self.regime)]
        assert not set(tr.pid) & set(self.frame.reset_index().query("person_fold == @f").pid), "leak"
        rows = self.frame.loc[pd.MultiIndex.from_frame(tr[["pid", "product_id"]])].reset_index()
        X = _combo_features(rows, tr.p.to_numpy(), self._llm(rows), self.kind)
        y = rows.y.to_numpy()
        if self.kind == "logit":
            self.clf = LogisticRegression(C=10.0, max_iter=2000).fit(X, y)
            self.weights.append({"fold": f, "regime": self.regime, "w_stat": float(self.clf.coef_[0][0]),
                                 "w_llm": float(self.clf.coef_[0][1]), "intercept": float(self.clf.intercept_[0]),
                                 "n_train_rows": int(len(y))})
        else:
            mono = [1 if c.startswith("logit") else 0 for c in X.columns]
            a, b = inner_person_split(rows.assign(_i=np.arange(len(rows))), 0.25, self.seed + 5)
            hp = dict(learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=200, l2_regularization=1.0,
                      monotonic_cst=mono, random_state=self.seed, early_stopping=False)
            m = HistGradientBoostingClassifier(max_iter=400, **hp).fit(X.iloc[a._i], y[a._i])
            losses = [_logloss(y[b._i], p[:, 1]) for p in m.staged_predict_proba(X.iloc[b._i])]
            n = int(np.argmin(losses)) + 1
            self.clf = HistGradientBoostingClassifier(max_iter=n, **hp).fit(X, y)
            self.weights.append({"fold": f, "regime": self.regime, "n_trees": n, "n_train_rows": int(len(y))})
        self.base.fit(train)
        return self

    def predict(self, test, revealed=None):
        p_stat = self.base.predict(test, revealed=revealed)
        X = _combo_features(test, p_stat, self._llm(test), self.kind)
        return self.clf.predict_proba(X)[:, 1]


# ---------------------------------------------------------------------- H4
def _person_fit(o, r, y_or_t, prior_mu, prior_sd, logistic: bool, iters: int = 25):
    """Per person 2-parameter fit of eta = o + u - b*r.
    logistic=True : MAP with Bernoulli likelihood (targets y in {0,1}), Gaussian prior.
    logistic=False: ridge least squares on target logits t (prior as ridge centre)."""
    th = np.array(prior_mu, float)
    X = np.column_stack([np.ones_like(r), -r])
    P = np.diag(1 / np.square(prior_sd))
    if not logistic:
        A = X.T @ X + P
        return np.linalg.solve(A, X.T @ (y_or_t - o) + P @ th)
    for _ in range(iters):
        p = expit(o + X @ th)
        g = X.T @ (y_or_t - p) - P @ (th - prior_mu)
        H = X.T @ (X * (p * (1 - p))[:, None]) + P
        step = np.linalg.solve(H, g)
        th = th + step
        if np.abs(step).max() < 1e-6:
            break
    return th


class H4LLMPrior(S3Bayes):
    name = "H4_llm_prior"

    def __init__(self, feats, cache_dir, llm: pd.Series, frame: pd.DataFrame, **s3kw):
        super().__init__(feats, cache_dir, **s3kw)
        self.llm = llm
        self.frame = frame[["pid", "product_id", "price", "price_ratio", "y", "person_fold"]]
        self.calibration: list[dict] = []

    def _means(self):
        P = self.post
        return {"a": dict(zip(P["products"], P["a"].mean(0))), "beta": dict(zip(P["products"], P["beta"].mean(0))),
                "c_free": float(P["c_free"].mean()), "G_u": P["G_u"].mean(0), "G_b": P["G_b"].mean(0),
                "sigma_u": float(P["sigma_u"].mean()), "sigma_b": float(P["sigma_b"].mean())}

    def _offsets(self, rows, M):
        o = rows.product_id.map(M["a"]).to_numpy(float) + M["c_free"] * (rows.price.to_numpy(float) == 0)
        beta = rows.product_id.map(M["beta"]).to_numpy(float)
        return o - beta * rows.price_ratio.to_numpy(float)

    def _prior_mu(self, pids, M):
        Z = (self.feats.loc[pids, self.features].to_numpy(float) - self.post["z_mean"]) / self.post["z_sd"]
        return Z @ M["G_u"], Z @ M["G_b"]

    def _llm_effects(self, pids, M):
        """LLM-implied (u, b) per person from the LLM probabilities on products the posterior knows."""
        known = set(self.post["products"])
        rows = self.frame[self.frame.pid.isin(pids) & self.frame.product_id.isin(known)]
        mu_u, mu_b = self._prior_mu(pids, M)
        out = {}
        for i, (pid, g) in enumerate(rows.groupby("pid", sort=True)):
            t = to_logit(self.llm.loc[list(zip(g.pid, g.product_id))].to_numpy(float))
            j = int(np.searchsorted(pids, pid))
            out[pid] = _person_fit(self._offsets(g, M), g.price_ratio.to_numpy(float), t,
                                   [mu_u[j], mu_b[j]], [3.0, 3.0], logistic=False)
        return np.array([out[p] for p in pids])

    def fit(self, train):
        super().fit(train)
        M = self._means()
        have = set(self.llm.index.get_level_values(0))
        tp = np.sort(np.array([p for p in train.pid.unique() if p in have]))
        rows = train[train.pid.isin(tp)]
        mu_u, mu_b = self._prior_mu(tp, M)
        real = []
        for j, (pid, g) in enumerate(rows.groupby("pid", sort=True)):
            real.append(_person_fit(self._offsets(g, M), g.price_ratio.to_numpy(float), g.y.to_numpy(float),
                                    [mu_u[j], mu_b[j]], [M["sigma_u"], M["sigma_b"]], logistic=True))
        real = np.array(real)
        L = self._llm_effects(tp, M)
        self._llm_mean = L.mean(0)
        Xc = L - self._llm_mean
        cal = {}
        for k, (col, mu, sd) in enumerate([("u", mu_u, M["sigma_u"]), ("b", mu_b, M["sigma_b"])]):
            resid = real[:, k] - mu
            coef, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(Xc)), Xc]), resid, rcond=None)
            fitted = np.column_stack([np.ones(len(Xc)), Xc]) @ coef
            r2 = 1 - np.var(resid - fitted) / max(np.var(resid), 1e-9)
            cal[col] = {"coef": coef, "r2": float(np.clip(r2, 0, 0.9))}
        self._cal = cal
        self.calibration.append({"n_train_persons": int(len(tp)), "r2_u": cal["u"]["r2"], "r2_b": cal["b"]["r2"],
                                 "coef_u": cal["u"]["coef"].round(3).tolist(), "coef_b": cal["b"]["coef"].round(3).tolist()})
        return self

    def _particles(self, pids, rng):
        P, M = self.post, self._means()
        L = self._llm_effects(pids, M) - self._llm_mean
        X = np.column_stack([np.ones(len(L)), L])
        shift_u, shift_b = X @ self._cal["u"]["coef"], X @ self._cal["b"]["coef"]
        fu, fb = np.sqrt(1 - self._cal["u"]["r2"]), np.sqrt(1 - self._cal["b"]["r2"])
        Z = (self.feats.loc[pids, self.features].to_numpy(float) - P["z_mean"]) / P["z_sd"]
        S, Mn = len(P["c_free"]), self.n_particles
        mean_u = Z @ P["G_u"].T + shift_u[:, None]
        mean_b = Z @ P["G_b"].T + shift_b[:, None]
        eu = rng.standard_normal((len(pids), S, Mn))
        eb = rng.standard_normal((len(pids), S, Mn))
        u = mean_u[:, :, None] + fu * P["sigma_u"][None, :, None] * eu
        lb = mean_b[:, :, None] + fb * P["sigma_b"][None, :, None] * eb
        return u.reshape(len(pids), S * Mn), lb.reshape(len(pids), S * Mn)
