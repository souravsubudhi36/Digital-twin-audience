"""S3: hierarchical Bayesian logistic choice model (PyMC, sampled with nutpie/NUTS).

    logit P(buy_ij) = a_j + u_i - (beta_j + b_i) * r_ij + c_free * free_ij

- r_ij: price ratio (price / product reference price, 0..2); free_ij: price == 0.
- a_j ~ N(mu_a + c_ref * logref_j, sigma_a): product appeal. beta_j ~ N(mu_beta +
  c_refb * logref_j, sigma_beta): product price slope. Both hierarchical on the
  product's (standardized) log reference price, so a *new* product (regime C) gets
  draws from the hierarchy.
- u_i ~ N(G_u . z_i, sigma_u): person's general propensity to buy.
- b_i ~ N(G_b . z_i, sigma_b): person's price-sensitivity shift (added to beta_j).
- z_i: standardized curated traits + demographics (S3_FEATURES; training-person scaling).

Deviation from the plan: price sensitivity is additive and not constrained positive.
The plan's multiplicative log-normal form (b_i * s_j) produced a ridge that left half
the NUTS chains stuck (R-hat > 4, all draws divergent); the additive form samples
cleanly. The share of persons with an implied upward-sloping curve is reported.
The optional low-rank person x product term v_ij is not included.

Prediction:
- cold start (A, C): for each posterior draw, sample the person's (u, b) from the
  population model given z_i and average P(buy) over draws (integrates over sigma);
- warm start (B): same particles, importance-weighted by the likelihood of the
  person's revealed decisions (exact Bayesian update with population params fixed
  at each posterior draw).
"""
from __future__ import annotations

import os

# PyTensor's C backend fails on this macOS/Xcode (it always passes the removed `-ld64`
# linker flag). Disable C compilation; the model is compiled with Numba via nutpie.
os.environ.setdefault("PYTENSOR_FLAGS", "cxx=")

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp

from twin.features.person import S3_FEATURES, Standardizer
from twin.models.baselines import Model
from twin.models.common import EPS, train_signature, to_logit

GLOBAL_VARS = ["mu_a", "sigma_a", "c_ref", "mu_beta", "sigma_beta", "c_refb", "c_free", "sigma_u", "sigma_b",
               "G_u", "G_b"]


def _hash(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:12]


class S3Bayes(Model):
    name = "S3_bayes"

    def __init__(self, feats: pd.DataFrame, cache_dir: Path, seed: int = 0, draws: int = 500, tune: int = 500,
                 chains: int = 4, method: str = "nuts", n_particles: int = 4, target_accept: float = 0.85,
                 features: list[str] | None = None, name: str | None = None):
        self.feats, self.cache_dir, self.seed = feats, Path(cache_dir), seed
        self.features = list(features or S3_FEATURES)  # H1 appends LLM trait scores
        if name:
            self.name = name
        self.cfg = dict(draws=draws, tune=tune, chains=chains, method=method, target_accept=target_accept,
                        features=self.features, version=4)
        self.n_particles = n_particles
        self._mem: dict[str, dict] = {}
        self.post: dict | None = None
        self.diagnostics: dict[str, dict] = {}

    # ------------------------------------------------------------------ fitting
    def fit(self, train: pd.DataFrame):
        key = train_signature(train) + "_" + _hash({**self.cfg, "seed": self.seed})
        if key not in self._mem:
            path = self.cache_dir / f"s3_{key}.npz"
            if path.exists():
                self._mem[key] = self._load(path)
            else:
                self._mem[key] = self._fit(train)
                self._save(path, self._mem[key])
        self.post = self._mem[key]
        self.diagnostics[key] = self.post["diagnostics"]
        return self

    def _fit(self, train: pd.DataFrame) -> dict:
        import arviz as az
        import pymc as pm

        pids = np.sort(train.pid.unique())
        products = sorted(train.product_id.unique())
        pi = {p: i for i, p in enumerate(pids)}
        ji = {p: j for j, p in enumerate(products)}
        std = Standardizer().fit(self.feats.loc[pids, self.features])
        Z = std.transform(self.feats.loc[pids, self.features]).to_numpy(float)
        refs = train.drop_duplicates("product_id").set_index("product_id").ref_price
        logref = np.log(refs.loc[products].to_numpy(float))
        lr_mean, lr_sd = logref.mean(), logref.std()
        lr = (logref - lr_mean) / lr_sd
        ii = train.pid.map(pi).to_numpy()
        jj = train.product_id.map(ji).to_numpy()
        r = train.price_ratio.to_numpy(float)
        free = (train.price.to_numpy(float) == 0).astype(float)
        y = train.y.to_numpy(int)
        D = Z.shape[1]

        with pm.Model() as model:
            mu_a = pm.Normal("mu_a", 0, 1.5)
            c_ref = pm.Normal("c_ref", 0, 1)
            sigma_a = pm.HalfNormal("sigma_a", 1)
            a = pm.Normal("a", mu_a + c_ref * lr, sigma_a, shape=len(products))
            mu_beta = pm.Normal("mu_beta", 1.5, 1.5)
            c_refb = pm.Normal("c_refb", 0, 1)
            sigma_beta = pm.HalfNormal("sigma_beta", 1)
            beta = pm.Normal("beta", mu_beta + c_refb * lr, sigma_beta, shape=len(products))
            c_free = pm.Normal("c_free", 0, 1)
            G_u = pm.Normal("G_u", 0, 0.3, shape=D)
            G_b = pm.Normal("G_b", 0, 0.3, shape=D)
            sigma_u = pm.HalfNormal("sigma_u", 1)
            sigma_b = pm.HalfNormal("sigma_b", 0.5)
            # centered person effects: 40 decisions per person dominate the prior
            u = pm.Normal("u", pm.math.dot(Z, G_u), sigma_u, shape=len(pids))
            b = pm.Normal("b", pm.math.dot(Z, G_b), sigma_b, shape=len(pids))
            eta = a[jj] + u[ii] - (beta[jj] + b[ii]) * r + c_free * free
            pm.Bernoulli("y", logit_p=eta, observed=y)
            t0 = time.time()
            if self.cfg["method"] == "nuts":
                import nutpie

                compiled = nutpie.compile_pymc_model(model, backend="numba")
                idata = nutpie.sample(compiled, draws=self.cfg["draws"], tune=self.cfg["tune"],
                                      chains=self.cfg["chains"], cores=self.cfg["chains"], seed=self.seed,
                                      target_accept=self.cfg["target_accept"], progress_bar=False)
            else:
                approx = pm.fit(n=30000, method="advi", random_seed=self.seed, progressbar=False)
                idata = approx.sample(self.cfg["draws"] * self.cfg["chains"], random_seed=self.seed)
            secs = time.time() - t0

        post = idata.posterior
        diag: dict = {"method": self.cfg["method"], "sample_seconds": round(secs, 1), "n_train_persons": len(pids),
                      "n_train_rows": int(len(train))}
        if self.cfg["method"] == "nuts":
            summ = az.summary(idata, var_names=GLOBAL_VARS + ["a", "beta"], kind="diagnostics")
            person = az.summary(idata, var_names=["u", "b"], kind="diagnostics")
            diag.update({
                "max_rhat_global": float(summ.r_hat.max()), "min_ess_bulk_global": float(summ.ess_bulk.min()),
                "min_ess_tail_global": float(summ.ess_tail.min()),
                "max_rhat_person": float(person.r_hat.max()), "min_ess_bulk_person": float(person.ess_bulk.min()),
                "divergences": int(idata.sample_stats.diverging.sum()),
                "global_summary": az.summary(idata, var_names=[v for v in GLOBAL_VARS if not v.startswith("G_")])
                .round(3).reset_index().to_dict(orient="records"),
            })
        flat = lambda v: post[v].stack(sample=("chain", "draw")).transpose("sample", ...).to_numpy()  # noqa: E731
        # posterior mean slope per training person (for the "upward-sloping" check)
        tot = (post["beta"].mean(("chain", "draw")).to_numpy()[None, :]
               + post["b"].mean(("chain", "draw")).to_numpy()[:, None])
        diag["share_person_product_upward"] = float((tot < 0).mean())
        diag["share_persons_any_upward"] = float((tot < 0).any(axis=1).mean())
        return {
            "products": np.array(products), "a": flat("a"), "beta": flat("beta"),
            "mu_a": flat("mu_a"), "c_ref": flat("c_ref"), "sigma_a": flat("sigma_a"),
            "mu_beta": flat("mu_beta"), "c_refb": flat("c_refb"), "sigma_beta": flat("sigma_beta"),
            "c_free": flat("c_free"), "G_u": flat("G_u"), "G_b": flat("G_b"),
            "sigma_u": flat("sigma_u"), "sigma_b": flat("sigma_b"),
            "z_mean": std.mean_.to_numpy(), "z_sd": std.sd_.to_numpy(), "lr_mean": lr_mean, "lr_sd": lr_sd,
            "diagnostics": diag,
        }

    @staticmethod
    def _save(path: Path, post: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {k: v for k, v in post.items() if k != "diagnostics"}
        np.savez_compressed(path, **arrays, diagnostics=json.dumps(post["diagnostics"]))

    @staticmethod
    def _load(path: Path) -> dict:
        d = dict(np.load(path, allow_pickle=False))
        out = {k: (v.item() if v.ndim == 0 and k != "diagnostics" else v) for k, v in d.items()}
        out["diagnostics"] = json.loads(str(d["diagnostics"]))
        return out

    # ------------------------------------------------------------------ prediction
    def _particles(self, pids: np.ndarray, rng: np.random.Generator):
        """Per person, particles of (u, b): n_draws x n_particles, from the population model."""
        P = self.post
        Z = (self.feats.loc[pids, self.features].to_numpy(float) - P["z_mean"]) / P["z_sd"]
        S, M = len(P["c_free"]), self.n_particles
        mean_u = Z @ P["G_u"].T                                  # (persons, S)
        mean_b = Z @ P["G_b"].T
        eu = rng.standard_normal((len(pids), S, M))
        eb = rng.standard_normal((len(pids), S, M))
        u = mean_u[:, :, None] + P["sigma_u"][None, :, None] * eu
        lb = mean_b[:, :, None] + P["sigma_b"][None, :, None] * eb
        return u.reshape(len(pids), S * M), lb.reshape(len(pids), S * M)

    def _product_params(self, product_ids: np.ndarray, ref_prices: np.ndarray, rng: np.random.Generator):
        """Per row: (a, beta) for each posterior draw; new products drawn from the hierarchy."""
        P = self.post
        S = len(P["c_free"])
        known = {p: j for j, p in enumerate(P["products"])}
        uniq, inv = np.unique(product_ids, return_inverse=True)
        A = np.empty((len(uniq), S))
        LS = np.empty((len(uniq), S))
        for k, pid_ in enumerate(uniq):
            if pid_ in known:
                A[k], LS[k] = P["a"][:, known[pid_]], P["beta"][:, known[pid_]]
            else:
                ref = ref_prices[np.flatnonzero(product_ids == pid_)[0]]
                lr = (np.log(ref) - P["lr_mean"]) / P["lr_sd"]
                A[k] = P["mu_a"] + P["c_ref"] * lr + P["sigma_a"] * rng.standard_normal(S)
                LS[k] = P["mu_beta"] + P["c_refb"] * lr + P["sigma_beta"] * rng.standard_normal(S)
        return A[inv], LS[inv]

    def _eta(self, rows: pd.DataFrame, u: np.ndarray, lb: np.ndarray, rng) -> np.ndarray:
        """Logits (rows, S*M) given per-row particle matrices u, lb (rows, S*M)."""
        P, M = self.post, self.n_particles
        A, LS = self._product_params(rows.product_id.to_numpy(), rows.ref_price.to_numpy(float), rng)
        A, LS = np.repeat(A, M, axis=1), np.repeat(LS, M, axis=1)
        cf = np.repeat(P["c_free"], M)[None, :]
        r = rows.price_ratio.to_numpy(float)[:, None]
        free = (rows.price.to_numpy(float) == 0).astype(float)[:, None]
        return A + u - (LS + lb) * r + cf * free

    def predict_particles(self, test: pd.DataFrame, revealed: pd.DataFrame | None = None):
        """Returns (P(buy) per particle (rows, S*M), particle weights (rows, S*M))."""
        rng = np.random.default_rng(self.seed + 99)
        pids = np.sort(test.pid.unique())
        pos = {p: i for i, p in enumerate(pids)}
        U, LB = self._particles(pids, rng)
        logw = np.zeros_like(U)
        if revealed is not None and len(revealed):
            rv = revealed[revealed.pid.isin(pos)]
            ri = rv.pid.map(pos).to_numpy()
            eta = self._eta(rv, U[ri], LB[ri], rng)
            y = rv.y.to_numpy(float)[:, None]
            ll = y * -np.logaddexp(0, -eta) + (1 - y) * -np.logaddexp(0, eta)
            np.add.at(logw, ri, ll)
        w = np.exp(logw - logsumexp(logw, axis=1, keepdims=True))
        ti = test.pid.map(pos).to_numpy()
        p = expit(self._eta(test, U[ti], LB[ti], rng))
        return p, w[ti]

    def predict(self, test, revealed=None):
        p, w = self.predict_particles(test, revealed)
        return np.clip(np.sum(p * w, axis=1), EPS, 1 - EPS)

    def decision(self, test):
        return to_logit(self.predict(test))

    def demand_curve(self, pid: int, grid: np.ndarray, revealed: pd.DataFrame | None, products: pd.DataFrame) -> pd.DataFrame:
        """Person's demand curve averaged over the 40 products: P(buy) vs price ratio,
        with 5/50/95% posterior quantiles (over particles, importance-weighted if warm)."""
        rows = products.loc[products.index.repeat(len(grid))].reset_index(drop=True)
        rows["price_ratio"] = np.tile(grid, len(products))
        rows["price"] = rows.price_ratio * rows.ref_price
        rows["pid"] = pid
        p, w = self.predict_particles(rows, None if revealed is None else revealed[revealed.pid == pid])
        avg = p.reshape(len(products), len(grid), -1).mean(axis=0)  # (grid, particles)
        wt = w[0]
        out = []
        for g, vals in zip(grid, avg):
            o = np.argsort(vals)
            cw = np.cumsum(wt[o])
            q = [vals[o][np.searchsorted(cw, t)] for t in (0.05, 0.5, 0.95)]
            out.append(dict(price_ratio=g, mean=float(np.sum(vals * wt)), q05=q[0], q50=q[1], q95=q[2]))
        return pd.DataFrame(out)
