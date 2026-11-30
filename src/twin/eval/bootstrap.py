"""Person-level bootstrap: resample test persons with replacement, keep all their rows.

Implemented with integer person weights (how many times each person was drawn), so
each resample is a weighted metric over the original rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from twin.eval.metrics import POINT_METRICS, auc, auc_grouped


def person_weight_matrix(n_persons: int, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, n_persons) matrix of draw counts."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_persons, size=(n_boot, n_persons))
    return np.stack([np.bincount(d, minlength=n_persons) for d in draws]).astype(float)


def bootstrap_metrics(
    df: pd.DataFrame,
    p_col: str = "p",
    y_col: str = "y",
    n_boot: int = 1000,
    seed: int = 0,
    metrics: dict | None = None,
    ceiling_col: str | None = "y_retest",
) -> dict:
    """Point estimate and 95% percentile CI for each metric.

    If `ceiling_col` is present, also reports `normalized_accuracy` = accuracy /
    test-retest agreement on the same rows, bootstrapped jointly.
    """
    metrics = metrics or POINT_METRICS
    pids, pidx = np.unique(df["pid"].to_numpy(), return_inverse=True)
    y, p = df[y_col].to_numpy(), df[p_col].to_numpy(dtype=float)
    W = person_weight_matrix(len(pids), n_boot, seed)
    has_ceiling = ceiling_col is not None and ceiling_col in df
    if has_ceiling:
        agree = (df[ceiling_col].to_numpy() == y).astype(float)

    out: dict = {}
    boots: dict[str, np.ndarray] = {}
    uniq, g = np.unique(p, return_inverse=True)
    for name, fn in metrics.items():
        out[name] = fn(y, p)
        if fn is auc:
            boots[name] = np.array([auc_grouped(g, len(uniq), y, W[b, pidx]) for b in range(n_boot)])
        else:
            boots[name] = np.array([fn(y, p, W[b, pidx]) for b in range(n_boot)])
    if has_ceiling:
        ceil_point = float(agree.mean())
        ceil_boot = np.array([np.average(agree, weights=W[b, pidx]) for b in range(n_boot)])
        out["retest_ceiling"] = ceil_point
        boots["retest_ceiling"] = ceil_boot
        out["normalized_accuracy"] = out["accuracy"] / ceil_point
        boots["normalized_accuracy"] = boots["accuracy"] / ceil_boot
    res = {}
    for name, val in out.items():
        lo, hi = np.nanpercentile(boots[name], [2.5, 97.5])
        res[name] = {"value": float(val), "ci_low": float(lo), "ci_high": float(hi)}
    res["n_rows"] = int(len(df))
    res["n_persons"] = int(len(pids))
    return res


def paired_bootstrap_diff(
    df: pd.DataFrame, p_a: str, p_b: str, metric: str = "log_loss", y_col: str = "y", n_boot: int = 1000, seed: int = 0
) -> dict:
    """metric(a) - metric(b) on the same rows, resampling persons jointly."""
    fn = POINT_METRICS[metric]
    pids, pidx = np.unique(df["pid"].to_numpy(), return_inverse=True)
    y, a, b = df[y_col].to_numpy(), df[p_a].to_numpy(float), df[p_b].to_numpy(float)
    W = person_weight_matrix(len(pids), n_boot, seed)
    d = np.array([fn(y, a, W[k, pidx]) - fn(y, b, W[k, pidx]) for k in range(n_boot)])
    lo, hi = np.percentile(d, [2.5, 97.5])
    # two-sided bootstrap p-value for "difference = 0"
    pval = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
    return {"metric": metric, "diff": float(fn(y, a) - fn(y, b)), "ci_low": float(lo), "ci_high": float(hi), "p_value": pval}
