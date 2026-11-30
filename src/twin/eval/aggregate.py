"""Aggregate (market / segment) checks: demand curves, monotonicity, zero price,
spread of individual buy rates, and segment price sensitivity."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Bins on price / reference price (11 levels 0, 0.2, ..., 2.0) -> 6 bins
RATIO_BINS = [-0.01, 0.0, 0.41, 0.81, 1.21, 1.61, 2.01]
PRICE_LABELS = ["free", "0.2-0.4x", "0.6-0.8x", "1.0-1.2x", "1.4-1.6x", "1.8-2.0x"]


def add_price_bin(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(price_bin=pd.cut(df["price_ratio"], RATIO_BINS, labels=PRICE_LABELS))


def demand_curves(df: pd.DataFrame, p_col: str = "p", y_col: str = "y", by: list[str] | None = None) -> pd.DataFrame:
    """Share buying per (by..., price_bin): observed vs predicted (mean probability)."""
    by = by or ["product_id"]
    d = add_price_bin(df)
    return (
        d.groupby(by + ["price_bin"], observed=True)
        .agg(n=(y_col, "size"), observed=(y_col, "mean"), predicted=(p_col, "mean"))
        .reset_index()
    )


def _slope(sub: pd.DataFrame, col: str) -> float:
    x = np.arange(len(sub), dtype=float)
    return float(np.polyfit(x, sub[col].to_numpy(float), 1)[0]) if len(sub) > 1 else np.nan


def demand_curve_summary(df: pd.DataFrame, p_col: str = "p", y_col: str = "y", min_n: int = 20) -> dict:
    dc = demand_curves(df, p_col, y_col)
    if (dc["n"] >= min_n).any():  # tiny (smoke) samples: keep all cells
        dc = dc[dc["n"] >= min_n]
    mae = float(np.average(np.abs(dc.predicted - dc.observed), weights=dc.n))
    rows = []
    for pid_, sub in dc.groupby("product_id"):
        sub = sub.sort_values("price_bin")
        pred = sub.predicted.to_numpy()
        rows.append(
            dict(
                product_id=pid_,
                slope_obs=_slope(sub, "observed"),
                slope_pred=_slope(sub, "predicted"),
                # any increase between adjacent paid bins, or $0 below the next bin
                rises_with_price=bool(np.any(np.diff(pred) > 0.01)),
                free_below_next=bool(len(pred) > 1 and pred[0] < pred[1] - 0.01),
            )
        )
    s = pd.DataFrame(rows)
    corr = float(np.corrcoef(s.slope_obs, s.slope_pred)[0, 1]) if s.slope_pred.std() > 0 else float("nan")
    free = df[df["price"] == 0]
    return {
        "demand_mae": mae,
        "slope_sign_agreement": float((np.sign(s.slope_obs) == np.sign(s.slope_pred)).mean()),
        "slope_correlation": corr,
        "n_products_curve_rises": int(s.rises_with_price.sum()),
        "n_products_free_below_next_bin": int(s.free_below_next.sum()),
        "free_observed": float(free[y_col].mean()) if len(free) else float("nan"),
        "free_predicted": float(free[p_col].mean()) if len(free) else float("nan"),
        "paid_observed": float(df.loc[df.price > 0, y_col].mean()),
        "paid_predicted": float(df.loc[df.price > 0, p_col].mean()),
    }


def spread_summary(df: pd.DataFrame, p_col: str = "p", y_col: str = "y") -> dict:
    """Distribution across persons of individual buy rates: do twins compress variety?"""
    g = df.groupby("pid").agg(obs=(y_col, "mean"), pred=(p_col, "mean"), pred_hard=(p_col, lambda s: (s >= 0.5).mean()))
    q = lambda s, a: float(s.quantile(a))  # noqa: E731
    return {
        "obs_sd": float(g.obs.std()), "pred_sd": float(g.pred.std()), "pred_hard_sd": float(g.pred_hard.std()),
        "obs_p10": q(g.obs, 0.1), "obs_p90": q(g.obs, 0.9),
        "pred_p10": q(g.pred, 0.1), "pred_p90": q(g.pred, 0.9),
        "person_rate_corr": float(np.corrcoef(g.obs, g.pred)[0, 1]) if g.pred.std() > 0 else float("nan"),
    }


def segment_table(processed_dir) -> pd.DataFrame:
    """Per-person segment labels: income, spendthrift and green tertiles; age band."""
    persons = pd.read_parquet(processed_dir / "persons.parquet")
    traits = pd.read_parquet(processed_dir / "trait_scores.parquet")
    seg = persons[["pid", "age_band", "income_band_code"]].merge(traits[["pid", "spendthrift", "green_values"]], on="pid")
    out = pd.DataFrame({"pid": seg.pid, "age_band": seg.age_band.astype(str)})
    inc = seg.income_band_code.astype(float)
    out["income"] = np.select([inc <= 2, inc == 3], ["low (<$50k)", "mid ($50-75k)"], "high (>$75k)")
    for c, name in [("spendthrift", "spendthrift"), ("green_values", "green")]:
        out[name] = pd.qcut(seg[c].rank(method="first"), 3, labels=["low", "mid", "high"]).astype(str)
    return out


def segment_summary(df: pd.DataFrame, seg: pd.DataFrame, p_col: str = "p", y_col: str = "y") -> pd.DataFrame:
    """Per segment: observed vs predicted buy rate and price sensitivity
    (buy rate at <=0.4x reference price minus buy rate at >=1.6x)."""
    d = df.merge(seg, on="pid")
    rows = []
    for dim in ["income", "spendthrift", "green", "age_band"]:
        for lvl, sub in d.groupby(dim):
            lo = sub[(sub.price_ratio > 0) & (sub.price_ratio <= 0.41)]
            hi = sub[sub.price_ratio >= 1.59]
            rows.append(dict(
                dimension=dim, level=lvl, n_persons=sub.pid.nunique(),
                obs_rate=sub[y_col].mean(), pred_rate=sub[p_col].mean(),
                obs_sensitivity=lo[y_col].mean() - hi[y_col].mean(),
                pred_sensitivity=lo[p_col].mean() - hi[p_col].mean(),
            ))
    return pd.DataFrame(rows)
