"""Generic experiment runner: fit models on each split, collect predictions, evaluate.

Reused by later milestones: pass a factory `(regime, k, seed) -> list[Model]`.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from twin.eval.aggregate import demand_curve_summary, segment_summary, segment_table, spread_summary
from twin.eval.bootstrap import bootstrap_metrics, paired_bootstrap_diff
from twin.eval.metrics import ece
from twin.eval.regimes import all_splits

KEEP = ["pid", "product_id", "price", "price_level", "price_ratio", "ref_price", "slot", "y", "y_retest", "person_fold", "product_fold"]


def run_predictions(df: pd.DataFrame, cfg: dict, factory: Callable, test_pids: set[int] | None = None) -> tuple[pd.DataFrame, dict]:
    """Returns (predictions, timings). predictions: one row per (split, model, test row)."""
    out, timings = [], {}
    for split in all_splits(df, cfg, tuple(cfg["regimes"])):
        test = split.test if test_pids is None else split.test[split.test.pid.isin(test_pids)]
        revealed = split.revealed
        if revealed is not None and test_pids is not None:
            revealed = revealed[revealed.pid.isin(test_pids)]
        if test.empty:
            continue
        assert not set(test.pid) & set(split.train.pid), "test person found in training rows"
        for model in factory(split.regime, split.k, cfg["seed"]):
            t0 = time.time()
            model.fit(split.train)
            p = model.predict(test, revealed=revealed)
            timings.setdefault((split.name, model.name), 0.0)
            timings[(split.name, model.name)] += time.time() - t0
            if np.any(~np.isfinite(p)):
                raise ValueError(f"{model.name} produced non-finite predictions")
            out.append(test[KEEP].assign(regime=split.name, fold=split.fold, model=model.name, p=p))
    return pd.concat(out, ignore_index=True), {f"{k[0]}|{k[1]}": round(v, 2) for k, v in timings.items()}


def evaluate(pred: pd.DataFrame, processed_dir: Path, n_boot: int, seed: int) -> dict:
    seg = segment_table(processed_dir)
    res: dict = {}
    for (regime, model), sub in pred.groupby(["regime", "model"], sort=False):
        r = bootstrap_metrics(sub, n_boot=n_boot, seed=seed)
        r["ece"] = ece(sub.y.to_numpy(), sub.p.to_numpy())
        r["mean_pred"] = float(sub.p.mean())
        r["mean_obs"] = float(sub.y.mean())
        r["demand"] = demand_curve_summary(sub)
        r["spread"] = spread_summary(sub)
        r["segments"] = segment_summary(sub, seg).round(4).to_dict(orient="records")
        res.setdefault(regime, {})[model] = r
    return res


def paired(pred: pd.DataFrame, regime: str, a: str, b: str, metric: str, n_boot: int, seed: int) -> dict:
    w = pred[pred.regime == regime].pivot_table(index=["pid", "product_id"], columns="model", values="p")
    ys = pred[(pred.regime == regime) & (pred.model == a)].set_index(["pid", "product_id"]).y
    d = w[[a, b]].join(ys).reset_index()
    return {"regime": regime, "a": a, "b": b, **paired_bootstrap_diff(d, a, b, metric, n_boot=n_boot, seed=seed)}


def fmt_ci(m: dict, digits: int = 3) -> str:
    return f"{m['value']:.{digits}f} [{m['ci_low']:.{digits}f}, {m['ci_high']:.{digits}f}]"


def results_table(res: dict) -> pd.DataFrame:
    rows = []
    for regime, models in res.items():
        for model, r in models.items():
            rows.append({
                "regime": regime, "model": model, "persons": r["n_persons"], "rows": r["n_rows"],
                "accuracy": fmt_ci(r["accuracy"]), "norm. acc.": fmt_ci(r["normalized_accuracy"]),
                "bal. acc.": fmt_ci(r["balanced_accuracy"]), "log loss": fmt_ci(r["log_loss"]),
                "Brier": fmt_ci(r["brier"]), "AUC": fmt_ci(r["auc"]), "ECE": f"{r['ece']:.3f}",
                "retest ceiling": f"{r['retest_ceiling']['value']:.3f}",
            })
    return pd.DataFrame(rows)


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
