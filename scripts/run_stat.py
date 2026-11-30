"""Milestone 3: statistical twins S1 (kNN), S2 (gradient boosting), S3 (hierarchical
Bayes) in regimes A, B, C, evaluated with the Milestone 2 harness."""
from __future__ import annotations

import argparse
import logging
import time
import warnings

import numpy as np
import pandas as pd

from twin.config import ROOT, load_data_config, load_yaml
from twin.eval.regimes import load_eval_frame, regime_b
from twin.eval.runner import evaluate, paired, results_table, run_predictions, write_json
from twin.features.person import build_person_features
from twin.models.baselines import B2ProductPrice, B2WarmOffset
from twin.models.bayes import S3Bayes
from twin.models.common import WarmOffset
from twin.models.gbm import S2GBM
from twin.models.knn import S1KNN
from twin.report.plots import (plot_demand_curves, plot_importance, plot_person_curves, plot_reliability,
                               plot_spread)

warnings.filterwarnings("ignore")
logging.getLogger("pymc").setLevel(logging.ERROR)


def make_factory(feats: pd.DataFrame, cfg: dict):
    seed = cfg["seed"]
    s3c = cfg["s3"]
    s1, s2, s2c = S1KNN(feats, seed), S2GBM(feats, seed), S2GBM(feats, seed, use_product_id=False)
    s3 = S3Bayes(feats, ROOT / s3c["cache_dir"], seed=seed, draws=s3c["draws"], tune=s3c["tune"],
                 chains=s3c["chains"], method=s3c["method"], n_particles=s3c["n_particles"])
    shared = {"s1": s1, "s2": s2, "s2c": s2c, "s3": s3}

    def factory(regime, k, _seed):
        if regime == "A":
            return [B2ProductPrice(product_slopes=True), s1, s2, s3]
        if regime == "B":
            return [B2WarmOffset(k=k, seed=seed), WarmOffset(s1, s1, k, seed), WarmOffset(s2, s2, k, seed), s3]
        return [B2ProductPrice(product_slopes=True), s1, s2c, s3]

    return factory, shared


def aggregate_table(res: dict) -> pd.DataFrame:
    rows = []
    for regime, models in res.items():
        for model, r in models.items():
            d, s = r["demand"], r["spread"]
            rows.append({
                "regime": regime, "model": model,
                "mean pred / obs": f"{r['mean_pred']:.3f} / {r['mean_obs']:.3f}",
                "demand MAE": f"{d['demand_mae']:.3f}", "slope corr": f"{d['slope_correlation']:.2f}",
                "curves rising": d["n_products_curve_rises"],
                "free pred / obs": f"{d['free_predicted']:.2f} / {d['free_observed']:.2f}",
                "person-rate SD pred / obs": f"{s['pred_sd']:.3f} / {s['obs_sd']:.3f}",
                "person-rate corr": f"{s['person_rate_corr']:.2f}",
            })
    return pd.DataFrame(rows)


def segment_table(res: dict, regime: str) -> pd.DataFrame:
    rows = []
    for model, r in res[regime].items():
        seg = pd.DataFrame(r["segments"])
        for _, x in seg.iterrows():
            rows.append({"model": model, "segment": f"{x.dimension}: {x.level}",
                         "buy rate pred / obs": f"{x.pred_rate:.3f} / {x.obs_rate:.3f}",
                         "price sens. pred / obs": f"{x.pred_sensitivity:.3f} / {x.obs_sensitivity:.3f}"})
    t = pd.DataFrame(rows)
    return t.pivot(index="segment", columns="model", values="buy rate pred / obs"), \
        t.pivot(index="segment", columns="model", values="price sens. pred / obs")


def segment_fidelity(res: dict) -> pd.DataFrame:
    """How well each model reproduces between-segment differences: correlation and MAE
    of segment-level buy rate and price sensitivity, across all 13 segment levels."""
    rows = []
    for regime, models in res.items():
        for model, r in models.items():
            s = pd.DataFrame(r["segments"])
            rows.append({
                "regime": regime, "model": model,
                "rate corr": np.corrcoef(s.obs_rate, s.pred_rate)[0, 1] if s.pred_rate.std() > 1e-9 else np.nan,
                "rate MAE": (s.obs_rate - s.pred_rate).abs().mean(),
                "sensitivity corr": np.corrcoef(s.obs_sensitivity, s.pred_sensitivity)[0, 1],
                "sensitivity MAE": (s.obs_sensitivity - s.pred_sensitivity).abs().mean(),
            })
    return pd.DataFrame(rows).round(3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stat.yaml")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    cfg = load_yaml(a.config)
    dcfg = load_data_config(cfg["data_config"])
    n_boot = 100 if a.smoke else cfg["n_boot"]
    out = ROOT / "results" / (cfg["experiment"] + ("_smoke" if a.smoke else ""))
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    df = load_eval_frame(dcfg.processed_dir)
    feats = build_person_features(dcfg.processed_dir)
    folds = pd.read_parquet(dcfg.processed_dir / "person_folds.parquet")
    test_pids = set(folds.pid[folds.smoke]) if a.smoke else None
    if a.smoke:  # tiny S3 for the smoke run
        cfg["s3"] = {**cfg["s3"], "draws": 50, "tune": 50, "chains": 2, "cache_dir": "data/cache/s3_smoke"}
    factory, shared = make_factory(feats, cfg)
    pred, timings = run_predictions(df, cfg, factory, test_pids)
    pred.to_parquet(out / "predictions.parquet", index=False)

    res = evaluate(pred, dcfg.processed_dir, n_boot, cfg["seed"])
    comps = []
    for reg, a_, b_ in [("A", "S2_gbm", "B2s_product_price_slopes"), ("A", "S3_bayes", "B2s_product_price_slopes"),
                        ("A", "S2_gbm", "S3_bayes"), ("A", "S1_knn", "B2s_product_price_slopes"),
                        ("C", "S2_gbm", "B2s_product_price_slopes"), ("C", "S3_bayes", "B2s_product_price_slopes"),
                        ("C", "S1_knn", "B2s_product_price_slopes")]:
        for metric in ("log_loss", "accuracy"):
            comps.append(paired(pred, reg, a_, b_, metric, n_boot, cfg["seed"]))
    for k in cfg["warm_ks"]:
        for a_ in ("S3_bayes", "S2_gbm_warm", "S1_knn_warm"):
            comps.append(paired(pred, f"B_k{k}", a_, "B2w_warm_offset", "log_loss", n_boot, cfg["seed"]))

    s3 = shared["s3"]
    diag = pd.DataFrame([{k: v for k, v in d.items() if k != "global_summary"} | {"fit": key}
                         for key, d in s3.diagnostics.items()])
    imp = pd.concat(shared["s2"].importances, axis=1).mean(axis=1).sort_values(ascending=False)
    imp_c = pd.concat(shared["s2c"].importances, axis=1).mean(axis=1).sort_values(ascending=False)
    tuned = {"S1": [st["params"] for st in shared["s1"]._cache.values()],
             "S2_n_iter": [st["n_iter"] for st in shared["s2"]._cache.values()],
             "S2C_n_iter": [st["n_iter"] for st in shared["s2c"]._cache.values()]}

    table, agg, fid = results_table(res), aggregate_table(res), segment_fidelity(res)
    seg_rate, seg_sens = segment_table(res, "A")
    write_json(out / "metrics.json", {"metrics": res, "paired": comps, "timings_sec": timings,
                                      "s3_diagnostics": list(s3.diagnostics.values()), "tuned": tuned})
    write_json(out / "config.json", {**cfg, "smoke": a.smoke, "n_boot_used": n_boot})
    table.to_csv(out / "results_table.csv", index=False)
    imp.to_csv(out / "s2_importance_A.csv", header=["logloss_increase"])

    if not a.smoke:
        products = pd.read_parquet(dcfg.processed_dir / "products.parquet")
        pa = pred[pred.regime == "A"]
        plot_demand_curves(pa, ["B2s_product_price_slopes", "S2_gbm", "S3_bayes"], products, cfg["plot_products"],
                           out / "demand_curves_A.png")
        plot_reliability(pa, ["B2s_product_price_slopes", "S1_knn", "S2_gbm", "S3_bayes"], out / "reliability_A.png",
                         "Calibration, regime A (cold start)")
        plot_spread(pa, ["B2s_product_price_slopes", "S2_gbm", "S3_bayes"], out / "spread_A.png",
                    "Individual buy rates, regime A: observed vs twins")
        plot_spread(pred[pred.regime == "B_k10"], ["B2w_warm_offset", "S3_bayes"], out / "spread_B10.png",
                    "Individual buy rates, regime B (k=10 revealed)")
        plot_importance(imp.head(20), out / "s2_importance_A.png", "S2: top 20 features (log-loss increase when shuffled)")
        # individual demand curves (S3) for 5 example persons of one test fold
        f = cfg["example_persons_fold"]
        train = df[df.person_fold != f]
        s3.fit(train)
        test_f = df[df.person_fold == f]
        rates = test_f.groupby("pid").y.mean().sort_values()
        picks = [rates.index[int(q * (len(rates) - 1))] for q in (0.05, 0.3, 0.5, 0.7, 0.95)]
        split = next(s for s in regime_b(df, cfg["n_person_folds"], ks=(10,), seed=cfg["seed"]) if s.fold == f)
        prods = products.reset_index(drop=True)
        grid = np.round(np.arange(0, 2.01, 0.2), 2)
        curves = []
        for pid_ in picks:
            cold = s3.demand_curve(pid_, grid, None, prods).assign(kind="cold start (survey only)")
            warm = s3.demand_curve(pid_, grid, split.revealed, prods).assign(kind="warm (+10 revealed decisions)")
            curves.append(pd.concat([cold, warm]).assign(pid=pid_))
        curves = pd.concat(curves)
        curves.to_csv(out / "s3_person_curves.csv", index=False)
        plot_person_curves(curves, test_f[test_f.pid.isin(picks)], out / "s3_person_curves.png")

    md = [f"# {cfg['experiment']}{' (smoke)' if a.smoke else ''}", "",
          f"Bootstrap: {n_boot} person resamples, 95% CIs. Ceiling = wave 3 vs wave 4 agreement on the same rows.", "",
          "## Individual-level metrics", "", table.to_markdown(index=False), "",
          "## Aggregate checks", "", agg.to_markdown(index=False), "",
          "## Segment fidelity (13 segment levels: income, spendthrift, green tertiles; age band)", "",
          fid.to_markdown(index=False), "",
          "### Regime A: segment buy rate (pred / obs)", "", seg_rate.to_markdown(), "",
          "### Regime A: segment price sensitivity (buy rate at <=0.4x minus >=1.6x ref price; pred / obs)", "",
          seg_sens.to_markdown(), "",
          "## Paired comparisons (a − b; negative log-loss diff = a better)", "",
          pd.DataFrame(comps).round(4).to_markdown(index=False), "",
          "## S3 diagnostics (one row per fit)", "", diag.round(3).to_markdown(index=False), "",
          "## S2 feature importance (regime A, mean over fits; top 20)", "",
          imp.head(20).round(5).to_frame("log-loss increase").to_markdown(), "",
          "## S2 feature importance (regime C, top 10)", "", imp_c.head(10).round(5).to_frame("log-loss increase").to_markdown(), "",
          f"Tuned hyperparameters: {tuned}", "", f"Runtime: {time.time() - t0:.0f}s", ""]
    (out / "results.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
