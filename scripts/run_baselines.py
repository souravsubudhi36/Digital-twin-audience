"""Milestone 2: run baselines B0-B2 (+B2s, B2w) in regimes A, B, C and evaluate."""
from __future__ import annotations

import argparse
import time

import pandas as pd

from twin.config import ROOT, load_data_config, load_yaml
from twin.eval.regimes import load_eval_frame
from twin.eval.runner import evaluate, paired, results_table, run_predictions, write_json
from twin.models.baselines import baseline_models
from twin.report.plots import plot_demand_curves, plot_reliability, plot_spread


def aggregate_table(res: dict) -> pd.DataFrame:
    rows = []
    for regime, models in res.items():
        for model, r in models.items():
            d, s = r["demand"], r["spread"]
            rows.append({
                "regime": regime, "model": model,
                "mean pred / obs": f"{r['mean_pred']:.3f} / {r['mean_obs']:.3f}",
                "demand MAE": f"{d['demand_mae']:.3f}",
                "slope corr": f"{d['slope_correlation']:.2f}",
                "curves rising": d["n_products_curve_rises"],
                "free pred / obs": f"{d['free_predicted']:.2f} / {d['free_observed']:.2f}",
                "person-rate SD pred / obs": f"{s['pred_sd']:.3f} / {s['obs_sd']:.3f}",
                "person-rate corr": f"{s['person_rate_corr']:.2f}",
            })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/baselines.yaml")
    ap.add_argument("--smoke", action="store_true", help="evaluate only the 20 smoke persons, 100 bootstraps")
    a = ap.parse_args()
    cfg = load_yaml(a.config)
    dcfg = load_data_config(cfg["data_config"])
    n_boot = 100 if a.smoke else cfg["n_boot"]
    out = ROOT / "results" / (cfg["experiment"] + ("_smoke" if a.smoke else ""))
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    df = load_eval_frame(dcfg.processed_dir)
    test_pids = None
    if a.smoke:
        folds = pd.read_parquet(dcfg.processed_dir / "person_folds.parquet")
        test_pids = set(folds.pid[folds.smoke])
    pred, timings = run_predictions(df, cfg, baseline_models, test_pids)
    pred.to_parquet(out / "predictions.parquet", index=False)

    res = evaluate(pred, dcfg.processed_dir, n_boot, cfg["seed"])
    comparisons = [paired(pred, "A", "B2s_product_price_slopes", "B2_product_price", "log_loss", n_boot, cfg["seed"])]
    for k in cfg["warm_ks"]:
        comparisons.append(paired(pred, f"B_k{k}", "B2w_warm_offset", "B2s_product_price_slopes", "log_loss", n_boot, cfg["seed"]))
        comparisons.append(paired(pred, f"B_k{k}", "B2w_warm_offset", "B2s_product_price_slopes", "accuracy", n_boot, cfg["seed"]))

    table, agg = results_table(res), aggregate_table(res)
    write_json(out / "metrics.json", {"metrics": res, "paired": comparisons, "timings_sec": timings})
    write_json(out / "config.json", {**cfg, "smoke": a.smoke, "n_boot_used": n_boot})
    table.to_csv(out / "results_table.csv", index=False)

    if not a.smoke:
        products = pd.read_parquet(dcfg.processed_dir / "products.parquet")
        pa = pred[pred.regime == "A"]
        plot_demand_curves(pa, ["B1_population_rate", "B2_product_price", "B2s_product_price_slopes"], products,
                           cfg["plot_products"], out / "demand_curves_A.png")
        plot_reliability(pa, ["B2_product_price", "B2s_product_price_slopes"], out / "reliability_A.png",
                         "Calibration, regime A (cold start)")
        plot_spread(pa, ["B2s_product_price_slopes"], out / "spread_A.png",
                    "Individual buy rates, regime A: observed vs average-shopper model")
        plot_spread(pred[pred.regime == "B_k10"], ["B2s_product_price_slopes", "B2w_warm_offset"], out / "spread_B10.png",
                    "Individual buy rates, regime B (k=10 revealed)")

    md = [f"# {cfg['experiment']}{' (smoke)' if a.smoke else ''}", "",
          f"Bootstrap: {n_boot} person resamples, 95% percentile CIs. Ceiling = wave 3 vs wave 4 agreement on the same rows.", "",
          "## Individual-level metrics", "", table.to_markdown(index=False), "",
          "## Aggregate checks", "", agg.to_markdown(index=False), "",
          "## Paired comparisons (a − b; negative log-loss diff = a better)", "",
          pd.DataFrame(comparisons).round(4).to_markdown(index=False), "",
          f"Runtime: {time.time() - t0:.0f}s", ""]
    (out / "results.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
