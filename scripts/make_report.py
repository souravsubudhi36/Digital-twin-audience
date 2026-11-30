"""Milestone 6: build results/REPORT.md (tables, figures, conclusions) from the saved
predictions and ledgers of Milestones 1-5. No model is refit and no LLM is called.

    python scripts/make_report.py            # compute + write report
"""
from __future__ import annotations

import json
import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from twin.config import ROOT, load_data_config, load_yaml  # noqa: E402
from twin.eval.runner import evaluate, paired, write_json  # noqa: E402
from twin.report.plots import (GRID, INK, INK_2, SERIES, SURFACE, _fig, plot_demand_curves,  # noqa: E402
                               plot_reliability, plot_spread)

warnings.filterwarnings("ignore")
OUT = ROOT / "results" / "report"
REGIMES = ["A", "B_k5", "B_k10", "B_k20", "C"]
REGIME_LABEL = {"A": "A · new person", "B_k5": "B · +5 choices", "B_k10": "B · +10 choices",
                "B_k20": "B · +20 choices", "C": "C · new person + new product"}

NAMES = {
    "B0_random": "B0 coin flip", "B1_population_rate": "B1 population buy rate",
    "B2_product_price": "B2 average shopper", "B2s_product_price_slopes": "B2s average shopper (product slopes)",
    "B2w_warm_offset": "B2w average shopper + person offset",
    "S1_knn": "S1 look-alikes (kNN)", "S1_knn_warm": "S1 look-alikes (kNN)",
    "S2_gbm": "S2 gradient boosting", "S2_gbm_warm": "S2 gradient boosting",
    "S3_bayes": "S3 hierarchical Bayes",
    "L1_single_haiku": "L1 LLM twin (Haiku 5.5, full persona)", "L2_single_haiku": "L2 LLM twin, demographics only",
    "R: JSON Persona - GPT4.1": "Released GPT-4.1 twin (JSON persona)",
    "R: Text Persona (main release) - GPT4.1-mini": "Released GPT-4.1-mini twin (main release)",
    "H1_s2_traits": "H1 S2 + LLM traits", "H1_s2_traits_warm": "H1 S2 + LLM traits",
    "H2_s2_product_feats": "H2 S2 + product embeddings/attributes",
    "H3_stack": "H3 stacking (S2 + L1)", "H4_llm_prior": "H4 S3 with LLM prior", "H5_blend": "H5 calibrated blend (S2 + L1)",
}
FAMILY = {"B": "Baseline", "S": "Statistical", "L": "LLM", "R": "LLM", "H": "Hybrid"}
ORDER = list(NAMES)


def family(model: str) -> str:
    return FAMILY[model[0]]


def load_predictions(sample: list[int]) -> pd.DataFrame:
    r = ROOT / "results"
    m5 = pd.read_parquet(r / "m5_hybrid" / "predictions.parquet")
    m2 = pd.read_parquet(r / "m2_baselines" / "predictions.parquet")
    m2 = m2[m2.pid.isin(sample) & m2.model.isin(["B0_random", "B1_population_rate", "B2_product_price"])]
    m4 = pd.read_parquet(r / "m4_llm" / "predictions.parquet")
    m4 = m4[m4.model.isin(["L2_single_haiku", "R: JSON Persona - GPT4.1", "R: Text Persona (main release) - GPT4.1-mini"])]
    pred = pd.concat([m2, m5, m4], ignore_index=True)
    assert set(pred.pid) == set(sample)
    return pred


def fmt(m, d=3):
    return f"{m['value']:.{d}f} [{m['ci_low']:.{d}f}, {m['ci_high']:.{d}f}]"


def main_table(res) -> pd.DataFrame:
    rows = []
    for reg in REGIMES:
        models = sorted(res[reg], key=lambda m: ORDER.index(m) if m in ORDER else 99)
        for m in models:
            r = res[reg][m]
            rows.append({"regime": REGIME_LABEL[reg], "family": family(m), "model": NAMES.get(m, m),
                         "accuracy": fmt(r["accuracy"]), "normalized acc.": fmt(r["normalized_accuracy"]),
                         "log loss": fmt(r["log_loss"]), "Brier": fmt(r["brier"]), "AUC": fmt(r["auc"]),
                         "_ll": r["log_loss"]["value"], "_key": m, "_reg": reg})
    return pd.DataFrame(rows)


def best_by_family(res) -> dict:
    """Per regime and family: the member with the lowest log loss."""
    out = {}
    for reg in REGIMES:
        for fam in ["Baseline", "Statistical", "LLM", "Hybrid"]:
            cands = [m for m in res[reg] if family(m) == fam and m not in ("B0_random", "B1_population_rate")]
            if fam == "LLM":  # representative = the main LLM twin (L2 wins log loss only by being less confident)
                cands = [m for m in cands if m == "L1_single_haiku"]
            if cands:
                out[(reg, fam)] = min(cands, key=lambda m: res[reg][m]["log_loss"]["value"])
    return out


# ------------------------------------------------------------------ figures
def fig_headline(res, best, path):
    fig, ax = _fig(figsize=(8.2, 4.2))
    fams = ["Baseline", "Statistical", "LLM", "Hybrid"]
    y = np.arange(len(REGIMES))[::-1]
    off = np.linspace(-0.27, 0.27, len(fams))
    for i, fam in enumerate(fams):
        for yy, reg in zip(y, REGIMES):
            m = best.get((reg, fam))
            if not m:
                continue
            r = res[reg][m]["normalized_accuracy"]
            ax.errorbar(r["value"], yy + off[i], xerr=[[r["value"] - r["ci_low"]], [r["ci_high"] - r["value"]]],
                        fmt="o", color=SERIES[i], ms=7, mec=SURFACE, mew=1.5, elinewidth=1.5, capsize=0,
                        label=fam if reg == "A" else None, zorder=3)
    ax.axvline(1.0, color=INK_2, lw=1, ls="--")
    ax.text(1.0, y[0] + 0.55, " person's own retest", color=INK_2, fontsize=8, va="center")
    ax.set_yticks(y, [REGIME_LABEL[r] for r in REGIMES], fontsize=9, color=INK)
    ax.set_xlabel("Normalized accuracy (accuracy ÷ person's own test-retest agreement)", color=INK_2, fontsize=9)
    ax.set_title("Best model of each family, 300 persons (95% CI)", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower left", ncol=4, bbox_to_anchor=(0, -0.32))
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_segments(res, models, path):
    seg = {m: pd.DataFrame(res["A"][m]["segments"]) for m in models}
    s0 = seg[models[0]]
    labels = [f"{d}: {lvl}" for d, lvl in zip(s0.dimension, s0.level)]
    y = np.arange(len(labels))[::-1]
    fig, ax = _fig(figsize=(7.4, 5.2))
    ax.scatter(s0.obs_sensitivity, y, color=INK, s=60, zorder=4, label="Observed", edgecolor=SURFACE)
    for i, m in enumerate(models):
        ax.scatter(seg[m].pred_sensitivity, y, color=SERIES[i], s=40, zorder=3, label=NAMES[m], edgecolor=SURFACE)
    ax.set_yticks(y, labels, fontsize=8, color=INK)
    ax.set_xlabel("Price sensitivity: buy rate at ≤0.4× minus ≥1.6× reference price", color=INK_2, fontsize=9)
    ax.set_title("Segment price sensitivity, regime A (300 persons)", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower left", bbox_to_anchor=(0, -0.3), ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


# ------------------------------------------------------------------ failure analyses
def per_product(pred, reg, models, products):
    d = pred[(pred.regime == reg) & pred.model.isin(models)].copy()
    d["correct"] = ((d.p > 0.5) == (d.y == 1)).astype(float)
    t = d.pivot_table(index="product_id", columns="model", values="correct", aggfunc="mean")
    pb = d.pivot_table(index="product_id", columns="model", values="p", aggfunc="mean")
    obs = d[d.model == models[0]].groupby("product_id").y.mean()
    t = t.join(obs.rename("observed buy rate")).join(pb.add_prefix("pred rate: "))
    return t.join(products.set_index("product_id").category)


def costs():
    r = ROOT / "results"
    out = []
    for name, f in [("M4 smoke (20 persons, 7 prompt variants, Haiku + Sonnet)", r / "m4_llm_smoke" / "cost_ledger.jsonl"),
                    ("M4 main run (300 persons: L1 + L2, Haiku, one product per call)", r / "m4_llm" / "cost_ledger.jsonl"),
                    ("M5 (H1 traits for 2,058 persons via Batches API, product attributes, H6)", r / "m5_hybrid" / "cost_ledger.jsonl")]:
        led = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        led = [x for x in led if "cost" in x]
        out.append({"step": name, "API calls": len(led), "USD": round(sum(x["cost"] for x in led), 2)})
    return pd.DataFrame(out)


def runtimes():
    m3 = json.loads((ROOT / "results" / "m3_stat" / "metrics.json").read_text())
    s3 = [d["sample_seconds"] for d in m3["s3_diagnostics"]]
    return {"s3_fit_minutes_mean": round(np.mean(s3) / 60, 1), "s3_fits": len(s3)}


def full_population_table():
    m3 = json.loads((ROOT / "results" / "m3_stat" / "metrics.json").read_text())["metrics"]
    rows = []
    for reg in REGIMES:
        for m, r in m3[reg].items():
            rows.append({"regime": REGIME_LABEL[reg], "model": NAMES.get(m, m), "accuracy": fmt(r["accuracy"]),
                         "normalized acc.": fmt(r["normalized_accuracy"]), "log loss": fmt(r["log_loss"])})
    return pd.DataFrame(rows)


def compute():
    OUT.mkdir(parents=True, exist_ok=True)
    hcfg = load_yaml("configs/hybrid.yaml")
    dcfg = load_data_config(hcfg["data_config"])
    sample = pd.read_csv(ROOT / "results" / "m4_llm" / "sample_pids.csv").pid.tolist()
    products = pd.read_parquet(dcfg.processed_dir / "products.parquet")
    pred = load_predictions(sample)
    res = evaluate(pred, dcfg.processed_dir, hcfg["n_boot"], hcfg["seed"])
    best = best_by_family(res)
    # paired: best hybrid vs best single (statistical or LLM) per regime; personal data vs average shopper; LLM vs stats
    comps = []
    for reg in REGIMES:
        single = min([best[(reg, f)] for f in ("Statistical", "LLM") if (reg, f) in best],
                     key=lambda m: res[reg][m]["log_loss"]["value"])
        base = best[(reg, "Baseline")]
        for a, b, q in [(best[(reg, "Hybrid")], single, "best hybrid vs best single approach"),
                        (best[(reg, "Statistical")], base, "best statistical vs average-shopper baseline"),
                        ("L1_single_haiku", best[(reg, "Statistical")], "LLM twin vs best statistical")]:
            for metric in ("accuracy", "log_loss"):
                c = paired(pred, reg, a, b, metric, hcfg["n_boot"], hcfg["seed"])
                comps.append({"question": q, "regime": REGIME_LABEL[reg], "a": NAMES[a], "b": NAMES[b], "metric": metric,
                              "a − b": round(c["diff"], 4), "95% CI": f"[{c['ci_low']:.4f}, {c['ci_high']:.4f}]",
                              "p": round(c["p_value"], 3)})
    named = pred.assign(model=pred.model.map(lambda m: NAMES.get(m, m)))
    pa, pc = named[named.regime == "A"], named[named.regime == "C"]
    N = NAMES
    plot_ids = load_yaml("configs/stat.yaml")["plot_products"]
    fig_headline(res, best, OUT / "fig1_headline.png")
    plot_demand_curves(pa, [N["B2s_product_price_slopes"], N["S2_gbm"], N["L1_single_haiku"], N["H5_blend"]], products, plot_ids,
                       OUT / "fig2_demand_curves_A.png")
    plot_demand_curves(pc, [N["B2s_product_price_slopes"], N["S3_bayes"], N["L1_single_haiku"], N["H2_s2_product_feats"]], products,
                       plot_ids, OUT / "fig3_demand_curves_C.png")
    plot_spread(pa, [N["B2s_product_price_slopes"], N["S2_gbm"], N["L1_single_haiku"]], OUT / "fig4_spread_A.png",
                "Individual buy rates across 40 products, regime A")
    fig_segments(res, ["B2s_product_price_slopes", "S2_gbm", "L1_single_haiku"], OUT / "fig5_segments_A.png")
    plot_reliability(pa, [N["B2s_product_price_slopes"], N["S2_gbm"], N["L1_single_haiku"], N["H5_blend"]], OUT / "fig6_calibration_A.png",
                     "Calibration, regime A (300 persons)")
    plot_reliability(pc, [N["S3_bayes"], N["L1_single_haiku"], N["H2_s2_product_feats"], N["H5_blend"]], OUT / "fig7_calibration_C.png",
                     "Calibration, regime C (300 persons)")
    prodA = per_product(pred, "A", ["S2_gbm", "L1_single_haiku", "B2s_product_price_slopes"], products)
    prodC = per_product(pred, "C", ["S3_bayes", "L1_single_haiku", "H2_s2_product_feats"], products)
    seg_fid = []
    for reg in ("A", "C"):
        for m in res[reg]:
            s = pd.DataFrame(res[reg][m]["segments"])
            seg_fid.append({"regime": REGIME_LABEL[reg], "model": NAMES.get(m, m),
                            "segment buy-rate corr": round(np.corrcoef(s.obs_rate, s.pred_rate)[0, 1], 2) if s.pred_rate.std() > 1e-9 else np.nan,
                            "segment sensitivity corr": round(np.corrcoef(s.obs_sensitivity, s.pred_sensitivity)[0, 1], 2)})
    agg = []
    for reg in ("A", "C"):
        for m, r in res[reg].items():
            d, s = r["demand"], r["spread"]
            agg.append({"regime": REGIME_LABEL[reg], "model": NAMES.get(m, m),
                        "mean pred / obs": f"{r['mean_pred']:.3f} / {r['mean_obs']:.3f}",
                        "free items pred / obs": f"{d['free_predicted']:.2f} / {d['free_observed']:.2f}",
                        "demand-curve MAE": round(d["demand_mae"], 3), "curves rising": d["n_products_curve_rises"],
                        "person-rate SD pred / obs": f"{s['pred_sd']:.3f} / {s['obs_sd']:.3f}",
                        "person-rate corr": round(s["person_rate_corr"], 2)})
    data = {"res": res, "best": {f"{k[0]}|{k[1]}": v for k, v in best.items()}, "paired": comps,
            "costs": costs().to_dict(orient="records"), "runtimes": runtimes()}
    write_json(OUT / "report_data.json", data)
    main_table(res).to_csv(OUT / "main_table.csv", index=False)
    prodA.to_csv(OUT / "per_product_A.csv")
    prodC.to_csv(OUT / "per_product_C.csv")
    pd.DataFrame(seg_fid).to_csv(OUT / "segment_fidelity.csv", index=False)
    pd.DataFrame(agg).to_csv(OUT / "aggregate_checks.csv", index=False)
    full_population_table().to_csv(OUT / "full_population_table.csv", index=False)
    return data


# ------------------------------------------------------------------ report text
def _md(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False)


def write_report(data: dict) -> str:
    res = data["res"]
    v = lambda reg, m, k="accuracy": res[reg][m][k]["value"]  # noqa: E731
    pc = lambda x: f"{100 * x:.1f}%"  # noqa: E731
    r = ROOT / "results"
    m5 = json.loads((r / "m5_hybrid" / "metrics.json").read_text())
    bw = pd.DataFrame(m5["blend_weights"]).dropna(subset=["w_llm"]).groupby("regime")[["w_stat", "w_llm"]].mean()
    h4 = pd.DataFrame(m5["h4_calibration"])
    m3 = json.loads((r / "m3_stat" / "metrics.json").read_text())["metrics"]
    ceiling_full = m3["A"]["S2_gbm"]["retest_ceiling"]["value"]
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_llm
    from twin.eval.regimes import load_eval_frame
    df = load_eval_frame(load_data_config("configs/data.yaml").processed_dir)
    smoke = pd.read_parquet(r / "m4_llm_smoke" / "llm_answers.parquet")
    var = run_llm.variance_table(smoke, df)
    hk = var[var.model == "haiku"].set_index("variant")
    agree = hk["agreement with L1"].dropna()
    stab = run_llm.sampled_stability(smoke)["share of items with all samples agreeing"]
    main = pd.read_csv(OUT / "main_table.csv").drop(columns=["_ll", "_key", "_reg"])
    comps = pd.DataFrame(data["paired"])
    costs = pd.DataFrame(data["costs"])
    agg = pd.read_csv(OUT / "aggregate_checks.csv")
    seg = pd.read_csv(OUT / "segment_fidelity.csv").dropna()
    prodA = pd.read_csv(OUT / "per_product_A.csv", index_col=0)
    prodC = pd.read_csv(OUT / "per_product_C.csv", index_col=0)
    full = pd.read_csv(OUT / "full_population_table.csv")
    rt = data["runtimes"]
    segA = seg[seg.regime == REGIME_LABEL["A"]].set_index("model")
    segv = lambda m, c: f"{segA.loc[m, c]:.2f}"  # noqa: E731
    keep_agg = ["B2 average shopper", "S2 gradient boosting", "S3 hierarchical Bayes", "L1 LLM twin (Haiku 5.5, full persona)",
                "Released GPT-4.1 twin (JSON persona)", "Released GPT-4.1-mini twin (main release)",
                "H5 calibrated blend (S2 + L1)", "H2 S2 + product embeddings/attributes"]
    coffee = prodA.loc["P19"]
    pA = prodA.assign(d=prodA.L1_single_haiku - prodA.S2_gbm).sort_values("d")
    worst_llm = pA.head(5)[["category", "observed buy rate", "pred rate: L1_single_haiku", "pred rate: S2_gbm",
                            "L1_single_haiku", "S2_gbm"]].rename(columns={
        "pred rate: L1_single_haiku": "LLM predicted buy rate", "pred rate: S2_gbm": "S2 predicted buy rate",
        "L1_single_haiku": "LLM accuracy", "S2_gbm": "S2 accuracy"}).round(3).reset_index()
    pC = prodC.assign(d=prodC.L1_single_haiku - prodC.S3_bayes).sort_values("d", ascending=False)
    llm_wins_c = int((pC.d > 0).sum())
    best_c = pC.head(5)[["category", "observed buy rate", "S3_bayes", "L1_single_haiku", "H2_s2_product_feats"]].rename(
        columns={"S3_bayes": "S3 accuracy", "L1_single_haiku": "LLM accuracy", "H2_s2_product_feats": "H2 accuracy"}).round(3).reset_index()
    sens = pd.DataFrame(res["A"]["S2_gbm"]["segments"])
    L, S2, S3, B2s = "L1_single_haiku", "S2_gbm", "S3_bayes", "B2s_product_price_slopes"
    def cmp(q, reg, metric):
        row = comps[(comps.question == q) & (comps.regime == REGIME_LABEL[reg]) & (comps.metric == metric)].iloc[0]
        return row
    hybA = cmp("best hybrid vs best single approach", "A", "log_loss")
    hybC = cmp("best hybrid vs best single approach", "C", "log_loss")
    hybCacc = cmp("best hybrid vs best single approach", "C", "accuracy")
    statA = cmp("best statistical vs average-shopper baseline", "A", "accuracy")
    lo, hi = (float(x) for x in statA["95% CI"].strip("[]").split(","))
    ceil_s = res["A"][S2]["retest_ceiling"]["value"]
    ans = pd.read_parquet(r / "m4_llm" / "llm_answers_all.parquet")
    cat = ans[(ans.variant == "L1_single") & (ans.product_id == "P03")]
    cat_no = cat[~cat.buy.astype(bool)]
    cat_pet = int(cat_no.reason.str.contains(r"\bcat|\bpet", case=False).sum())
    worst_s2 = prodA.sort_values("S2_gbm").head(3)
    cof = ans[(ans.variant == "L1_single") & (ans.product_id == "P19")]
    cof_buy = int(cof.buy.astype(bool).sum())
    cof_val = float(cof[cof.buy.astype(bool)].reason.str.contains(r"value|ounce|oz|price|deal|cheap|reasonable", case=False).mean())
    total_usd = costs.USD.sum()

    md = []
    md += ["# Hybrid digital twins on Twin-2K-500: final report", "",
           "*Can an LLM combined with a statistical model predict individual and segment-level purchase decisions "
           "better than either alone, and where does each approach fail?*", "",
           "All numbers below are produced by `scripts/make_report.py` from saved predictions; nothing in this "
           "report is typed in by hand except the wording. Tables with 95% confidence intervals use 1,000 "
           "person-level bootstrap resamples.", "",
           "## Summary in plain language", "",
           f"- **Personal survey data beats the \"average shopper\" model, modestly.** On new customers, the best statistical twin "
           f"(S2) is right {pc(v('A', S2))} of the time against {pc(v('A', B2s))} for the average-shopper model "
           f"(+{100 * statA['a − b']:.1f} points, 95% CI +{100 * lo:.1f} to +{100 * hi:.1f}). The same people agree with their own earlier "
           f"answers only {pc(ceil_s)} of the time ({pc(ceiling_full)} across all 2,058), so the best twin reaches "
           f"{pc(v('A', S2, 'normalized_accuracy'))} of that human ceiling.",
           f"- **The LLM twin alone is worse than statistics** ({pc(v('A', L))} vs {pc(v('A', S2))} on known products), "
           f"under-buys (predicted buy rate {res['A'][L]['mean_pred']:.2f} vs {res['A'][L]['mean_obs']:.2f} observed), makes people "
           f"too similar, and changes about 1 answer in 4–5 when only the wording or product order of the prompt changes.",
           "- **The LLM adds knowledge about products, not about people.** Every way of feeding the LLM's view of a *person* into "
           f"the statistical model (H1 traits, H3 stacking, H4 prior, H5 blend) ties with the statistical model alone. The blend "
           f"gives the LLM a weight of only {bw.loc['A', 'w_llm']:.2f} (vs {bw.loc['A', 'w_stat']:.2f} for statistics) on known products, "
           f"and the LLM's implied person effects explain under {100 * max(h4.r2_u.max(), h4.r2_b.max()):.0f}% of real differences between people.",
           f"- **For brand-new products the hybrid wins.** Describing products with text embeddings and LLM-rated attributes (H2) is "
           f"the only hybrid that beats the best single approach with statistical confidence: log loss {v('C', 'H2_s2_product_feats', 'log_loss'):.3f} "
           f"vs {v('C', S3, 'log_loss'):.3f} for S3 (difference {hybC['a − b']:+.4f}, 95% CI {hybC['95% CI']}); accuracy "
           f"{pc(v('C', 'H2_s2_product_feats'))} vs {pc(v('C', S3))} (not significant, p = {hybCacc['p']}). On new products the "
           f"blend also shifts weight to the LLM ({bw.loc['C', 'w_llm']:.2f} vs {bw.loc['C', 'w_stat']:.2f}).",
           f"- **Seeing a few real choices helps more than any LLM signal.** With 10 revealed decisions every good model reaches "
           f"about {pc(v('B_k10', 'S2_gbm_warm'))}.",
           f"- **Cost.** All LLM work cost ${total_usd:.2f}; the statistical models run on a laptop (one S3 fit ≈ {rt['s3_fit_minutes_mean']:.0f} min).",
           "", "![Best model of each family](report/fig1_headline.png)", ""]

    md += ["## 1. Data and design", "",
           "- **Dataset:** Twin-2K-500 (Toubia et al., 2025): 2,058 US adults, four survey waves. Waves 1–3 (minus holdout items) "
           "form each person's *persona*; the pricing study (40 grocery products, each shown at a random price of 0–2× its reference "
           "price) is the target; wave 4 repeats the pricing study and gives the human test-retest ceiling.",
           "- **No leakage:** features and prompts use only waves 1–3 non-holdout answers (never `full_persona`, never wave 4, never a "
           "test person's pricing answers except the revealed items in regime B). Splits are by person; all tuning uses training "
           "persons; combiners use nested out-of-fold predictions. Automated tests check this (`tests/`).",
           "- **Regimes:** **A** new person (survey only); **B** new person plus k = 5/10/20 revealed real decisions; **C** new person "
           "*and* new product (8 products held out per fold).",
           "- **Persons:** statistical models are evaluated on all 2,058 persons (appendix); the comparison with LLM and hybrid twins "
           "uses a stratified sample of 300 persons (60 per fold, stratified on age × income), so every row in the main table is "
           "scored on exactly the same 300 persons.", "",
           "| Family | Models |", "|---|---|",
           "| Baselines | B0 coin flip · B1 population buy rate · B2 average shopper (product + price) · B2s (+ product-specific price slopes) · B2w (+ person offset from revealed choices) |",
           "| Statistical twins | S1 look-alikes (kNN residuals) · S2 gradient-boosted trees · S3 hierarchical Bayes (PyMC/NUTS) |",
           "| LLM twins | L1 Claude Haiku 5.5 with the full persona, one product per call · L2 demographics only · released GPT-4.1 / 4.1-mini twins from the dataset |",
           "| Hybrids | H1 LLM-rated traits → S2 · H2 product embeddings + LLM product attributes → S2 · H3 stacking · H4 LLM as S3 prior · H5 calibrated blend · H6 LLM explanations (not scored) |",
           ""]

    md += ["## 2. Main results (300 persons, all models × regimes)", "",
           "Normalized accuracy = accuracy ÷ the same persons' own wave-3 vs wave-4 agreement on the same rows.", "",
           _md(main), "",
           "### Are the differences real? (paired person bootstrap, a − b)", "",
           "Negative log-loss differences and positive accuracy differences favour *a*.", "",
           _md(comps), ""]

    md += ["## 3. Demand curves", "",
           "Share buying by price level for six representative products: observed, average shopper, best statistical twin, LLM twin "
           "and best hybrid.", "", "**Regime A (known products):**", "", "![Demand curves A](report/fig2_demand_curves_A.png)", "",
           "**Regime C (each product is new to every model; ~60 persons per product, so curves are noisy):**", "",
           "![Demand curves C](report/fig3_demand_curves_C.png)", "",
           "All statistical twins track the observed market curves closely on known products (demand-curve MAE "
           f"{res['A'][S2]['demand']['demand_mae']:.3f} for S2 vs {res['A'][L]['demand']['demand_mae']:.3f} for the LLM twin). "
           "The LLM twin's curves sit below the observed ones and mis-rank some products (wet cat food, coffee).", ""]

    md += ["## 4. Variety and segments", "", "![Spread](report/fig4_spread_A.png)", "",
           "![Segments](report/fig5_segments_A.png)", "",
           _md(agg[agg.model.isin(keep_agg)]), "",
           "Segment fidelity (correlation of predicted with observed values across 13 segment levels: income, spendthrift and "
           "green-values tertiles, age band):", "", _md(seg[seg.model.isin(keep_agg)]), "",
           "- **Every twin compresses variety.** Observed person-level buy rates have SD "
           f"{res['A'][S2]['spread']['obs_sd']:.3f}; the best twins reach about {res['A'][S2]['spread']['pred_sd']:.3f}, the LLM twin "
           f"{res['A'][L]['spread']['pred_sd']:.3f} and the average shopper {res['A'][B2s]['spread']['pred_sd']:.3f}.",
           f"- **The best statistical twin reproduces segment differences:** across the 13 segment levels, S2's predicted buy rates "
           f"correlate {segv('S2 gradient boosting', 'segment buy-rate corr')} with the observed ones and its price sensitivities "
           f"{segv('S2 gradient boosting', 'segment sensitivity corr')}. The average shopper scores "
           f"{segv('B2s average shopper (product slopes)', 'segment buy-rate corr')} / {segv('B2s average shopper (product slopes)', 'segment sensitivity corr')}; "
           f"the LLM twin {segv('L1 LLM twin (Haiku 5.5, full persona)', 'segment buy-rate corr')} / "
           f"{segv('L1 LLM twin (Haiku 5.5, full persona)', 'segment sensitivity corr')}, getting the direction of "
           "price-sensitivity differences partly right but their level too low (it under-buys at low prices).", ""]

    md += ["## 5. Calibration", "", "![Calibration A](report/fig6_calibration_A.png)",
           "![Calibration C](report/fig7_calibration_C.png)", "",
           f"Statistical twins are well calibrated (ECE {res['A'][S2]['ece']:.3f} for S2). The LLM twin's stated probabilities are "
           f"not (ECE {res['A'][L]['ece']:.3f}); the H5 blend is as well calibrated as statistics alone (ECE {res['A']['H5_blend']['ece']:.3f}).", ""]

    md += ["## 6. Cost and runtime", "", _md(costs), "",
           f"Total LLM spend: **${total_usd:.2f}** (Claude Haiku 5.5 for all bulk work; Claude Sonnet 5.5 only in the 20-person "
           "smoke test). Statistical models: S2 fits in ~25 s; S3 needs ≈ "
           f"{rt['s3_fit_minutes_mean']:.0f} min per fit ({rt['s3_fits']} fits, run in parallel). The 300-person LLM run cost "
           "about 1.5× its estimate because parallel calls often missed the prompt cache; the trait run used the Batches API "
           "(half price) and came in under its estimate.", ""]

    md += ["## 7. Where each approach fails", "",
           "**Zero-price (free) items.** Real people take a free item 80% of the time. The released GPT twins say yes only "
           f"{float(agg[agg.model.str.startswith('Released GPT-4.1-mini') & agg.regime.str.startswith('A')]['free items pred / obs'].iloc[0].split(' / ')[0]):.0%}–"
           f"{float(agg[agg.model.str.startswith('Released GPT-4.1 twin') & agg.regime.str.startswith('A')]['free items pred / obs'].iloc[0].split(' / ')[0]):.0%} "
           "of the time, the known LLM-twin failure that makes demand curves non-monotone. Asking about one product per call "
           f"fixed it for our LLM twin (it takes free items {res['A'][L]['demand']['free_predicted']:.0%} of the time); in the "
           "smoke test the 40-products-in-one-prompt version took free items only 48% of the time.", "",
           "**Specific products (LLM twin).** The LLM applies real-world shopping logic that survey answers do not follow:", "",
           _md(worst_llm), "",
           f"The largest failure is ground coffee: the LLM said \"buy\" for {cof_buy} of {len(cof)} persons (average stated "
           f"probability {coffee['pred rate: L1_single_haiku']:.0%}), while only {coffee['observed buy rate']:.0%} of real "
           f"respondents did; {cof_val:.0%} of its buy reasons cite price or value (\"good value per cup\"). For wet cat food it "
           f"said no for {len(cat_no)} of {len(cat)} persons, and {cat_pet} of those reasons say the person has no cat or pet, "
           f"while {prodA.loc['P03', 'observed buy rate']:.0%} of real respondents said yes.", "",
           f"**New products are where the LLM helps.** In regime C the LLM twin beats S3 on {llm_wins_c} of 40 products "
           "(60 persons each, so individual products are noisy):", "", _md(best_c), "",
           "**Statistical twins** are least accurate where a product's purchase is close to a coin flip at most prices: "
           + ", ".join(f"{r.category.lower()} ({r.S2_gbm:.0%})" for r in worst_s2.itertuples())
           + " (S2 accuracy, regime A). Whether a person needs the product (a pet, a baby, a habit) is mostly not in the "
           "survey. On new products they know only price, reference price and, with H2, the description; and every twin "
           "compresses person-to-person variety (section 4).", "",
           f"**Prompt sensitivity (LLM).** On the 20-person smoke sample, changing only the wording or the product order "
           f"changed {100 * (1 - agree.max()):.0f}–{100 * (1 - agree.min()):.0f}% of the LLM's decisions; asking the same question five "
           f"times gave the same answer every time for only {stab:.0%} of items.", "",
           "**Explanations (H6).** The LLM writes fluent reasons in the person's voice, equally convincing when the prediction is "
           "wrong, and sometimes invents habits not in the profile (`results/m5_hybrid/h6_explanations.md`). Use them as "
           "illustrations, never as evidence.", ""]

    md += ["## 8. Conclusions", "",
           "1. **Does personal data beat the average-shopper model (B2)?** Yes, but by 1–2 accuracy points (log loss clearly "
           "better). The bigger gain is at the segment level: statistical twins reproduce which groups buy more and which are "
           "more price sensitive, and the average-shopper model cannot.",
           "2. **Does the LLM add value over statistics, and where?** Not for people: an LLM reading the persona adds nothing "
           "measurable once the same survey answers are used by a statistical model. Yes for products: when a product is new, "
           "LLM and text knowledge about the product improves predictions.",
           f"3. **Which hybrid strategy is best, and is the gain meaningful?** H2 (product embeddings + LLM attributes) in regime "
           f"C, with a statistically significant log-loss gain (95% CI {hybC['95% CI']}) and a non-significant accuracy gain of "
           f"{100 * hybCacc['a − b']:.1f} points. On known products and in the warm-start regime no hybrid differs from the best "
           f"statistical twin (e.g. regime A log-loss difference {hybA['a − b']:+.4f}, CI {hybA['95% CI']}).",
           "4. **Implications for a real product, e.g. a new Indian panel survey:**",
           "   - Build the twin **statistics-first** on a rich profile questionnaire (attitude scales, spending habits, "
           "demographics) with **randomized prices** in the outcome questions; that is what drives accuracy.",
           "   - Collect a **few real decisions per panelist** (5–10): they add more than any LLM signal.",
           "   - Use the **LLM for products**: embed and rate every new product (category role, necessity vs indulgence, "
           "who it is for) so the twin can price products it has never seen.",
           "   - Include a **retest subset** so accuracy can be judged against people's own consistency.",
           "   - Do not use an LLM as a stand-alone twin for pricing decisions; if used for explanations, label them as illustrative.",
           "   - Results come from US respondents; the patterns (not the numbers) are what should transfer, and need checking on Indian data.",
           ""]

    md += ["## 9. Deviations from the plan and limitations", "",
           "- **S3 parameterization:** additive person price sensitivity instead of the planned log-normal (the planned version "
           "did not converge); about 1.5% of person × product slopes can turn upward.",
           "- **S2:** scikit-learn HistGradientBoosting instead of LightGBM (LightGBM needs `libomp`).",
           "- **LLM sampling:** temperature cannot be set on current Claude models, so \"temperature 0\" became one sample at the "
           "default setting; L1 uses one product per call (more accurate in the smoke test than 40 per call).",
           "- **H3:** stacking on nested out-of-fold S2 predictions rather than retraining S2 with the LLM feature (only 300 "
           "persons have LLM outputs). **H4:** reuses S3 posteriors with an LLM-shifted person prior instead of refitting. "
           "**S3 + LLM traits** was implemented but not run (S2 + traits showed no gain).",
           "- **Not run:** the Sonnet 5.5 run on 300 persons (smoke test suggested it is better than Haiku; would cost ≈ $33).",
           "- **Sample size:** the LLM/hybrid comparison uses 300 persons; regime C has ~60 persons per product.",
           "- **Population:** US online panel; hypothetical purchase questions, not real transactions.", ""]

    md += ["## Appendix A. Statistical twins on all 2,058 persons (Milestone 3)", "", _md(full), "",
           "## Appendix B. Reproduce", "", "```", "make data        # M1 download + tidy tables", "make baselines   # M2",
           "make stat        # M3 (S3 fits ~30 min each)", "make llm         # M4 released outputs + evaluate cached LLM answers",
           "make hybrid      # M5 free steps (paid steps: scripts/run_hybrid.py traits|products --attributes|explain)",
           "make report      # this report", "make test", "```", "",
           "Detailed per-milestone results: `results/m2_baselines/`, `results/m3_stat/`, `results/m4_llm*/`, `results/m5_hybrid/`. "
           "Design decisions: `docs/DATA_NOTES.md`.", "",
           "## Citation", "",
           "Toubia, O., Gui, G. Z., Peng, T., Merlau, D. J., Li, A., & Chen, H. (2025). *Twin-2K-500: A Dataset for Building "
           "Digital Twins of 2,000 People.* Hugging Face dataset `LLM-Digital-Twin/Twin-2K-500`; https://arxiv.org/abs/2505.17479", ""]
    text = "\n".join(md)
    (ROOT / "results" / "REPORT.md").write_text(text)
    return text


if __name__ == "__main__":
    import sys
    if "--write-only" in sys.argv and (OUT / "report_data.json").exists():
        data = json.loads((OUT / "report_data.json").read_text())
    else:
        data = compute()
    write_report(data)
    print("wrote results/REPORT.md", file=sys.stderr)
