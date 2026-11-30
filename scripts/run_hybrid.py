"""Milestone 5: hybrid twins H1-H6, evaluated on the same 300 persons as the LLM twins.

    python scripts/run_hybrid.py products [--attributes]   # H2 product embeddings (free) [+ LLM attributes, ~$0.02]
    python scripts/run_hybrid.py traits --smoke            # H1 trait extraction on the 20 smoke persons (live calls)
    python scripts/run_hybrid.py traits --estimate         # cost of the full trait run (all persons, Batches API)
    python scripts/run_hybrid.py traits --full [--yes]     # H1 traits for all persons via the Batches API
    python scripts/run_hybrid.py nested                    # nested out-of-fold S2 predictions for H3/H5 (free)
    python scripts/run_hybrid.py evaluate                  # all hybrids vs single approaches on the 300 persons
    python scripts/run_hybrid.py explain                   # H6 explanation examples (live calls)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from twin.config import ROOT, load_data_config, load_yaml
from twin.eval.regimes import load_eval_frame, regime_b
from twin.eval.runner import evaluate, paired, results_table, run_predictions, write_json
from twin.features.llm_traits import TRAITS, parse_traits, trait_frame, trait_request
from twin.features.person import S3_FEATURES, build_person_features
from twin.features.product import attribute_frame, attribute_request, product_embeddings
from twin.llm.client import CachedLLM, usage_cost
from twin.llm.parse import _extract_json
from twin.models.baselines import B2ProductPrice, B2WarmOffset
from twin.models.bayes import S3Bayes
from twin.models.common import WarmOffset
from twin.models.gbm import S2GBM
from twin.models.hybrid import H4LLMPrior, StackHybrid

sys.path.insert(0, str(ROOT / "scripts"))
import run_llm  # noqa: E402  (M4 helpers: sample, predictions, reporting)

warnings.filterwarnings("ignore")
logging.getLogger("pymc").setLevel(logging.ERROR)


# ------------------------------------------------------------------ setup
def setup(cfg):
    dcfg = load_data_config(cfg["data_config"])
    df = load_eval_frame(dcfg.processed_dir)
    feats = build_person_features(dcfg.processed_dir)
    llm_cfg = load_yaml(cfg["llm_config"])
    _, _, products, persona, persons, folds = run_llm.load_inputs(llm_cfg)
    _, sample = run_llm.sample_pids(llm_cfg, persons, folds)
    out = ROOT / "results" / cfg["experiment"]
    out.mkdir(parents=True, exist_ok=True)
    return dcfg, df, feats, llm_cfg, products, persona, persons, folds, sample, out


def make_llm(cfg, llm_cfg, out):
    return CachedLLM(ROOT / llm_cfg["cache_dir"], llm_cfg["prices"], out / "cost_ledger.jsonl", llm_cfg["max_concurrency"])


def llm_series(cfg) -> pd.Series:
    """L1 (M4 main LLM twin) probability per (pid, product_id)."""
    a = pd.read_parquet(ROOT / cfg["llm_answers"])
    a = a[(a.variant == cfg["llm_variant"]) & (a["sample"] == 0)]
    return a.set_index(["pid", "product_id"]).probability.astype(float)


# ------------------------------------------------------------------ H2 products
def stage_products(cfg, a):
    dcfg, df, feats, llm_cfg, products, *_ , out = setup(cfg)
    emb = product_embeddings(products, cfg["h2"]["n_components"], cfg["seed"])
    emb.to_parquet(dcfg.processed_dir / "product_embeddings.parquet")
    print(emb.round(2).head())
    if a.attributes:
        llm = make_llm(cfg, llm_cfg, out)
        model = llm_cfg["models"][cfg["llm_model"]]
        jobs = [(attribute_request(model, r), 0, "product_attributes") for r in products.itertuples()]
        recs = asyncio.run(llm.amap(jobs))
        parsed = {}
        for r, rec in zip(products.itertuples(), recs):
            if rec.get("error"):
                print("error", r.product_id, rec["error"])
                continue
            parsed[r.product_id] = _extract_json(rec["text"])
        attrs = attribute_frame(parsed)
        attrs.to_parquet(dcfg.processed_dir / "product_attributes.parquet")
        print(attrs.round(2).to_string())
        print("cost so far:", llm.stats)


def product_features(dcfg, with_attributes: bool) -> pd.DataFrame:
    pf = pd.read_parquet(dcfg.processed_dir / "product_embeddings.parquet")
    p = dcfg.processed_dir / "product_attributes.parquet"
    if with_attributes and p.exists():
        at = pd.read_parquet(p)
        pf = pf.join((at - at.mean()) / at.std())
    return pf


# ------------------------------------------------------------------ H1 traits
def trait_jobs(cfg, llm_cfg, persona, pids):
    model = llm_cfg["models"][cfg["llm_model"]]
    return [(trait_request(model, persona[p], llm_cfg["effort"]), 0, "h1_traits") for p in pids]


def stage_traits(cfg, a):
    dcfg, df, feats, llm_cfg, products, persona, persons, folds, sample, out = setup(cfg)
    llm = make_llm(cfg, llm_cfg, out)
    all_pids = sorted(persona.index.astype(int))
    smoke = sorted(folds.pid[folds.smoke].astype(int))
    if a.smoke:
        recs = asyncio.run(llm.amap(trait_jobs(cfg, llm_cfg, persona, smoke)))
        parsed = {p: parse_traits(r.get("text", "")) for p, r in zip(smoke, recs)}
        bad = {p: e for p, (d, e) in parsed.items() if e}
        tf = trait_frame({p: d for p, (d, e) in parsed.items() if d and not e})
        print(tf.describe().round(2).to_string())
        print("problems:", bad, "\nstats:", llm.stats)
        ex = {p: {k: d[k] for k in list(d)[:6]} for p, (d, e) in list(parsed.items())[:2]}
        print(json.dumps(ex, indent=1)[:2500])
        return
    jobs = trait_jobs(cfg, llm_cfg, persona, all_pids)
    todo = [j for j in jobs if llm.cached(j[0], j[1]) is None]
    led = [json.loads(x) for x in llm.ledger.read_text().splitlines() if x.strip()] if llm.ledger.exists() else []
    obs = [r["cost"] for r in led if r.get("tag") == "h1_traits" and not r.get("error") and r.get("cost")]
    per_call_live = float(np.mean(obs)) if obs else 0.004
    est = round(0.5 * per_call_live * len(todo) * 1.2, 2)  # Batches API = 50%; +20% margin
    print(f"H1 traits: {len(todo)} persons to score via the Batches API; observed live cost/person "
          f"${per_call_live:.4f} -> estimated ${est} (50% batch discount, +20% margin)")
    if a.estimate:
        return
    if est > llm_cfg["max_usd_without_asking"] and not a.yes:
        raise SystemExit("estimate above the spending limit; rerun with --yes after approval")
    recs = llm.run_batch(jobs)
    parsed = {p: parse_traits(r.get("text", "")) for p, r in zip(all_pids, recs)}
    bad = {p: e for p, (d, e) in parsed.items() if e}
    good = {p: d for p, (d, e) in parsed.items() if d and not e}
    trait_frame(good).to_parquet(dcfg.processed_dir / "llm_traits.parquet")
    pd.DataFrame.from_dict(good, orient="index").to_parquet(out / "llm_traits_with_reasons.parquet")
    write_json(out / "traits_run.json", {"persons": len(all_pids), "parsed": len(good), "problems": bad,
                                         "stats": llm.stats})
    print(f"parsed {len(good)} / {len(all_pids)}; problems {len(bad)}; {llm.stats}")


def feats_with_traits(dcfg, feats):
    p = dcfg.processed_dir / "llm_traits.parquet"
    if not p.exists():
        return None
    tr = pd.read_parquet(p)
    tr = tr.reindex(feats.index)
    tr = tr.fillna(tr.median())  # persons whose trait call failed get the median (counted in traits_run.json)
    return feats.join(tr)


# ------------------------------------------------------------------ nested base predictions (H3/H5)
def stage_nested(cfg, a):
    dcfg, df, feats, llm_cfg, products, persona, persons, folds, sample, out = setup(cfg)
    seed, n, ks = cfg["seed"], cfg["n_person_folds"], cfg["warm_ks"]
    s2 = S2GBM(feats, seed, importance=False)
    s2c = S2GBM(feats, seed, use_product_id=False, importance=False)
    sset = set(sample)
    b_splits = {(s.k, s.fold): s for s in regime_b(df, n, tuple(ks), seed)}
    rows = []
    t0 = time.time()
    for f in range(n):
        for g in range(n):
            if g == f:
                continue
            excl = df.person_fold.isin([f, g])
            train = df[~excl]
            test_g = df[(df.person_fold == g) & df.pid.isin(sset)]
            s2.fit(train)
            rows.append(test_g[["pid", "product_id"]].assign(regime="A", outer_fold=f, p=s2.predict(test_g)))
            for k in ks:
                sp = b_splits[(k, g)]
                te, rv = sp.test[sp.test.pid.isin(sset)], sp.revealed[sp.revealed.pid.isin(sset)]
                w = WarmOffset(s2, s2, k, seed).fit(train)
                rows.append(te[["pid", "product_id"]].assign(regime=f"B_k{k}", outer_fold=f, p=w.predict(te, rv)))
            train_c = df[~excl & ~df.product_fold.isin([f, g])]
            test_c = df[(df.person_fold == g) & (df.product_fold == g) & df.pid.isin(sset)]
            s2c.fit(train_c)
            rows.append(test_c[["pid", "product_id"]].assign(regime="C", outer_fold=f, p=s2c.predict(test_c)))
            print(f"outer {f} inner {g} done ({time.time() - t0:.0f}s)", flush=True)
    nested = pd.concat(rows, ignore_index=True)
    nested.to_parquet(out / "nested_s2.parquet", index=False)
    print(nested.groupby(["regime", "outer_fold"]).size().unstack())


# ------------------------------------------------------------------ evaluation
def make_factory(cfg, dcfg, df, feats, llm, nested):
    seed = cfg["seed"]
    s3c = load_yaml(cfg["stat_config"])["s3"]
    s3kw = dict(seed=seed, draws=s3c["draws"], tune=s3c["tune"], chains=s3c["chains"], method=s3c["method"],
                n_particles=s3c["n_particles"])
    s2 = S2GBM(feats, seed, importance=False)
    s2c = S2GBM(feats, seed, use_product_id=False, importance=False)
    h4 = H4LLMPrior(feats, ROOT / s3c["cache_dir"], llm, df, **s3kw)
    ft = feats_with_traits(dcfg, feats)
    h1 = h1c = h1s3 = None
    if ft is not None:
        h1 = S2GBM(ft, seed, importance=True, name="H1_s2_traits")
        h1c = S2GBM(ft, seed, use_product_id=False, importance=True, name="H1_s2_traits")
        if cfg["h1"]["s3"]:
            h1s3 = S3Bayes(ft, ROOT / s3c["cache_dir"], features=S3_FEATURES + [f"llm_{t}" for t in TRAITS],
                           name="H1_s3_traits", **s3kw)
    pf = product_features(dcfg, with_attributes=True)
    h2 = S2GBM(feats, seed, use_product_id=False, product_feats=pf, importance=True, name="H2_s2_product_feats")
    shared = {"h4": h4, "h1": h1, "h1c": h1c, "h1s3": h1s3, "h2": h2, "stack": []}

    def stack(name, base, regime, kind):
        m = StackHybrid(name, base, nested, llm, df, regime, kind, seed)
        shared["stack"].append(m)
        return m

    def factory(regime, k, _seed):
        r = "A" if regime == "A" else ("C" if regime == "C" else f"B_k{k}")
        if regime == "A":
            base = s2
        elif regime == "B":
            base = WarmOffset(s2, s2, k, seed)
        else:
            base = s2c
        models = [stack("H5_blend", base, r, "logit"), stack("H3_stack", base, r, "gbm"), h4]
        if regime == "A":
            models += [h2] + ([h1] if h1 else []) + ([h1s3] if h1s3 else [])
        elif regime == "B":
            models += ([WarmOffset(h1, h1, k, seed)] if h1 else []) + ([h1s3] if h1s3 else [])
        else:
            models += [h2] + ([h1c] if h1c else []) + ([h1s3] if h1s3 else [])
        return models

    return factory, shared


def stage_evaluate(cfg, a):
    dcfg, df, feats, llm_cfg, products, persona, persons, folds, sample, out = setup(cfg)
    llm = llm_series(cfg)
    nested = pd.read_parquet(out / "nested_s2.parquet")
    factory, shared = make_factory(cfg, dcfg, df, feats, llm, nested)
    t0 = time.time()
    run_cfg = {"n_person_folds": cfg["n_person_folds"], "warm_ks": cfg["warm_ks"], "seed": cfg["seed"],
               "regimes": ["A", "B", "C"]}
    pred, timings = run_predictions(df, run_cfg, factory, set(sample))
    # single approaches on the same persons: statistical twins (M3) and the LLM twin (M4)
    stat = pd.read_parquet(ROOT / cfg["stat_predictions"])
    stat = stat[stat.pid.isin(sample)]
    llm_pred = pd.read_parquet(ROOT / cfg["llm_predictions"])
    llm_pred = llm_pred[llm_pred.model == f"{cfg['llm_variant']}_{cfg['llm_model']}"]
    # LLM twin in regime B: same probabilities, scored on each B split's non-revealed rows
    bl = []
    for k in cfg["warm_ks"]:
        rows = pred[pred.regime == f"B_k{k}"][["pid", "product_id"]].drop_duplicates()
        base = llm_pred[llm_pred.regime == "A"].merge(rows, on=["pid", "product_id"])
        bl.append(base.assign(regime=f"B_k{k}", k=k))
    llm_all = pd.concat([llm_pred] + bl, ignore_index=True)
    pred = pd.concat([pred, stat, llm_all], ignore_index=True)
    pred.to_parquet(out / "predictions.parquet", index=False)

    res = evaluate(pred, dcfg.processed_dir, cfg["n_boot"], cfg["seed"])
    table = results_table(res)
    L = f"{cfg['llm_variant']}_{cfg['llm_model']}"
    singles = {"A": ["S2_gbm", "S3_bayes", L], "C": ["S3_bayes", "S2_gbm", L]}
    hybrids = ["H5_blend", "H3_stack", "H4_llm_prior", "H2_s2_product_feats", "H1_s2_traits", "H1_s2_traits_warm",
               "H1_s3_traits"]
    comps = []
    for reg in ["A", "C"] + [f"B_k{k}" for k in cfg["warm_ks"]]:
        have = set(pred[pred.regime == reg].model)
        best_single = min((m for m in singles.get(reg, ["S3_bayes", "S2_gbm_warm"]) if m in have),
                          key=lambda m: res[reg][m]["log_loss"]["value"])
        for h in hybrids:
            if h in have:
                for metric in ("log_loss", "accuracy"):
                    comps.append(paired(pred, reg, h, best_single, metric, cfg["n_boot"], cfg["seed"]))
    weights = pd.DataFrame([w for m in shared["stack"] for w in m.weights])
    blend_w = weights[weights.get("w_llm").notna()] if "w_llm" in weights else pd.DataFrame()
    h4cal = pd.DataFrame(shared["h4"].calibration).drop_duplicates(subset=["n_train_persons", "r2_u", "r2_b"])
    agg = []
    for regime, models in res.items():
        for model, r in models.items():
            d, s = r["demand"], r["spread"]
            agg.append({"regime": regime, "model": model, "mean pred / obs": f"{r['mean_pred']:.3f} / {r['mean_obs']:.3f}",
                        "demand MAE": round(d["demand_mae"], 3), "curves rising": d["n_products_curve_rises"],
                        "free pred / obs": f"{d['free_predicted']:.2f} / {d['free_observed']:.2f}",
                        "person-rate SD pred / obs": f"{s['pred_sd']:.3f} / {s['obs_sd']:.3f}",
                        "person-rate corr": round(s["person_rate_corr"], 2)})
    imp = {}
    for key in ("h1", "h2"):
        m = shared.get(key)
        if m is not None and m.importances:
            imp[key] = pd.concat(m.importances, axis=1).mean(axis=1).sort_values(ascending=False)
    write_json(out / "metrics.json", {"metrics": res, "paired": comps, "timings_sec": timings,
                                      "blend_weights": weights.to_dict(orient="records"),
                                      "h4_calibration": h4cal.to_dict(orient="records")})
    write_json(out / "config.json", cfg)
    table.to_csv(out / "results_table.csv", index=False)
    md = [f"# {cfg['experiment']}: hybrid twins vs single approaches ({len(sample)} persons)", "",
          f"Bootstrap: {cfg['n_boot']} person resamples. Same 300 persons as Milestone 4. Statistical models "
          "are trained on all training persons; H3/H5 combiners on training persons of the sample only.", "",
          "## Individual-level metrics", "", table.to_markdown(index=False), "",
          "## Aggregate checks", "", pd.DataFrame(agg).to_markdown(index=False), "",
          "## Paired: each hybrid − best single approach in that regime (by log loss)", "",
          pd.DataFrame(comps).round(4).to_markdown(index=False), "",
          "## H5 blend weights (logit scale; per fold)", "",
          (blend_w.groupby("regime")[["w_stat", "w_llm", "intercept"]].agg(["mean", "std"]).round(3).to_markdown()
           if not blend_w.empty else "n/a"), "",
          "## H4 calibration of LLM-implied person effects (per S3 fit)", "", h4cal.to_markdown(index=False), ""]
    for key, s in imp.items():
        md += [f"## {key.upper()} feature importance (log-loss increase, top 15)", "",
               s.head(15).round(5).to_frame("importance").to_markdown(), ""]
    md += [f"Runtime: {time.time() - t0:.0f}s", ""]
    (out / "results.md").write_text("\n".join(md))
    print("\n".join(md))


# ------------------------------------------------------------------ H6 explanations
EXPLAIN_TASK = ("## Task\nA statistical model that has studied thousands of shoppers predicts this person's decision "
                "below. You do not decide; the prediction is given. Write two or three sentences, in the person's own "
                "voice and consistent with their profile, explaining why they would make this decision. Do not "
                "mention models, predictions or probabilities.\n\nProduct category: {category}. Product: {product}. "
                "Price: {price}.\nPredicted decision: {decision} (predicted probability of buying: {p:.0%}).")


def stage_explain(cfg, a):
    from twin.llm.prompts import SYSTEM, _persona_block, price_str
    dcfg, df, feats, llm_cfg, products, persona, persons, folds, sample, out = setup(cfg)
    pred = pd.read_parquet(out / "predictions.parquet")
    p = pred[(pred.regime == "A") & (pred.model == "S2_gbm")].merge(products[["product_id", "category", "product_name"]],
                                                                    on="product_id")
    rng = np.random.default_rng(cfg["seed"])
    pids = rng.choice(sorted(p.pid.unique()), size=cfg["h6"]["n_persons"], replace=False)
    llm = make_llm(cfg, llm_cfg, out)
    model = llm_cfg["models"][cfg["llm_model"]]
    jobs, meta = [], []
    for pid in pids:
        rows = p[p.pid == pid].sample(cfg["h6"]["per_person"], random_state=int(pid))
        for r in rows.itertuples():
            task = EXPLAIN_TASK.format(category=r.category, product=r.product_name, price=price_str(r.price),
                                       decision="would buy" if r.p >= 0.5 else "would not buy", p=r.p)
            req = {"model": model, "max_tokens": 1500, "system": SYSTEM,
                   "messages": [{"role": "user", "content": [_persona_block(persona[pid], "full"),
                                                             {"type": "text", "text": task}]}],
                   "output_config": {"effort": llm_cfg["effort"]}}
            jobs.append((req, 0, "h6_explain"))
            meta.append(r)
    recs = []
    for i in range(0, len(jobs), cfg["h6"]["per_person"]):  # one person at a time (shared cached persona)
        recs += asyncio.run(llm.amap(jobs[i:i + cfg["h6"]["per_person"]]))
    lines = ["# H6: explanation layer (qualitative, not scored)", "",
             "The statistical twin (S2, regime A) makes the prediction; the LLM writes the reason in the person's "
             "voice from their profile. The actual answer is shown for reference only.", ""]
    for r, rec in zip(meta, recs):
        lines += [f"### Person {r.pid} · {r.category}: {r.product_name} at {price_str(r.price)}",
                  f"Prediction: **{'buy' if r.p >= 0.5 else 'not buy'}** (p = {r.p:.2f}) · actual answer: "
                  f"{'bought' if r.y == 1 else 'did not buy'}", "", f"> {rec.get('text', rec.get('error', '')).strip()}", ""]
    lines += [f"LLM cost: ${llm.stats['cost']:.3f} ({llm.stats['calls']} live calls)"]
    (out / "h6_explanations.md").write_text("\n".join(lines))
    print("\n".join(lines[:40]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["products", "traits", "nested", "evaluate", "explain"])
    ap.add_argument("--config", default="configs/hybrid.yaml")
    ap.add_argument("--attributes", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--estimate", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--yes", action="store_true")
    a = ap.parse_args()
    cfg = load_yaml(a.config)
    {"products": stage_products, "traits": stage_traits, "nested": stage_nested, "evaluate": stage_evaluate,
     "explain": stage_explain}[a.command](cfg, a)


if __name__ == "__main__":
    main()
