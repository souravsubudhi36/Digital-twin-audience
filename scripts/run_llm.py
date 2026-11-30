"""Milestone 4: LLM twins.

    python scripts/run_llm.py released                       # free: evaluate the dataset's released LLM outputs
    python scripts/run_llm.py estimate --stage smoke         # cost estimate only, no API calls
    python scripts/run_llm.py smoke                          # 20 smoke persons, all prompt variants
    python scripts/run_llm.py full --model haiku --variants L1 L1_sampled L2 [--yes]

`full` runs on the stratified 300-person sample. It prints a cost estimate first and
refuses to start if the estimate exceeds `max_usd_without_asking` unless --yes is given.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
import warnings

import numpy as np
import pandas as pd

from twin.config import ROOT, load_data_config, load_yaml
from twin.data.splits import llm_sample
from twin.eval.regimes import load_eval_frame
from twin.eval.runner import KEEP, evaluate, paired, results_table, write_json
from twin.llm.client import CachedLLM, request_key, usage_cost
from twin.llm.parse import parse_decisions, parse_single
from twin.llm.prompts import batch_request, demographics_text, single_request
from twin.llm.released import list_specs, read_formatted_pricing
from twin.report.plots import plot_demand_curves, plot_reliability, plot_spread

warnings.filterwarnings("ignore")
ITEM_COLS = ["slot", "product_id", "category", "product_name", "price"]  # the only columns a prompt may see
RETRY_OFFSET = 1000


# ------------------------------------------------------------------ inputs
def load_inputs(cfg):
    dcfg = load_data_config(cfg["data_config"])
    pdir = dcfg.processed_dir
    df = load_eval_frame(pdir)
    products = pd.read_parquet(pdir / "products.parquet")
    persona = pd.read_parquet(pdir / "persona_text.parquet").set_index("pid").persona_text
    persons = pd.read_parquet(pdir / "persons.parquet").set_index("pid")
    folds = pd.read_parquet(pdir / "person_folds.parquet")
    return dcfg, df, products, persona, persons, folds


def sample_pids(cfg, persons, folds) -> tuple[list[int], list[int]]:
    smoke = sorted(folds.pid[folds.smoke].astype(int))
    full = llm_sample(persons.reset_index(), folds, smoke, cfg["sample_per_fold"], cfg["seed"])
    assert set(smoke) <= set(full)
    return smoke, full


# ------------------------------------------------------------------ jobs
def person_jobs(cfg, model_key, variant, pid, items, persona, persons) -> list[dict]:
    """All requests for one person and one variant. Each job: request, sample, tag, meta."""
    v = cfg["variants"][variant]
    model = cfg["models"][model_key]
    text = persona[pid] if v["persona"] == "full" else demographics_text(persons.loc[pid])
    kind = "full" if v["persona"] == "full" else "demographics"
    items = items[ITEM_COLS]
    jobs = []
    if v["mode"] == "batch":
        req, ids = batch_request(model, text, kind, items, v["phrasing"], v["order"], cfg["effort"], cfg["max_tokens"]["batch"])
        for s in range(v["samples"]):
            jobs.append({"request": req, "sample": s, "tag": f"{variant}|{model_key}",
                         "meta": {"pid": pid, "variant": variant, "model": model_key, "mode": "batch", "ids": ids}})
    else:
        for row in items.sort_values("slot").itertuples():
            req = single_request(model, text, kind, row, v["phrasing"], cfg["effort"], cfg["max_tokens"]["single"])
            for s in range(v["samples"]):
                jobs.append({"request": req, "sample": s, "tag": f"{variant}|{model_key}",
                             "meta": {"pid": pid, "variant": variant, "model": model_key, "mode": "single",
                                      "product_id": row.product_id}})
    return jobs


def plan_jobs(cfg, plan: dict[str, list[str]], pids, df, products, persona, persons) -> list[list[dict]]:
    """plan: model_key -> variants. Returns jobs grouped per person (one group runs sequentially
    first-call-first so later calls read the cached persona prefix)."""
    rows = df.merge(products[["product_id", "category", "product_name"]], on="product_id")
    groups = []
    for pid in pids:
        items = rows[rows.pid == pid]
        g = []
        for model_key, variants in plan.items():
            for variant in variants:
                g += person_jobs(cfg, model_key, variant, pid, items, persona, persons)
        groups.append(g)
    return groups


def dedupe(groups):
    """L1 and L1_sampled share sample 0; send each distinct (request, sample) once."""
    seen, out = set(), []
    for g in groups:
        gg = []
        for j in g:
            k = request_key(j["request"], j["sample"])
            if k not in seen:
                seen.add(k)
                gg.append(j)
        out.append(gg)
    return out


# ------------------------------------------------------------------ cost
def estimate(llm: CachedLLM, groups, cfg) -> dict:
    """Expected dollars for the calls that are not cached yet. Uses observed mean cost per
    (tag, call kind) from the ledger when available, else a token heuristic."""
    ledger = []  # observed costs from every M4 ledger (smoke + full runs)
    for f in sorted((ROOT / "results").glob(f"{cfg['experiment']}*/cost_ledger.jsonl")):
        ledger += [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    obs = pd.DataFrame([r for r in ledger if not r.get("error") and r.get("cost", 0) > 0])
    todo = [j for g in dedupe(groups) for j in g if llm.cached(j["request"], j["sample"]) is None]
    total, by_tag, warm = 0.0, {}, set()
    for j in todo:
        model = j["request"]["model"]
        first = (j["meta"]["pid"], model) not in warm  # first call per person and model writes the cache
        warm.add((j["meta"]["pid"], model))
        c = None
        if not obs.empty:
            m = obs[(obs.tag == j["tag"])]
            if len(m) >= 5:
                c = float(m.cost.mean())
        if c is None:  # heuristic: ~2.5 chars per token (measured: 95k-char persona = 38k tokens); persona prefix written once per person, then read
            msg = j["request"]["messages"][0]["content"]
            prefix_tok = len(msg[0]["text"]) / 2.5
            task_tok = (len(msg[1]["text"]) + len(j["request"]["system"])) / 2.5
            out_tok = 3000 if j["meta"]["mode"] == "batch" else 150
            usage = {"input_tokens": task_tok, "output_tokens": out_tok,
                     ("cache_creation_input_tokens" if first else "cache_read_input_tokens"): prefix_tok}
            c = usage_cost(usage, cfg["prices"][model])
        total += c
        by_tag[j["tag"]] = by_tag.get(j["tag"], 0.0) + c
    return {"calls_to_make": len(todo), "usd": round(total, 2), "by_tag": {k: round(v, 3) for k, v in by_tag.items()}}


# ------------------------------------------------------------------ running
async def _run_group(llm, group):
    if not group:
        return []
    first = await llm.acall(group[0]["request"], group[0]["sample"], group[0]["tag"])
    rest = await llm.amap([(j["request"], j["sample"], j["tag"]) for j in group[1:]])
    return [first, *rest]


async def _run_all(llm, groups, persons_at_once: int = 4):
    """Only a few persons are in flight at once, so each person's calls run close together and
    keep reading the cached persona prefix (the prompt cache expires after 5 idle minutes; with
    every person in flight at once, calls for one person spread over the whole run and the
    prefix was re-written many times)."""
    gate = asyncio.Semaphore(persons_at_once)

    async def one(g):
        async with gate:
            return await _run_group(llm, g)

    return await asyncio.gather(*(one(g) for g in groups))


def parse_job(job, rec) -> tuple[list[dict], list[str]]:
    m = job["meta"]
    base = {"pid": m["pid"], "variant": m["variant"], "model": m["model"], "sample": job["sample"] % RETRY_OFFSET}
    if rec.get("error"):
        return [], [rec["error"]]
    if m["mode"] == "batch":
        dec, errs = parse_decisions(rec["text"], list(m["ids"]))
        return [base | {"product_id": m["ids"][i]} | d for i, d in dec.items()], errs
    d, err = parse_single(rec["text"])
    return ([base | {"product_id": m["product_id"]} | d] if d else []), ([err] if err else [])


def run(llm, groups) -> tuple[pd.DataFrame, dict]:
    groups = dedupe(groups)
    t0 = time.time()
    results = asyncio.run(_run_all(llm, groups))
    rows, failed, problems = [], [], []
    for g, recs in zip(groups, results):
        for job, rec in zip(g, recs):
            r, errs = parse_job(job, rec)
            rows += r
            if errs:
                problems.append({"tag": job["tag"], "pid": job["meta"]["pid"], "errors": errs[:5]})
                failed.append(job)
    n_retry = len(failed)
    if failed:  # one retry with a fresh cache key; whatever still fails is reported
        retry = [[{**j, "sample": j["sample"] + RETRY_OFFSET}] for j in failed]
        rec2 = asyncio.run(_run_all(llm, retry))
        got = {(r["pid"], r["variant"], r["model"], r["sample"], r["product_id"]) for r in rows}
        for g, recs in zip(retry, rec2):
            r, _ = parse_job(g[0], recs[0])
            rows += [x for x in r if (x["pid"], x["variant"], x["model"], x["sample"], x["product_id"]) not in got]
    long = pd.DataFrame(rows)
    info = {"seconds": round(time.time() - t0, 1), "jobs": sum(len(g) for g in groups), "jobs_with_problems": n_retry,
            "problems_sample": problems[:20], **llm.stats}
    return long, info


# ------------------------------------------------------------------ predictions
def to_predictions(long: pd.DataFrame, df: pd.DataFrame, pids, fill: float = 0.5) -> tuple[pd.DataFrame, dict]:
    """Long LLM answers -> evaluation frame (regimes A and C). Missing answers are filled with
    `fill` and counted."""
    base = df[df.pid.isin(pids)][KEEP]
    preds, missing = [], {}
    for (variant, model), g in long.groupby(["variant", "model"]):
        n_s = g["sample"].nunique()
        agg = g.groupby(["pid", "product_id"]).agg(p_prob=("probability", "mean"), p_share=("buy", "mean"),
                                                   n=("buy", "size")).reset_index()
        versions = {f"{variant}_{model}": "p_prob"} if n_s == 1 else {
            f"{variant}_{model}": "p_share", f"{variant}_meanprob_{model}": "p_prob"}
        for name, col in versions.items():
            m = base.merge(agg[["pid", "product_id", col]], on=["pid", "product_id"], how="left")
            missing[name] = int(m[col].isna().sum())
            m["p"] = m[col].fillna(fill)
            preds.append(m.drop(columns=col).assign(model=name))
    p = pd.concat(preds, ignore_index=True)
    return with_regimes(p), missing


def with_regimes(p: pd.DataFrame) -> pd.DataFrame:
    a = p.assign(regime="A", fold=p.person_fold, k=0)
    c = p[p.product_fold == p.person_fold].assign(regime="C", fold=lambda d: d.person_fold, k=0)
    return pd.concat([a, c], ignore_index=True)


def released_predictions(dcfg, df) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Released LLM answers (hard yes/no). For log loss etc. each spec's answer is mapped to
    P(buy | answer) estimated on the *other* person folds (out-of-fold calibration)."""
    preds, summary = [], []
    short = {}
    for spec, path in list_specs(dcfg.raw_dir).items():
        if spec.startswith("Text Persona - GPT4.1-mini"):
            continue  # identical to the main release file (checked: same answers)
        a = read_formatted_pricing(path)
        m = df.merge(a, on=["pid", "slot"], how="left")
        name = "R: " + spec
        short[spec] = name
        cal = np.full(len(m), np.nan)
        for f in sorted(m.person_fold.unique()):
            tr, te = m[(m.person_fold != f) & m.answer.notna()], (m.person_fold == f) & m.answer.notna()
            rate = tr.groupby("answer").y.mean()
            cal[te.to_numpy()] = m.loc[te, "answer"].map(rate).to_numpy()
        m["p"] = cal
        ok = m.answer.notna()
        summary.append({"spec": spec, "persons answered": int(m[ok].pid.nunique()), "rows": int(ok.sum()),
                        "missing share": round(1 - ok.mean(), 3),
                        "raw acc vs wave 1-3": round(float((m.answer == m.y)[ok].mean()), 4),
                        "raw acc vs wave 4": round(float((m.answer == m.y_retest)[ok].mean()), 4),
                        "LLM buy rate": round(float(m.answer[ok].mean()), 3), "human buy rate": round(float(m.y[ok].mean()), 3),
                        "P(buy|LLM yes)": round(float(m[ok & (m.answer == 1)].y.mean()), 3),
                        "P(buy|LLM no)": round(float(m[ok & (m.answer == 0)].y.mean()), 3)})
        preds.append(m[ok][KEEP + ["p"]].assign(model=name))
    return pd.concat(preds, ignore_index=True), pd.DataFrame(summary)


def stat_predictions(cfg, pids) -> pd.DataFrame:
    p = pd.read_parquet(ROOT / cfg["stat_predictions"])
    return p[p.regime.isin(["A", "C"]) & p.pid.isin(pids)]


# ------------------------------------------------------------------ reporting
def variance_table(long: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Prompt sensitivity on the smoke sample: per variant accuracy of the binary decision,
    and agreement with the reference variant L1."""
    s0 = long[long["sample"] == 0]
    w = s0.pivot_table(index=["pid", "product_id"], columns=["model", "variant"], values="buy", aggfunc="first")
    wp = s0.pivot_table(index=["pid", "product_id"], columns=["model", "variant"], values="probability", aggfunc="first")
    y = df.set_index(["pid", "product_id"]).y.reindex(w.index)
    rows = []
    for col in w.columns:
        ref = (col[0], "L1")
        ok = w[col].notna()
        r = {"model": col[0], "variant": col[1], "items answered": int(ok.sum()),
             "decision accuracy": round(float((w[col][ok] == y[ok]).mean()), 3),
             "LLM buy rate": round(float(w[col][ok].mean()), 3), "human buy rate": round(float(y[ok].mean()), 3),
             "mean stated prob": round(float(wp[col][ok].mean()), 3)}
        if ref in w.columns and col != ref:
            both = ok & w[ref].notna()
            r["agreement with L1"] = round(float((w[col][both] == w[ref][both]).mean()), 3)
            r["mean |Δp| vs L1"] = round(float((wp[col][both] - wp[ref][both]).abs().mean()), 3)
        rows.append(r)
    return pd.DataFrame(rows)


def sampled_stability(long: pd.DataFrame) -> dict:
    g = long[long.variant.isin(["L1_sampled", "L1_single_sampled"])]
    if g.empty:
        return {}
    by = g.groupby(["model", "pid", "product_id"]).buy.agg(["mean", "size"])
    by = by[by["size"] > 1]
    return {"items": int(len(by)), "share of items with all samples agreeing": round(float(((by["mean"] == 0) | (by["mean"] == 1)).mean()), 3)}


def cost_summary(llm: CachedLLM) -> pd.DataFrame:
    if not llm.ledger.exists():
        return pd.DataFrame()
    led = pd.DataFrame([json.loads(x) for x in llm.ledger.read_text().splitlines() if x.strip()])
    u = pd.json_normalize(led.usage).fillna(0)
    led = pd.concat([led.drop(columns="usage"), u], axis=1)
    led["is_error"] = led["error"].notna() if "error" in led else False
    for c in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens"):
        led[c] = led.get(c, 0)
    return led.groupby("tag").agg(calls=("cost", "size"), errors=("is_error", "sum"),
                                  usd=("cost", "sum"), input_tokens=("input_tokens", "sum"),
                                  cache_write=("cache_creation_input_tokens", "sum"),
                                  cache_read=("cache_read_input_tokens", "sum"), output_tokens=("output_tokens", "sum")
                                  ).reset_index().round(4)


def write_report(out, title, cfg, pred, extra_md: list[str], n_boot, dcfg, comps_spec, plots=True):
    res = evaluate(pred, dcfg.processed_dir, n_boot, cfg["seed"])
    comps = [paired(pred, reg, a, b, m, n_boot, cfg["seed"]) for reg, a, b in comps_spec for m in ("log_loss", "accuracy")
             if {a, b} <= set(pred[pred.regime == reg].model)]
    table = results_table(res)
    agg = []
    for regime, models in res.items():
        for model, r in models.items():
            d, s = r["demand"], r["spread"]
            agg.append({"regime": regime, "model": model, "mean pred / obs": f"{r['mean_pred']:.3f} / {r['mean_obs']:.3f}",
                        "demand MAE": round(d["demand_mae"], 3), "slope corr": round(d["slope_correlation"], 2),
                        "curves rising": d["n_products_curve_rises"],
                        "free pred / obs": f"{d['free_predicted']:.2f} / {d['free_observed']:.2f}",
                        "person-rate SD pred / obs": f"{s['pred_sd']:.3f} / {s['obs_sd']:.3f}",
                        "person-rate corr": round(s["person_rate_corr"], 2)})
    write_json(out / "metrics.json", {"metrics": res, "paired": comps})
    table.to_csv(out / "results_table.csv", index=False)
    md = [f"# {title}", "", f"Bootstrap: {n_boot} person resamples, 95% CIs.", "",
          "## Individual-level metrics", "", table.to_markdown(index=False), "",
          "## Aggregate checks", "", pd.DataFrame(agg).to_markdown(index=False), ""]
    if comps:
        md += ["## Paired comparisons (a − b; negative log-loss diff = a better)", "",
               pd.DataFrame(comps).round(4).to_markdown(index=False), ""]
    md += extra_md
    (out / "results.md").write_text("\n".join(md))
    print("\n".join(md))
    return res


# ------------------------------------------------------------------ stages
def make_llm(cfg, out):
    return CachedLLM(ROOT / cfg["cache_dir"], cfg["prices"], out / "cost_ledger.jsonl", cfg["max_concurrency"])


def stage_released(cfg, a):
    dcfg, df, *_ = load_inputs(cfg)
    out = ROOT / "results" / f"{cfg['experiment']}_released"
    out.mkdir(parents=True, exist_ok=True)
    pred, summary = released_predictions(dcfg, df)
    pred = pred.assign(regime="A", fold=pred.person_fold, k=0)
    pred.to_parquet(out / "predictions.parquet", index=False)
    summary.to_csv(out / "released_summary.csv", index=False)
    extra = ["## Released outputs: raw yes/no answers", "",
             "`raw acc` compares the released yes/no answer with the human answer. The table above uses an "
             "out-of-fold calibrated probability P(buy | LLM answer) so that log loss is defined.", "",
             summary.to_markdown(index=False), ""]
    write_report(out, "Released LLM simulation outputs (Twin-2K-500), regime A, all persons", cfg, pred, extra,
                 a.n_boot or 200, dcfg, [])


def stage_estimate(cfg, a):
    dcfg, df, products, persona, persons, folds = load_inputs(cfg)
    smoke, full = sample_pids(cfg, persons, folds)
    out = ROOT / "results" / cfg["experiment"]
    llm = make_llm(cfg, out)
    plan = cfg["smoke"] if a.stage == "smoke" else {a.model: a.variants}
    pids = smoke if a.stage == "smoke" else full
    est = estimate(llm, plan_jobs(cfg, plan, pids, df, products, persona, persons), cfg)
    print(json.dumps({"persons": len(pids), **est}, indent=2))


def stage_smoke(cfg, a):
    dcfg, df, products, persona, persons, folds = load_inputs(cfg)
    smoke, _ = sample_pids(cfg, persons, folds)
    out = ROOT / "results" / f"{cfg['experiment']}_smoke"
    out.mkdir(parents=True, exist_ok=True)
    llm = make_llm(cfg, out)
    groups = plan_jobs(cfg, cfg["smoke"], smoke, df, products, persona, persons)
    est = estimate(llm, groups, cfg)
    print(f"Smoke run on {len(smoke)} persons: {est}")
    if est["usd"] > cfg["max_usd_without_asking"] and not a.yes:
        raise SystemExit(f"Estimated ${est['usd']} exceeds the ${cfg['max_usd_without_asking']} limit; rerun with --yes after approval.")
    long, info = run(llm, groups)
    long.to_parquet(out / "llm_answers.parquet", index=False)
    pred, missing = to_predictions(long, df, smoke)
    pred = pd.concat([pred, stat_predictions(cfg, smoke)], ignore_index=True)
    pred.to_parquet(out / "predictions.parquet", index=False)
    var, stab, cost = variance_table(long, df), sampled_stability(long), cost_summary(llm)
    write_json(out / "run_info.json", {"estimate": est, "run": info, "missing_filled": missing, "sampled": stab})
    write_json(out / "config.json", cfg)
    extra = ["## Prompt sensitivity (sample 0 of each variant)", "", var.to_markdown(index=False), "",
             f"L1_sampled stability: {stab}", "", f"Missing answers filled with 0.5: {missing}", "",
             "## Cost (live calls this experiment)", "", cost.to_markdown(index=False) if not cost.empty else "none", "",
             f"Run info: {json.dumps({k: v for k, v in info.items() if k != 'problems_sample'})}", "",
             f"Problems (first 20): {info['problems_sample']}", ""]
    comps = [("A", "L1_haiku", "B2s_product_price_slopes"), ("A", "L1_haiku", "S3_bayes"),
             ("A", "L1_haiku", "L1_single_haiku"), ("A", "L1_haiku", "L2_haiku"), ("A", "L1_sonnet", "L1_haiku")]
    write_report(out, f"{cfg['experiment']} smoke ({len(smoke)} persons)", cfg, pred, extra, 200, dcfg, comps)


def stage_full(cfg, a):
    dcfg, df, products, persona, persons, folds = load_inputs(cfg)
    _, full = sample_pids(cfg, persons, folds)
    out = ROOT / "results" / cfg["experiment"]
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"pid": full}).to_csv(out / "sample_pids.csv", index=False)
    llm = make_llm(cfg, out)
    groups = plan_jobs(cfg, {a.model: a.variants}, full, df, products, persona, persons)
    est = estimate(llm, groups, cfg)
    print(f"Planned run: {len(full)} persons, model {a.model}, variants {a.variants}: {est}")
    if est["usd"] > cfg["max_usd_without_asking"] and not a.yes:
        raise SystemExit(f"Estimated ${est['usd']} exceeds the ${cfg['max_usd_without_asking']} limit; rerun with --yes after approval.")
    if a.dry_run:
        return
    long, info = run(llm, groups)
    tag = f"{a.model}_" + "_".join(a.variants)
    long.to_parquet(out / f"llm_answers_{tag}.parquet", index=False)
    write_json(out / f"run_info_{tag}.json", {"estimate": est, "run": info})


def stage_evaluate(cfg, a):
    """Evaluate every LLM answer file in results/m4_llm against the statistical twins on the same persons."""
    dcfg, df, products, persona, persons, folds = load_inputs(cfg)
    _, full = sample_pids(cfg, persons, folds)
    out = ROOT / "results" / cfg["experiment"]
    files = sorted(out.glob("llm_answers_*.parquet"))
    long = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).drop_duplicates(
        ["pid", "product_id", "variant", "model", "sample"])
    long.to_parquet(out / "llm_answers_all.parquet", index=False)
    pred, missing = to_predictions(long, df, full)
    rel = pd.read_parquet(ROOT / "results" / f"{cfg['experiment']}_released" / "predictions.parquet")
    keep = ["R: JSON Persona - GPT4.1", "R: Text Persona (main release) - GPT4.1-mini"]
    rel = with_regimes(rel[rel.model.isin(keep) & rel.pid.isin(full)].drop(columns=["regime", "fold", "k"]))
    pred = pd.concat([pred, stat_predictions(cfg, full), rel], ignore_index=True)
    pred.to_parquet(out / "predictions.parquet", index=False)
    cost = cost_summary(make_llm(cfg, out))
    extra = [f"Persons: {len(full)} (stratified sample, 60 per person fold). Regime C rows = each person's 8 "
             "held-out products of their fold; LLM twins are never trained, so their C predictions are their A "
             "predictions on those rows.", "", f"Missing answers filled with 0.5: {missing}", "",
             f"L1_sampled stability: {sampled_stability(long)}", "",
             "## Cost (live calls)", "", cost.to_markdown(index=False) if not cost.empty else "none", ""]
    models = sorted(pred.model.unique())
    llm_main = next((m for m in ("L1_single_haiku", "L1_haiku") if m in models), None)
    comps = []
    if llm_main:
        for reg in ("A", "C"):
            comps += [(reg, llm_main, "B2s_product_price_slopes"), (reg, llm_main, "S3_bayes"),
                      (reg, llm_main, "S2_gbm")]
        comps += [("A", llm_main, m) for m in models
                  if m != llm_main and (m.startswith(("L2_", "L1_")) or m.startswith("R: "))]
    res = write_report(out, f"{cfg['experiment']}: LLM twins vs statistical twins ({len(full)} persons)", cfg, pred,
                       extra, cfg["n_boot"], dcfg, comps)
    pa = pred[pred.regime == "A"]
    show = [m for m in ["B2s_product_price_slopes", "S3_bayes", llm_main] if m in set(pa.model)]
    plot_demand_curves(pa, show, products, load_yaml("configs/stat.yaml")["plot_products"], out / "demand_curves_A.png")
    plot_reliability(pa, show + [m for m in models if m.startswith("L2_")][:1], out / "reliability_A.png",
                     "Calibration, regime A (300 persons)")
    plot_spread(pa, show, out / "spread_A.png", "Individual buy rates, regime A: observed vs twins")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["released", "estimate", "smoke", "full", "evaluate"])
    ap.add_argument("--config", default="configs/llm.yaml")
    ap.add_argument("--model", default="haiku")
    ap.add_argument("--variants", nargs="+", default=["L1", "L1_sampled", "L2"])
    ap.add_argument("--stage", default="full", choices=["smoke", "full"], help="what `estimate` prices")
    ap.add_argument("--yes", action="store_true", help="confirm a run above the spending limit (after approval)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--n-boot", type=int, default=None)
    a = ap.parse_args()
    cfg = load_yaml(a.config)
    {"released": stage_released, "estimate": stage_estimate, "smoke": stage_smoke, "full": stage_full,
     "evaluate": stage_evaluate}[a.command](cfg, a)


if __name__ == "__main__":
    main()
