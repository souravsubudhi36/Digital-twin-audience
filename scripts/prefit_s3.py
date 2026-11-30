"""Pre-fit S3 posteriors for a subset of folds (fills data/cache/s3) so several fits can
run in parallel processes; `run_stat.py` then loads them from the cache.

    python scripts/prefit_s3.py --jobs A0 A1 C3      # A = person fold (shared by regime B), C = regime C fold
"""
from __future__ import annotations

import argparse
import logging
import time
import warnings

from twin.config import ROOT, load_data_config, load_yaml
from twin.eval.regimes import load_eval_frame, regime_a, regime_c
from twin.features.person import build_person_features
from twin.models.bayes import S3Bayes

warnings.filterwarnings("ignore")
logging.getLogger("pymc").setLevel(logging.ERROR)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stat.yaml")
    ap.add_argument("--jobs", nargs="+", required=True)
    a = ap.parse_args()
    cfg = load_yaml(a.config)
    dcfg = load_data_config(cfg["data_config"])
    df = load_eval_frame(dcfg.processed_dir)
    feats = build_person_features(dcfg.processed_dir)
    c = cfg["s3"]
    s3 = S3Bayes(feats, ROOT / c["cache_dir"], seed=cfg["seed"], draws=c["draws"], tune=c["tune"],
                 chains=c["chains"], method=c["method"], n_particles=c["n_particles"])
    n = cfg["n_person_folds"]
    splits = {f"A{s.fold}": s for s in regime_a(df, n)} | {f"C{s.fold}": s for s in regime_c(df, n)}
    for job in a.jobs:
        t0 = time.time()
        s3.fit(splits[job].train)
        d = s3.post["diagnostics"]
        print(f"{job}: {time.time() - t0:.0f}s  rhat={d.get('max_rhat_global')} ess={d.get('min_ess_bulk_global')} "
              f"div={d.get('divergences')}", flush=True)


if __name__ == "__main__":
    main()
