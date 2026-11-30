"""Statistical twins: determinism, leakage guards and S3 prediction maths (no sampling)."""
import numpy as np
import pandas as pd
import pytest

from twin.eval.regimes import load_eval_frame, regime_a, regime_b
from twin.features.person import S3_FEATURES, build_person_features
from twin.models.bayes import S3Bayes
from twin.models.common import inner_person_split, train_signature
from twin.models.knn import S1KNN


@pytest.fixture(scope="module")
def frame(cfg, processed):
    return load_eval_frame(cfg.processed_dir)


@pytest.fixture(scope="module")
def feats(cfg, processed):
    return build_person_features(cfg.processed_dir)


def test_person_features_have_no_pricing_columns(feats):
    assert not [c for c in feats.columns if "price" in c or "bought" in c or c.startswith("QID9_")]
    assert len(feats) == 2058 and feats.notna().all().all()


def test_inner_split_is_by_person(frame):
    tr, va = inner_person_split(frame, 0.2, 0)
    assert not set(tr.pid) & set(va.pid)
    assert (va.groupby("pid").size() == 40).all()


def test_train_signature_distinguishes_folds(frame):
    a, b = list(regime_a(frame, 5))[:2]
    assert train_signature(a.train) != train_signature(b.train)
    assert train_signature(a.train) == train_signature(a.train.sample(frac=1, random_state=0))


def test_s1_deterministic_and_uses_only_train(frame, feats):
    s = next(regime_a(frame, 5))
    small_train = s.train[s.train.pid.isin(s.train.pid.unique()[:400])]
    test = s.test[s.test.pid.isin(s.test.pid.unique()[:30])]
    p1 = S1KNN(feats, seed=1).fit(small_train).predict(test)
    p2 = S1KNN(feats, seed=1).fit(small_train).predict(test)
    assert np.array_equal(p1, p2)
    m = S1KNN(feats, seed=1).fit(small_train)
    assert not set(m._state["index"].pids) & set(test.pid)


def _fake_posterior(products, S=50, D=len(S3_FEATURES)):
    rng = np.random.default_rng(0)
    J = len(products)
    return {
        "products": np.array(products), "a": rng.normal(0, 0.5, (S, J)), "beta": rng.normal(1.5, 0.2, (S, J)),
        "mu_a": rng.normal(0, 0.1, S), "c_ref": rng.normal(0, 0.1, S), "sigma_a": np.full(S, 0.5),
        "mu_beta": np.full(S, 1.5), "c_refb": np.zeros(S), "sigma_beta": np.full(S, 0.2),
        "c_free": np.full(S, 0.5), "G_u": np.zeros((S, D)), "G_b": np.zeros((S, D)),
        "sigma_u": np.full(S, 1.0), "sigma_b": np.full(S, 0.5),
        "z_mean": np.zeros(D), "z_sd": np.ones(D), "lr_mean": 1.5, "lr_sd": 0.8, "diagnostics": {},
    }


def test_s3_warm_update_moves_towards_revealed_choices(frame, feats, tmp_path):
    s = next(regime_b(frame, 5, ks=(20,), seed=0))
    m = S3Bayes(feats, tmp_path, n_particles=8)
    m.post = _fake_posterior(sorted(frame.product_id.unique()))
    pid_ = s.test.pid.iloc[0]
    test = s.test[s.test.pid == pid_]
    rev = s.revealed[s.revealed.pid == pid_]
    cold = m.predict(test)
    buyer = m.predict(test, rev.assign(y=1))
    nonbuyer = m.predict(test, rev.assign(y=0))
    assert buyer.mean() > cold.mean() > nonbuyer.mean()
    assert np.all((cold > 0) & (cold < 1))


def test_s3_new_product_uses_hierarchy(frame, feats, tmp_path):
    m = S3Bayes(feats, tmp_path, n_particles=2)
    known = sorted(frame.product_id.unique())[:-1]
    m.post = _fake_posterior(known)
    rows = frame[frame.product_id == sorted(frame.product_id.unique())[-1]].head(50)
    p = m.predict(rows)
    assert np.isfinite(p).all() and 0 < p.mean() < 1
    # higher relative price -> lower predicted purchase probability on average
    lo, hi = rows.assign(price_ratio=0.2), rows.assign(price_ratio=2.0)
    assert m.predict(lo).mean() > m.predict(hi).mean()


def test_s3_cache_roundtrip(tmp_path, frame):
    post = _fake_posterior(sorted(frame.product_id.unique()))
    post["diagnostics"] = {"method": "nuts", "x": 1}
    S3Bayes._save(tmp_path / "p.npz", post)
    back = S3Bayes._load(tmp_path / "p.npz")
    assert back["diagnostics"] == {"method": "nuts", "x": 1}
    assert np.allclose(back["a"], post["a"]) and back["lr_mean"] == pytest.approx(1.5)
