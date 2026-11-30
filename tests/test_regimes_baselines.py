import numpy as np
import pandas as pd
import pytest

from twin.eval.regimes import load_eval_frame, regime_a, regime_b, regime_c, reveal_mask
from twin.models.baselines import B2ProductPrice, person_offsets


@pytest.fixture(scope="module")
def frame(cfg, processed):
    return load_eval_frame(cfg.processed_dir)


def test_regime_a_disjoint_and_complete(frame):
    seen = set()
    for s in regime_a(frame, 5):
        assert not set(s.train.pid) & set(s.test.pid)
        assert (s.test.groupby("pid").size() == 40).all()
        seen |= set(s.test.pid)
    assert len(seen) == 2058


@pytest.mark.parametrize("k", [5, 10, 20])
def test_reveal_mask_stratified(frame, k):
    sub = frame[frame.pid.isin(frame.pid.unique()[:30])].reset_index(drop=True)
    m = reveal_mask(sub, k, seed=1)
    assert (sub[m].groupby("pid").size() == k).all()
    # stratified by price: exactly one revealed item per price stratum
    for _, g in sub.assign(m=m).sort_values(["pid", "price", "product_id"]).groupby("pid"):
        flags = g.m.to_numpy()
        assert all(chunk.sum() == 1 for chunk in np.array_split(flags, k))
    assert np.array_equal(m, reveal_mask(sub, k, seed=1))


def test_regime_b_revealed_not_in_test(frame):
    s = next(regime_b(frame, 5, ks=(10,), seed=0))
    key = lambda d: set(zip(d.pid, d.product_id))  # noqa: E731
    assert not key(s.test) & key(s.revealed)
    assert len(s.test) + len(s.revealed) == (frame.person_fold == 0).sum()
    assert not set(s.train.pid) & set(s.test.pid)


def test_regime_c_strict(frame):
    for s in regime_c(frame, 5):
        assert not set(s.train.pid) & set(s.test.pid)
        assert not set(s.train.product_id) & set(s.test.product_id)
        assert s.test.product_id.nunique() == 8


def test_b2_falls_back_for_unseen_products(frame):
    s = next(regime_c(frame, 5))
    m = B2ProductPrice().fit(s.train)
    p = m.predict(s.test)
    assert np.isfinite(p).all() and 0 < p.mean() < 1


def test_b2_deterministic(frame):
    s = next(regime_a(frame, 5))
    a = B2ProductPrice(product_slopes=True).fit(s.train).predict(s.test)
    b = B2ProductPrice(product_slopes=True).fit(s.train).predict(s.test)
    assert np.array_equal(a, b)


def test_person_offsets_direction():
    eta = np.zeros(20)
    y = np.array([1] * 10 + [0] * 10, dtype=float)
    pidx = np.array([0] * 10 + [1] * 10)
    d = person_offsets(eta, y, pidx, 2, tau=1.0)
    assert d[0] > 0 > d[1]
    # stronger prior shrinks more
    assert abs(person_offsets(eta, y, pidx, 2, tau=0.1)[0]) < abs(d[0])
