"""Hybrid twins: combiner leakage guard, person-curve fitting, trait parsing, batch path."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from twin.eval.regimes import load_eval_frame
from twin.features.llm_traits import TRAITS, parse_traits, trait_frame
from twin.llm.client import CachedLLM, request_key
from twin.models.baselines import B1PopulationRate
from twin.models.hybrid import StackHybrid, _person_fit


@pytest.fixture(scope="module")
def frame(cfg, processed):
    return load_eval_frame(cfg.processed_dir)


def test_person_fit_recovers_parameters():
    rng = np.random.default_rng(0)
    r = rng.uniform(0, 2, 4000)
    o = rng.normal(0, 0.5, 4000)
    y = (rng.uniform(size=4000) < expit(o + 0.8 - 1.5 * r)).astype(float)
    th = _person_fit(o, r, y, [0, 0], [10, 10], logistic=True)
    assert th == pytest.approx([0.8, 1.5], abs=0.15)
    t = o + 0.3 - 0.7 * r
    assert _person_fit(o, r, t, [0, 0], [100, 100], logistic=False) == pytest.approx([0.3, 0.7], abs=1e-3)


def _nested_and_llm(frame, sample, rng):
    """Fake nested base predictions + LLM, both informative about y."""
    d = frame[frame.pid.isin(sample)]
    nested = []
    for f in range(5):
        tr = d[d.person_fold != f]
        noise = rng.normal(0, 1, len(tr))
        nested.append(tr[["pid", "product_id"]].assign(regime="A", outer_fold=f,
                                                       p=expit(2 * (tr.y - 0.5) + noise)))
    llm = pd.Series(expit(1.0 * (d.y - 0.5) + rng.normal(0, 1, len(d))).to_numpy(),
                    index=pd.MultiIndex.from_frame(d[["pid", "product_id"]]))
    return pd.concat(nested), llm


def test_blend_uses_only_other_folds_and_learns_positive_weights(frame):
    rng = np.random.default_rng(1)
    sample = sorted(rng.choice(frame.pid.unique(), 300, replace=False))
    nested, llm = _nested_and_llm(frame, sample, rng)
    m = StackHybrid("H5", B1PopulationRate(), nested, llm, frame, "A", "logit")
    train = frame[frame.person_fold != 2]
    m.fit(train)
    w = m.weights[-1]
    assert w["fold"] == 2 and w["w_stat"] > 0 and w["w_llm"] > 0
    assert w["n_train_rows"] == len(nested[(nested.outer_fold == 2)])
    test = frame[(frame.person_fold == 2) & frame.pid.isin(sample)]
    p = m.predict(test)
    assert np.isfinite(p).all() and p.shape == (len(test),)


def test_blend_refuses_leaky_training_rows(frame):
    rng = np.random.default_rng(2)
    sample = sorted(rng.choice(frame.pid.unique(), 300, replace=False))
    nested, llm = _nested_and_llm(frame, sample, rng)
    leaky = nested.copy()
    leaky.loc[leaky.outer_fold == 0, "outer_fold"] = 1  # fold-1 table now contains fold-1 persons
    m = StackHybrid("H5", B1PopulationRate(), leaky, llm, frame, "A", "logit")
    with pytest.raises(AssertionError):
        m.fit(frame[frame.person_fold != 1])


def test_parse_traits():
    good = {k: {"score": 7, "justification": "x"} for k in TRAITS}
    d, err = parse_traits(json.dumps(good))
    assert err is None and d["price_consciousness"] == 7.0
    bad = dict(good)
    bad["impulsiveness"] = {"score": "high"}
    d, err = parse_traits(json.dumps(bad))
    assert err and "impulsiveness" in err
    clipped, _ = parse_traits(json.dumps({**good, "deal_seeking": {"score": 14, "justification": ""}}))
    assert clipped["deal_seeking"] == 10.0
    tf = trait_frame({1: parse_traits(json.dumps(good))[0]})
    assert list(tf.columns) == [f"llm_{k}" for k in TRAITS]


def test_batch_results_land_in_cache(tmp_path):
    req = {"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": "hi"}]}
    key = request_key(req, 0)
    usage = SimpleNamespace(input_tokens=1000, output_tokens=100, cache_creation_input_tokens=0, cache_read_input_tokens=0)
    msg = SimpleNamespace(content=[SimpleNamespace(type="text", text='{"ok": 1}')], usage=usage, stop_reason="end_turn")
    batches = SimpleNamespace(
        create=lambda requests: SimpleNamespace(id="b1"),
        retrieve=lambda i: SimpleNamespace(processing_status="ended"),
        results=lambda i: [SimpleNamespace(custom_id=key, result=SimpleNamespace(type="succeeded", message=msg))])
    fake = SimpleNamespace(messages=SimpleNamespace(batches=batches))
    llm = CachedLLM(tmp_path / "c", {"m": {"input": 1, "output": 2, "cache_write": 1.25, "cache_read": 0.1}},
                    tmp_path / "l.jsonl")
    out = llm.run_batch([(req, 0, "t")], sync_client=fake)
    assert out[0]["text"] == '{"ok": 1}'
    assert out[0]["cost"] == pytest.approx(0.5 * (1000 + 200) / 1e6)
    assert llm.cached(req)["text"] == '{"ok": 1}'
