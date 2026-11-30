"""LLM layer: parser robustness, caching/cost logging (fake client, no network), prompt
leakage guards and the person sample."""
import asyncio
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from twin.data.splits import llm_sample
from twin.llm.client import CachedLLM, request_key, usage_cost
from twin.llm.parse import parse_decisions, parse_single
from twin.llm.prompts import batch_request, demographics_text, single_request

PRICES = {"m": {"input": 1.0, "output": 2.0, "cache_write": 1.25, "cache_read": 0.1}}


# ------------------------------------------------------------------ parser
def test_parse_clean_batch():
    text = json.dumps({"decisions": [{"id": "item1", "buy": True, "probability": 0.8, "reason": "x"},
                                     {"id": "item2", "buy": False, "probability": 0.1, "reason": "y"}]})
    out, errs = parse_decisions(text, ["item1", "item2"])
    assert errs == [] and out["item1"]["buy"] and out["item2"]["probability"] == 0.1


def test_parse_fenced_prose_and_string_values():
    text = 'Sure!\n```json\n[{"id": "item1", "buy": "yes", "probability": "70%"}, {"id": "item2", "buy": "No"}]\n```'
    out, errs = parse_decisions(text, ["item1", "item2"])
    assert errs == []
    assert out["item1"] == {"buy": True, "probability": 0.7, "reason": ""}
    assert out["item2"]["buy"] is False and out["item2"]["probability"] == 0.0


def test_parse_reports_missing_unknown_and_bad_items():
    text = json.dumps({"decisions": [{"id": "item1", "buy": True, "probability": 1.7},
                                     {"id": "zzz", "buy": True, "probability": 0.5},
                                     {"id": "item3", "reason": "no fields"}]})
    out, errs = parse_decisions(text, ["item1", "item2", "item3"])
    assert out["item1"]["probability"] == pytest.approx(0.017)  # 1.7 read as a percentage
    assert any("unknown id" in e for e in errs)
    assert any("item3" in e for e in errs) and "item2: missing" in errs


def test_parse_garbage_is_an_error_not_a_crash():
    out, errs = parse_decisions("I would rather not say.", ["item1"])
    assert out == {} and errs and "unparseable" in errs[0]
    d, err = parse_single('{"buy": false, "probability": 0.2, "reason": "too pricey"}')
    assert err is None and d["buy"] is False
    d, err = parse_single("{broken")
    assert d is None and err


def test_probability_and_buy_fill_each_other():
    out, _ = parse_decisions(json.dumps([{"id": "item1", "probability": 0.9}]), ["item1"])
    assert out["item1"]["buy"] is True


# ------------------------------------------------------------------ client
class FakeMessages:
    def __init__(self, text="{}", stop="end_turn", fail=False):
        self.calls, self.text, self.stop, self.fail = 0, text, stop, fail

    async def create(self, **kw):
        self.calls += 1
        if self.fail:
            raise RuntimeError("boom")
        usage = SimpleNamespace(input_tokens=100, output_tokens=50, cache_creation_input_tokens=1000,
                                cache_read_input_tokens=0)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=self.text)], stop_reason=self.stop,
                               usage=usage, _request_id="req_1")


def _llm(tmp_path, **kw):
    msgs = FakeMessages(**kw)
    return CachedLLM(tmp_path / "cache", PRICES, tmp_path / "ledger.jsonl", client=SimpleNamespace(messages=msgs)), msgs


def test_cache_hit_avoids_second_call_and_logs_cost(tmp_path):
    llm, msgs = _llm(tmp_path, text='{"a": 1}')
    req = {"model": "m", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}]}
    r1 = asyncio.run(llm.acall(req, tag="t"))
    r2 = asyncio.run(llm.acall(req, tag="t"))
    assert msgs.calls == 1 and not r1["cache_hit"] and r2["cache_hit"] and r2["text"] == '{"a": 1}'
    expected = usage_cost({"input_tokens": 100, "output_tokens": 50, "cache_creation_input_tokens": 1000}, PRICES["m"])
    assert r1["cost"] == pytest.approx(expected) == pytest.approx((100 + 100 + 1250) / 1e6)
    ledger = [json.loads(x) for x in (tmp_path / "ledger.jsonl").read_text().splitlines()]
    assert len(ledger) == 1 and "text" not in ledger[0]


def test_samples_have_distinct_keys(tmp_path):
    req = {"model": "m", "messages": []}
    assert request_key(req, 0) != request_key(req, 1)
    assert request_key({"b": 1, "a": 2}) == request_key({"a": 2, "b": 1})


def test_failures_are_recorded_and_not_cached(tmp_path):
    llm, msgs = _llm(tmp_path, fail=True)
    req = {"model": "m", "messages": []}
    r = asyncio.run(llm.acall(req))
    assert "error" in r and llm.stats["errors"] == 1
    asyncio.run(llm.acall(req))
    assert msgs.calls == 2  # not cached, so retried
    llm2, _ = _llm(tmp_path / "b", stop="max_tokens")
    assert "truncated" in asyncio.run(llm2.acall(req))["error"]


# ------------------------------------------------------------------ prompts & leakage
@pytest.fixture(scope="module")
def person_items(cfg, processed):
    p = pd.read_parquet(cfg.processed_dir / "pricing.parquet")
    prods = pd.read_parquet(cfg.processed_dir / "products.parquet")
    pid = int(p.pid.iloc[0])
    return pid, p[p.pid == pid].merge(prods[["product_id", "category", "product_name"]], on="product_id")


def test_prompt_does_not_depend_on_answers(person_items):
    pid, items = person_items
    a, ids = batch_request("m", "persona", "full", items, "P1", "survey", "low", 100)
    flipped = items.assign(bought_w3=1 - items.bought_w3, bought_w4=1 - items.bought_w4)
    b, _ = batch_request("m", "persona", "full", flipped, "P1", "survey", "low", 100)
    assert json.dumps(a) == json.dumps(b)
    assert len(ids) == 40 and set(ids.values()) == set(items.product_id)


def test_prompt_order_and_prices(person_items):
    pid, items = person_items
    _, ids = batch_request("m", "persona", "full", items, "P1", "survey", "low", 100)
    _, rev = batch_request("m", "persona", "full", items, "P1", "reversed", "low", 100)
    assert list(ids.values()) == list(items.sort_values("slot").product_id)
    assert list(rev.values()) == list(ids.values())[::-1]
    req, _ = batch_request("m", "persona", "full", items, "P1", "survey", "low", 100)
    task = req["messages"][0]["content"][1]["text"]
    for r in items.itertuples():
        assert f"${r.price:,.2f}" in task and r.product_name in task


def test_persona_block_is_cached_prefix_and_has_no_pricing(cfg, processed, person_items):
    pid, items = person_items
    persona = pd.read_parquet(cfg.processed_dir / "persona_text.parquet").set_index("pid").persona_text[pid]
    req, _ = batch_request("m", persona, "full", items, "P1", "survey", "low", 100)
    block = req["messages"][0]["content"][0]
    assert block.get("cache_control") == {"type": "ephemeral"}
    assert "priced at" not in block["text"] and "grocery store" not in block["text"]
    one = single_request("m", persona, "full", next(items.itertuples()), "P2", "low", 100)
    assert one["messages"][0]["content"][0] == block  # same prefix -> shared cache


def test_demographics_only_persona(cfg, processed):
    persons = pd.read_parquet(cfg.processed_dir / "persons.parquet").set_index("pid")
    t = demographics_text(persons.iloc[0])
    assert "Age:" in t and "Household income:" in t and len(t) < 1000


def test_llm_sample(cfg, processed):
    persons = pd.read_parquet(cfg.processed_dir / "persons.parquet")
    folds = pd.read_parquet(cfg.processed_dir / "person_folds.parquet")
    smoke = list(folds.pid[folds.smoke])
    s = llm_sample(persons, folds, smoke, 60, 1)
    assert len(s) == 300 and set(smoke) <= set(s)
    assert (folds[folds.pid.isin(s)].person_fold.value_counts() == 60).all()
    assert s == llm_sample(persons, folds, smoke, 60, 1)
