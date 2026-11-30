"""Per-person trait scores from non-holdout waves 1-3 items.

Scoring follows the standard published keys for each instrument where known
(documented in docs/DATA_NOTES.md §Trait scoring). Every column referenced here is
declared in `ALL_SCORED_COLUMNS` so the leakage test can verify it is a persona
(non-holdout) column.

Input: wide numeric persona frame (index pid) from `twin.data.persons.persona_numeric`.
Coding conventions in the numeric CSV:
- Likert / MC: 1-based option position.
- Bipolar matrices: 1 = left option, 2 = right option.
- MAVR (multi-select): 1 if selected else NaN.
- TE: raw text/number.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- Likert scales
# name -> (qid, n_points, items, reverse_items). Items are RowsID suffixes.
LIKERT_SCALES: dict[str, tuple[str, int, list[int], list[int]]] = {
    # BFI-44 (John & Srivastava 1999)
    "big5_extraversion": ("QID25", 5, [1, 6, 11, 16, 21, 26, 31, 36], [6, 21, 31]),
    "big5_agreeableness": ("QID25", 5, [2, 7, 12, 17, 22, 27, 32, 37, 42], [2, 12, 27, 37]),
    "big5_conscientiousness": ("QID25", 5, [3, 8, 13, 18, 23, 28, 33, 38, 43], [8, 18, 23, 43]),
    "big5_neuroticism": ("QID25", 5, [4, 9, 14, 19, 24, 29, 34, 39], [9, 24, 34]),
    "big5_openness": ("QID25", 5, [5, 10, 15, 20, 25, 30, 35, 40, 41, 44], [35, 41]),
    # Need for Cognition short form (Cacioppo, Petty & Kao 1984)
    "need_for_cognition": ("QID26", 5, list(range(1, 19)), [3, 4, 5, 7, 8, 9, 12, 16, 17]),
    # Minimalism (Wilson & Bellezza 2022): number, sparse aesthetic, mindful curation
    "minimalism": ("QID35", 5, list(range(1, 13)), []),
    "minimalism_number": ("QID35", 5, [1, 2, 3, 4], []),
    "minimalism_sparse": ("QID35", 5, [5, 6, 7, 8], []),
    "minimalism_mindful": ("QID35", 5, [9, 10, 11, 12], []),
    # Basic Empathy Scale (Jolliffe & Farrington 2006)
    "empathy": ("QID232", 5, list(range(1, 21)), [1, 6, 7, 8, 13, 18, 19, 20]),
    # GREEN scale (Haws, Winterich & Naylor 2014)
    "green_values": ("QID235", 5, list(range(1, 7)), []),
    # Conscientiousness mini-markers (Saucier 1994), 9-point
    "conscientiousness_markers": ("QID30", 9, list(range(1, 9)), [5, 6, 7, 8]),
    # Individualism-collectivism (Triandis & Gelfand 1998)
    "horizontal_individualism": ("QID233", 5, [1, 2, 3, 4], []),
    "vertical_individualism": ("QID233", 5, [5, 6, 7, 8], []),
    "horizontal_collectivism": ("QID233", 5, [9, 10, 11, 12], []),
    "vertical_collectivism": ("QID233", 5, [13, 14, 15, 16], []),
    # Consumer Need for Uniqueness short form (Ruvio et al. 2008)
    "need_for_uniqueness": ("QID234", 5, list(range(1, 13)), []),
    # Revised Self-Monitoring Scale (Lennox & Wolfe 1984), 6-point
    "self_monitoring": ("QID236", 6, list(range(1, 14)), [4, 6]),
    # Self-Concept Clarity (Campbell et al. 1996): higher = clearer
    "self_concept_clarity": ("QID237", 5, list(range(1, 13)), [1, 2, 3, 4, 5, 7, 8, 9, 10, 12]),
    # Need for Closure short form (Roets & Van Hiel 2011)
    "need_for_closure": ("QID238", 5, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 21, 22, 23], []),
    # Maximization short form (Nenkov et al. 2008)
    "maximization": ("QID239", 5, list(range(1, 7)), []),
    # QID28: 10-item work-style scale (instrument not identified); scored as two halves.
    "workstyle_independence_creativity": ("QID28", 7, [1, 4, 6, 8], []),
    # item 5 ("not bothered about checking closely") is reverse-keyed
    "workstyle_conformity_diligence": ("QID28", 7, [2, 3, 5, 7, 9, 10], [5]),
}

# Schwartz-style values (QID29, 9-point): kept as individual items.
VALUE_ITEMS = {f"value_{i}": f"QID29_{i}" for i in range(1, 25)}

# ---------------------------------------------------------------- answer keys
# Correct option position (1-based) for MC knowledge/logic items.
FIN_LIT_KEY = {"QID36": 1, "QID37": 3, "QID38": 2, "QID39": 1, "QID40": 2, "QID41": 2, "QID42": 1}
SYLLOGISM_KEY = {
    # categorical (XAR/YOF): certain YOF / not certain / not certain / certain not XAR
    "QID278": 1, "QID268": 3, "QID269": 3, "QID270": 2,
    # belief-bias syllogisms: 1 = Yes (valid), 2 = No (invalid)
    "QID279": 1, "QID271": 1, "QID272": 1, "QID273": 2, "QID274": 2, "QID275": 1, "QID276": 2, "QID277": 2,
    # conditional (modus ponens)
    "QID217": 1, "QID218": 1, "QID219": 1, "QID220": 1,
}
VERBAL_KEY = {
    # synonyms
    "QID63": 1, "QID64": 4, "QID65": 5, "QID66": 3, "QID67": 3,
    "QID68": 1, "QID69": 3, "QID70": 5, "QID71": 4, "QID72": 3,
    # antonyms
    "QID74": 1, "QID75": 5, "QID76": 3, "QID77": 1, "QID78": 4,
    "QID79": 3, "QID80": 3, "QID81": 3, "QID82": 3, "QID83": 5,
}
# Matrix-reasoning / cube-rotation items: no answer key in the dataset; scored against
# the modal answer across all persons (documented proxy).
PUZZLE_ITEMS = ["QID56", "QID57", "QID58", "QID59", "QID60", "QID61"]
# Numeric free-entry items: column -> accepted answers
NUMERIC_KEY = {
    "QID49_TEXT": [5], "QID50_TEXT": [0.05, 5], "QID51_TEXT": [47],  # CRT (cents accepted)
    "QID53_TEXT": [0], "QID54_TEXT": [2], "QID55_TEXT": [8],         # CRT-2
    "QID44_TEXT": [500], "QID45_TEXT": [10], "QID46_TEXT": [20],     # numeracy (Lipkus)
    "QID47_TEXT": [0.1], "QID48_TEXT": [100],
}
CRT_ITEMS = ["QID49_TEXT", "QID50_TEXT", "QID51_TEXT"]
CRT2_TEXT_ITEMS = ["QID53_TEXT", "QID54_TEXT", "QID55_TEXT"]  # + QID52_TEXT (Emily)
NUMERACY_ITEMS = ["QID44_TEXT", "QID45_TEXT", "QID46_TEXT", "QID47_TEXT", "QID48_TEXT"]

TIME_FUTURE = ["QID84", "QID244", "QID245"]   # both options delayed
TIME_NOW = ["QID246", "QID247", "QID248"]     # sooner option is "now"
RISK_GAIN = ["QID250", "QID251", "QID252"]    # lottery vs sure gain
RISK_LOSS = ["QID276", "QID277", "QID278"]    # lottery vs sure loss
LOSS_AVERSION = "QID279"                       # mixed lottery vs $0
BDI_ITEMS = ["QID126"] + [f"QID{i}" for i in range(128, 135)] + [f"QID{i}" for i in range(136, 148)]


def _cols(prefix: str, df: pd.DataFrame) -> list[str]:
    pat = re.compile(rf"^{prefix}_\d+$")
    return [c for c in df.columns if pat.match(c)]


def _num(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return df[cols].apply(pd.to_numeric, errors="coerce")


def _likert(df: pd.DataFrame, qid: str, n: int, items: list[int], rev: list[int]) -> pd.Series:
    cols = [f"{qid}_{i}" for i in items]
    x = _num(df, cols)
    for i in rev:
        x[f"{qid}_{i}"] = (n + 1) - x[f"{qid}_{i}"]
    return x.mean(axis=1)


def _count_correct(df: pd.DataFrame, key: dict[str, int]) -> pd.Series:
    x = _num(df, list(key))
    return sum((x[c] == v).astype(float) for c, v in key.items())


def _numeric_correct(df: pd.DataFrame, col: str) -> pd.Series:
    x = pd.to_numeric(df[col], errors="coerce")
    ok = np.zeros(len(x), dtype=bool)
    for v in NUMERIC_KEY[col]:
        ok |= np.isclose(x.to_numpy(dtype=float), v, atol=1e-9)
    return pd.Series(ok.astype(float), index=df.index)


def _bipolar_right_share(df: pd.DataFrame, qids: list[str]) -> pd.Series:
    cols = [c for q in qids for c in _cols(q, df)]
    return (_num(df, cols) == 2).mean(axis=1)


def score_traits(persona: pd.DataFrame) -> pd.DataFrame:
    """Compute all trait scores. `persona` must contain only non-holdout columns."""
    out = pd.DataFrame(index=persona.index)

    for name, (qid, n, items, rev) in LIKERT_SCALES.items():
        out[name] = _likert(persona, qid, n, items, rev)
    for name, col in VALUE_ITEMS.items():
        out[name] = pd.to_numeric(persona[col], errors="coerce")

    # Tightwad-spendthrift (Rick, Cryder & Loewenstein 2008): 4-26, higher = spendthrift.
    # QID34: Mr. A (1) = spendthrift, Mr. B (5) = tightwad.
    t = _num(persona, ["QID31", "QID32", "QID33", "QID34"])
    out["spendthrift"] = t["QID31"] + t["QID32"] + (6 - t["QID33"]) + (6 - t["QID34"])

    # Social desirability (Marlowe-Crowne short form C, Reynolds 1982): count of
    # socially desirable answers. Coding: 1 = FALSE, 2 = TRUE.
    sd = _num(persona, [f"QID27_{i}" for i in range(1, 14)])
    true_keyed = [5, 7, 9, 10, 13]
    out["social_desirability"] = sum(
        (sd[f"QID27_{i}"] == (2 if i in true_keyed else 1)).astype(float) for i in range(1, 14)
    )

    # Beck Anxiety Inventory: 21 items coded 1-4 -> 0-3, summed.
    out["anxiety_bai"] = (_num(persona, [f"QID125_{i}" for i in range(1, 22)]) - 1).sum(axis=1, min_count=1)

    # Beck Depression Inventory (20 items here): per item the highest selected option (0-3).
    bdi = []
    for q in BDI_ITEMS:
        sel = _num(persona, [f"{q}_{k}" for k in range(1, 5)])
        bdi.append(sel.notna().mul([0, 1, 2, 3]).where(sel.notna()).max(axis=1).fillna(0))
    out["depression_bdi"] = sum(bdi)

    # Cognitive
    out["crt"] = sum(_numeric_correct(persona, c) for c in CRT_ITEMS)
    emily = persona["QID52_TEXT"].astype("string").str.strip().str.lower().eq("emily").astype(float)
    out["crt2"] = sum(_numeric_correct(persona, c) for c in CRT2_TEXT_ITEMS) + emily.fillna(0)
    out["numeracy"] = sum(_numeric_correct(persona, c) for c in NUMERACY_ITEMS)
    never = persona["QID43_TEXT"].astype("string").str.strip().str.lower().str.startswith("never").fillna(False)
    out["financial_literacy"] = _count_correct(persona, FIN_LIT_KEY) + never.astype(float)
    out["logic_syllogisms"] = _count_correct(persona, SYLLOGISM_KEY)
    out["verbal_ability"] = _count_correct(persona, VERBAL_KEY)
    w = _num(persona, [f"QID221_{k}" for k in range(1, 5)]).notna()
    out["wason_correct"] = (w["QID221_1"] & w["QID221_4"] & ~w["QID221_2"] & ~w["QID221_3"]).astype(float)
    puz = _num(persona, PUZZLE_ITEMS)
    modal = puz.mode().iloc[0]
    out["fluid_reasoning_modal"] = (puz == modal).sum(axis=1).astype(float)
    total_correct = (
        out[["crt", "crt2", "numeracy", "financial_literacy", "logic_syllogisms", "verbal_ability",
             "wason_correct", "fluid_reasoning_modal"]].sum(axis=1)
    )
    out["cognitive_total"] = total_correct
    out["self_estimated_correct"] = pd.to_numeric(persona["QID123_TEXT"], errors="coerce")
    out["estimated_others_correct"] = pd.to_numeric(persona["QID124_TEXT"], errors="coerce")

    # Economic preferences
    out["impatience"] = _bipolar_right_share(persona, TIME_FUTURE + TIME_NOW)
    out["present_bias"] = _bipolar_right_share(persona, TIME_NOW) - _bipolar_right_share(persona, TIME_FUTURE)
    out["risk_aversion_gains"] = _bipolar_right_share(persona, RISK_GAIN)
    out["risk_aversion_losses"] = _bipolar_right_share(persona, RISK_LOSS)
    out["loss_aversion"] = _bipolar_right_share(persona, [LOSS_AVERSION])
    mc = _num(persona, ["QID224", "QID231", "QID117"] + [f"QID{i}" for i in range(225, 231)]
              + [f"QID{i}" for i in range(118, 123)] + ["QID149", "QID150", "QID151", "QID152", "QID148"])
    out["ultimatum_offer"] = 6 - mc["QID224"]           # $ sent to other (0-5)
    # Receiver offers: QID225..QID230 give the respondent $5,$4,...,$0; option 1 = accept.
    # Minimum acceptable offer = smallest accepted amount (6 if none accepted).
    offers = pd.Series([5, 4, 3, 2, 1, 0], index=[f"QID{i}" for i in range(225, 231)])
    acc = mc[offers.index] == 1
    out["ultimatum_min_accept"] = acc.mul(offers).where(acc).min(axis=1).fillna(6)
    out["dictator_give"] = 6 - mc["QID231"]
    out["trust_send"] = 6 - mc["QID117"]
    pots = {"QID118": 15, "QID119": 12, "QID120": 9, "QID121": 6, "QID122": 3}
    out["trust_return_share"] = pd.concat(
        [(pot - (mc[q] - 1)) / pot for q, pot in pots.items()], axis=1
    ).mean(axis=1)
    for q in ["QID149", "QID150", "QID151", "QID152"]:
        out[f"mental_accounting_{q}_A"] = (mc[q] == 1).astype(float)
    out["dieting"] = (mc["QID148"] == 1).astype(float)
    return out


def scored_columns(persona_columns: list[str]) -> set[str]:
    """Every persona column the scorer reads (for the leakage test)."""
    cols: set[str] = set()
    for qid, _, items, _ in LIKERT_SCALES.values():
        cols |= {f"{qid}_{i}" for i in items}
    cols |= set(VALUE_ITEMS.values())
    cols |= {"QID31", "QID32", "QID33", "QID34", "QID52_TEXT", "QID43_TEXT", "QID123_TEXT", "QID124_TEXT"}
    cols |= {f"QID27_{i}" for i in range(1, 14)} | {f"QID125_{i}" for i in range(1, 22)}
    cols |= {f"{q}_{k}" for q in BDI_ITEMS for k in range(1, 5)} | {f"QID221_{k}" for k in range(1, 5)}
    cols |= set(FIN_LIT_KEY) | set(SYLLOGISM_KEY) | set(VERBAL_KEY) | set(PUZZLE_ITEMS) | set(NUMERIC_KEY)
    for q in TIME_FUTURE + TIME_NOW + RISK_GAIN + RISK_LOSS + [LOSS_AVERSION]:
        cols |= {c for c in persona_columns if re.match(rf"^{q}_\d+$", c)}
    cols |= {"QID224", "QID231", "QID117", "QID148", "QID149", "QID150", "QID151", "QID152"}
    cols |= {f"QID{i}" for i in range(225, 231)} | {f"QID{i}" for i in range(118, 123)}
    return cols
