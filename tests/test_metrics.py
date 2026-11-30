"""Metrics against hand-computed examples."""
import numpy as np
import pandas as pd
import pytest

from twin.eval import metrics as M
from twin.eval.bootstrap import bootstrap_metrics, paired_bootstrap_diff


def test_accuracy_and_ties():
    y = [1, 0, 1, 0]
    assert M.accuracy(y, [0.9, 0.1, 0.2, 0.6]) == 0.5
    assert M.accuracy(y, [0.5] * 4) == 0.5  # coin flip
    assert M.accuracy(y, [0.9, 0.1, 0.2, 0.6], w=[2, 0, 0, 0]) == 1.0


def test_twin_accuracy_formula():
    assert M.twin_accuracy([1, 0, 1], [1, 1, 1]) == pytest.approx(2 / 3)
    # numeric: 1 - |pred - truth| / range, averaged
    assert M.twin_accuracy([50, 0], [40, 100], value_range=100) == pytest.approx((0.9 + 0.0) / 2)
    with pytest.raises(ValueError):
        M.twin_accuracy([1], [1], value_range=0)


def test_balanced_accuracy():
    # y: 3 positives, 1 negative; predict all positive -> TPR 1, TNR 0
    assert M.balanced_accuracy([1, 1, 1, 0], [0.9, 0.9, 0.9, 0.9]) == 0.5


def test_log_loss_and_brier():
    y, p = [1, 0], [0.8, 0.4]
    assert M.log_loss(y, p) == pytest.approx(-(np.log(0.8) + np.log(0.6)) / 2)
    assert M.brier(y, p) == pytest.approx((0.04 + 0.16) / 2)


def test_auc_with_ties():
    assert M.auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.75)
    assert M.auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 2, 500), rng.random(500)
    from sklearn.metrics import roc_auc_score
    assert M.auc(y, p) == pytest.approx(roc_auc_score(y, p))


def test_ece_perfect_and_off():
    y = np.array([0] * 8 + [1] * 2)
    assert M.ece(y, np.full(10, 0.2)) == pytest.approx(0.0)
    assert M.ece(y, np.full(10, 0.7)) == pytest.approx(0.5)


def test_bootstrap_ci_contains_point_and_normalization():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"pid": np.repeat(np.arange(50), 4), "y": rng.integers(0, 2, 200)})
    df["p"] = np.clip(df.y * 0.6 + rng.random(200) * 0.4, 0, 1)
    df["y_retest"] = df.y
    r = bootstrap_metrics(df, n_boot=200, seed=0)
    for k in ["accuracy", "log_loss", "auc", "brier"]:
        assert r[k]["ci_low"] <= r[k]["value"] <= r[k]["ci_high"]
    assert r["retest_ceiling"]["value"] == 1.0
    assert r["normalized_accuracy"]["value"] == pytest.approx(r["accuracy"]["value"])


def test_paired_diff_sign():
    df = pd.DataFrame({"pid": np.repeat(np.arange(30), 2), "y": [1, 0] * 30})
    df["good"], df["bad"] = np.where(df.y == 1, 0.9, 0.1), 0.5
    d = paired_bootstrap_diff(df, "good", "bad", "log_loss", n_boot=100)
    assert d["diff"] < 0 and d["ci_high"] < 0
