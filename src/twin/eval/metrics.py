"""Individual-level metrics for binary purchase predictions.

All metrics accept optional row weights so the person-level bootstrap can reuse them.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-6


def _w(y, w):
    return np.ones(len(y), dtype=float) if w is None else np.asarray(w, dtype=float)


def _hard(p, threshold):
    """1 = predict buy, 0 = no buy, 0.5 = exact tie (expected value of a random tie-break)."""
    return np.where(p > threshold, 1.0, np.where(p < threshold, 0.0, 0.5))


def accuracy(y, p, w=None, threshold: float = 0.5) -> float:
    """Share correct at the threshold; exact ties count as half correct."""
    y, p, w = np.asarray(y), np.asarray(p, dtype=float), _w(y, w)
    h = _hard(p, threshold)
    correct = np.where(y == 1, h, 1.0 - h)
    return float(np.sum(w * correct) / np.sum(w))


def twin_accuracy(pred, truth, value_range: float | None = None) -> float:
    """Twin-2K-500 accuracy: binary -> exact match; numeric -> mean of 1 - |pred - truth| / range."""
    pred, truth = np.asarray(pred, dtype=float), np.asarray(truth, dtype=float)
    if value_range is None:
        return float(np.mean(pred == truth))
    if value_range <= 0:
        raise ValueError("value_range must be positive")
    return float(np.mean(1.0 - np.abs(pred - truth) / value_range))


def balanced_accuracy(y, p, w=None, threshold: float = 0.5) -> float:
    y, p, w = np.asarray(y), np.asarray(p, dtype=float), _w(y, w)
    h = _hard(p, threshold)
    tpr = np.sum(w * h * (y == 1)) / np.sum(w * (y == 1))
    tnr = np.sum(w * (1.0 - h) * (y == 0)) / np.sum(w * (y == 0))
    return float(0.5 * (tpr + tnr))


def log_loss(y, p, w=None) -> float:
    y, p, w = np.asarray(y), np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS), _w(y, w)
    ll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return float(np.sum(w * ll) / np.sum(w))


def brier(y, p, w=None) -> float:
    y, p, w = np.asarray(y), np.asarray(p, dtype=float), _w(y, w)
    return float(np.sum(w * (p - y) ** 2) / np.sum(w))


def auc(y, p, w=None) -> float:
    """Weighted ROC AUC with ties counted as 1/2 (Mann-Whitney)."""
    y, p, w = np.asarray(y), np.asarray(p, dtype=float), _w(y, w)
    uniq, g = np.unique(p, return_inverse=True)
    return auc_grouped(g, len(uniq), y, w)


def auc_grouped(g: np.ndarray, n_groups: int, y, w) -> float:
    """AUC given precomputed score-rank groups `g` (0 = lowest score)."""
    pos = np.bincount(g, weights=w * (y == 1), minlength=n_groups)
    neg = np.bincount(g, weights=w * (y == 0), minlength=n_groups)
    P, N = pos.sum(), neg.sum()
    if P == 0 or N == 0:
        return float("nan")
    neg_below = np.cumsum(neg) - neg
    return float(np.sum(pos * (neg_below + 0.5 * neg)) / (P * N))


def reliability_curve(y, p, n_bins: int = 10) -> dict:
    """Equal-width bins on [0,1]: mean predicted, observed rate, count per bin."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    idx = np.minimum((p * n_bins).astype(int), n_bins - 1)
    cnt = np.bincount(idx, minlength=n_bins)
    sp = np.bincount(idx, weights=p, minlength=n_bins)
    sy = np.bincount(idx, weights=y, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"mean_pred": sp / cnt, "observed": sy / cnt, "count": cnt}


def ece(y, p, n_bins: int = 10) -> float:
    rc = reliability_curve(y, p, n_bins)
    m = rc["count"] > 0
    return float(np.sum(rc["count"][m] * np.abs(rc["mean_pred"][m] - rc["observed"][m])) / rc["count"].sum())


POINT_METRICS = {
    "accuracy": accuracy,
    "balanced_accuracy": balanced_accuracy,
    "log_loss": log_loss,
    "brier": brier,
    "auc": auc,
}
