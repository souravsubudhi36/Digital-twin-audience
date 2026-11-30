"""Static report plots (matplotlib). Colors: the validated reference categorical
palette in fixed slot order; observed data is drawn in primary ink."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from twin.eval.aggregate import PRICE_LABELS, demand_curves  # noqa: E402
from twin.eval.metrics import reliability_curve  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _fig(nrows=1, ncols=1, **kw):
    fig, axes = plt.subplots(nrows, ncols, facecolor=SURFACE, **kw)
    for ax in np.atleast_1d(axes).ravel():
        _style(ax)
    return fig, axes


def plot_demand_curves(pred: pd.DataFrame, models: list[str], products: pd.DataFrame, product_ids: list[str], path: Path):
    """Small multiples: observed share buying vs price bin, with model predictions."""
    fig, axes = _fig(2, 3, figsize=(11, 6.2), sharey=True)
    names = dict(zip(products.product_id, products.category))
    x = np.arange(len(PRICE_LABELS))
    for ax, pid_ in zip(axes.ravel(), product_ids):
        sub = pred[pred.product_id == pid_]
        base = sub[sub.model == models[0]]
        obs = demand_curves(base, by=["product_id"]).set_index("price_bin").reindex(PRICE_LABELS)
        ax.plot(x, obs.observed, color=INK, lw=2, marker="o", ms=5, label="Observed (wave 3)", zorder=3)
        for i, m in enumerate(models):
            dc = demand_curves(sub[sub.model == m], by=["product_id"]).set_index("price_bin").reindex(PRICE_LABELS)
            ax.plot(x, dc.predicted, color=SERIES[i], lw=2, marker="o", ms=5, label=m, markeredgecolor=SURFACE, zorder=2)
        ax.set_title(f"{pid_} · {names[pid_]}", fontsize=9, color=INK, loc="left")
        ax.set_xticks(x, PRICE_LABELS, fontsize=7)
        ax.set_xlabel(f"Price ÷ reference price (ref. ${products.set_index('product_id').ref_price[pid_]:.2f})",
                      color=INK_2, fontsize=8)
        ax.set_ylim(0, 1)
    for ax in axes[:, 0]:
        ax.set_ylabel("Share buying", color=INK_2, fontsize=9)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=min(len(lab), 3), frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_reliability(pred: pd.DataFrame, models: list[str], path: Path, title: str):
    fig, ax = _fig(figsize=(5, 4.6))
    ax.plot([0, 1], [0, 1], color=INK_2, lw=1, ls="--", label="Perfect calibration")
    for i, m in enumerate(models):
        sub = pred[pred.model == m]
        rc = reliability_curve(sub.y.to_numpy(), sub.p.to_numpy())
        ok = rc["count"] >= 30
        ax.plot(rc["mean_pred"][ok], rc["observed"][ok], color=SERIES[i], lw=2, marker="o", ms=5,
                markeredgecolor=SURFACE, label=m)
    ax.set_xlim(0, 1), ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted probability", color=INK_2, fontsize=9)
    ax.set_ylabel("Observed buy rate", color=INK_2, fontsize=9)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_spread(pred: pd.DataFrame, models: list[str], path: Path, title: str):
    """Distribution across persons of individual buy rates: observed vs predicted."""
    fig, ax = _fig(figsize=(6.4, 4))
    bins = np.linspace(0, 1, 21)
    base = pred[pred.model == models[0]].groupby("pid").y.mean()
    ax.hist(base, bins=bins, color=INK, alpha=0.18, label="Observed", edgecolor=SURFACE, linewidth=2)
    for i, m in enumerate(models):
        r = pred[pred.model == m].groupby("pid").p.mean()
        ax.hist(r, bins=bins, histtype="step", color=SERIES[i], lw=2, label=f"{m} (mean prob.)")
    ax.set_xlabel("Person's buy rate across products", color=INK_2, fontsize=9)
    ax.set_ylabel("Persons", color=INK_2, fontsize=9)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_importance(imp: pd.Series, path: Path, title: str):
    """Horizontal bars, largest at top; one hue (single series)."""
    imp = imp.iloc[::-1]
    fig, ax = _fig(figsize=(7, 0.32 * len(imp) + 1))
    ax.barh(np.arange(len(imp)), imp.values, color=SERIES[0], height=0.7, edgecolor=SURFACE, linewidth=2)
    ax.set_yticks(np.arange(len(imp)), [s[:40] for s in imp.index], fontsize=8, color=INK)
    ax.set_xlabel("Increase in log loss when the feature is shuffled", color=INK_2, fontsize=9)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def plot_person_curves(curves: pd.DataFrame, decisions: pd.DataFrame, path: Path):
    """Small multiples: one person each. S3 demand curve (mean over products) with 90%
    interval, cold vs warm; the person's actual decisions as dots at 0/1."""
    pids = list(dict.fromkeys(curves.pid))
    fig, axes = _fig(1, len(pids), figsize=(3.1 * len(pids), 3.6), sharey=True)
    kinds = list(dict.fromkeys(curves.kind))
    for ax, pid_ in zip(np.atleast_1d(axes), pids):
        for i, kind in enumerate(kinds):
            c = curves[(curves.pid == pid_) & (curves.kind == kind)]
            ax.fill_between(c.price_ratio, c.q05, c.q95, color=SERIES[i], alpha=0.15, linewidth=0)
            ax.plot(c.price_ratio, c["mean"], color=SERIES[i], lw=2, label=kind)
        d = decisions[decisions.pid == pid_]
        jitter = np.random.default_rng(int(pid_)).uniform(-0.03, 0.03, len(d))
        ax.scatter(d.price_ratio + jitter, d.y * 0.96 + 0.02, s=14, color=INK, alpha=0.6, zorder=3,
                   label="actual decisions (1 = buy)")
        ax.set_title(f"Person {pid_} · bought {d.y.mean():.0%}", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("Price ÷ reference price", color=INK_2, fontsize=8)
        ax.set_ylim(-0.02, 1.02)
    np.atleast_1d(axes)[0].set_ylabel("P(buy), mean over 40 products", color=INK_2, fontsize=9)
    h, lab = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
