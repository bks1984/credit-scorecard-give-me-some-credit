"""Static report figures (matplotlib). Palette: validated categorical slots 1-2."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlesize": 12,
    "axes.titlelocation": "left", "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "legend.frameon": False, "lines.linewidth": 2, "figure.dpi": 110,
})


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def iv_ranking(iv: pd.DataFrame, path: str):
    d = iv.sort_values("iv")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(d["feature"], d["iv"], color=BLUE, height=0.6)
    for y, v in enumerate(d["iv"]):
        ax.text(v + 0.01, y, f"{v:.3f}", va="center", color=INK2, fontsize=9)
    for t, lab in [(0.02, "weak"), (0.1, "medium"), (0.3, "strong")]:
        ax.axvline(t, color=INK2, lw=0.8, ls=":")
    ax.set_title("Information Value by characteristic")
    ax.set_xlabel("IV  (dotted lines: 0.02 weak · 0.1 medium · 0.3 strong)")
    ax.grid(axis="y", visible=False)
    _save(fig, path)


def roc(curves: dict, path: str):
    fig, ax = plt.subplots(figsize=(5.2, 5))
    for (name, (y, r)), c in zip(curves.items(), [BLUE, ORANGE]):
        fpr, tpr, _ = roc_curve(y, r)
        ax.plot(fpr, tpr, color=c, label=name)
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--")
    ax.set_xlabel("False positive rate (goods declined)")
    ax.set_ylabel("True positive rate (bads declined)")
    ax.set_title("ROC curve")
    ax.legend(loc="lower right")
    _save(fig, path)


def ks_plot(y, score, path: str):
    df = pd.DataFrame({"y": np.asarray(y), "s": np.asarray(score)}).sort_values("s")
    cb = df["y"].cumsum() / df["y"].sum()
    cg = (1 - df["y"]).cumsum() / (1 - df["y"]).sum()
    i = int(np.argmax((cb - cg).to_numpy()))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(df["s"], cb, color=ORANGE, label="Bads (cumulative)")
    ax.plot(df["s"], cg, color=BLUE, label="Goods (cumulative)")
    s_star = df["s"].iloc[i]
    ax.vlines(s_star, cg.iloc[i], cb.iloc[i], color=INK, lw=1.2)
    ax.annotate(f"KS = {cb.iloc[i] - cg.iloc[i]:.3f}\nat score {s_star:.0f}",
                (s_star, (cb.iloc[i] + cg.iloc[i]) / 2), xytext=(14, -18),
                textcoords="offset points", color=INK, fontsize=9, va="center")
    ax.set_xlabel("Score")
    ax.set_ylabel("Cumulative share")
    ax.set_title("KS separation (test sample)")
    ax.legend(loc="lower right")
    _save(fig, path)


def score_distribution(y, score, path: str):
    y, score = np.asarray(y), np.asarray(score)
    bins = np.arange(np.floor(score.min() / 10) * 10, score.max() + 10, 10)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for mask, c, lab in [(y == 0, BLUE, "Goods"), (y == 1, ORANGE, "Bads")]:
        h, e = np.histogram(score[mask], bins=bins)
        ax.step(e[:-1], h / h.sum(), where="post", color=c, label=lab)
    ax.set_xlabel("Score")
    ax.set_ylabel("Share of group")
    ax.set_title("Score distribution: goods vs bads (test sample)")
    ax.legend()
    _save(fig, path)


def bad_rate_by_band(bands: pd.DataFrame, path: str):
    fig, ax = plt.subplots(figsize=(9, 4.4))
    x = np.arange(len(bands))
    ax.bar(x, bands["bad_rate"], color=BLUE, width=0.7, label="Observed bad rate")
    if "predicted_pd" in bands:
        ax.plot(x, bands["predicted_pd"], color=ORANGE, marker="o", ms=5, label="PD implied by score")
    ax.set_xticks(x, bands["band"], rotation=45, ha="right", fontsize=8)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Score band")
    ax.set_ylabel("Bad rate")
    ax.set_title("Observed vs expected bad rate by score band (test sample)")
    ax.grid(axis="x", visible=False)
    ax.legend()
    _save(fig, path)


def woe_panels(tables: pd.DataFrame, features: list[str], path: str):
    n = len(features)
    cols = 2
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11, 3.0 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, f in zip(axes, features):
        t = tables[tables.feature == f]
        ax.bar(range(len(t)), t["woe"], color=BLUE, width=0.65)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(range(len(t)), t["bin"], rotation=30, ha="right", fontsize=7)
        ax.set_title(f, fontsize=10)
        ax.set_ylabel("WoE", fontsize=8)
        ax.grid(axis="x", visible=False)
    for ax in axes[n:]:
        ax.set_visible(False)
    fig.suptitle("Weight of Evidence by bin (selected characteristics)", x=0.01, ha="left",
                 fontweight="bold", color=INK)
    _save(fig, path)
