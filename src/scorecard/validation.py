"""Discrimination, calibration and stability metrics used in credit-risk model validation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def gini(y, risk) -> float:
    """Gini = 2*AUC - 1, where ``risk`` is higher for riskier accounts."""
    return 2 * roc_auc_score(y, risk) - 1


def ks_stat(y, risk) -> float:
    """Kolmogorov-Smirnov: max distance between cumulative bad and good distributions."""
    df = pd.DataFrame({"y": np.asarray(y), "r": np.asarray(risk)}).sort_values("r", ascending=False)
    cb = df["y"].cumsum() / df["y"].sum()
    cg = (1 - df["y"]).cumsum() / (1 - df["y"]).sum()
    return float((cb - cg).abs().max())


def psi(expected, actual, bins: int = 10, edges=None) -> float:
    """Population Stability Index. <0.10 stable, 0.10-0.25 monitor, >0.25 shift."""
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    if edges is None:
        edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def csi_by_feature(points_train: pd.DataFrame, points_test: pd.DataFrame) -> pd.DataFrame:
    """Characteristic Stability Index: PSI on the distribution of points per characteristic."""
    rows = []
    for f in points_train.columns:
        levels = sorted(set(points_train[f]) | set(points_test[f]))
        e = points_train[f].value_counts(normalize=True).reindex(levels, fill_value=0).clip(1e-6)
        a = points_test[f].value_counts(normalize=True).reindex(levels, fill_value=0).clip(1e-6)
        rows.append({"feature": f, "csi": float(((a - e) * np.log(a / e)).sum())})
    return pd.DataFrame(rows)


def score_bands(score, y, width: int = 20, pd_fn=None) -> pd.DataFrame:
    """Bad rate, cumulative capture and (optionally) predicted PD by score band."""
    score, y = np.asarray(score), np.asarray(y)
    lo = int(np.floor(np.percentile(score, 1) / width) * width)
    hi = int(np.ceil(np.percentile(score, 99) / width) * width)
    edges = [-np.inf, *range(lo, hi + 1, width), np.inf]
    band = pd.cut(score, edges, right=False)
    df = pd.DataFrame({"band": band, "y": y, "s": score})
    g = df.groupby("band", observed=True).agg(accounts=("y", "size"), bads=("y", "sum"),
                                              mean_score=("s", "mean"))
    g["goods"] = g["accounts"] - g["bads"]
    g["bad_rate"] = g["bads"] / g["accounts"]
    g["pct_accounts"] = g["accounts"] / g["accounts"].sum()
    g["cum_bads_captured"] = g["bads"].cumsum() / g["bads"].sum()
    g["cum_goods_declined"] = g["goods"].cumsum() / g["goods"].sum()
    if pd_fn is not None:
        g["predicted_pd"] = pd_fn(g["mean_score"].to_numpy())
    g.index = g.index.astype(str)
    return g.reset_index()


def hosmer_lemeshow(y, p, groups: int = 10) -> dict:
    """Hosmer-Lemeshow calibration test over PD deciles."""
    from scipy.stats import chi2

    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["g"] = pd.qcut(df["p"].rank(method="first"), groups, labels=False)
    g = df.groupby("g").agg(n=("y", "size"), obs=("y", "sum"), exp=("p", "sum"))
    stat = float((((g["obs"] - g["exp"]) ** 2) / (g["exp"] * (1 - g["exp"] / g["n"]))).sum())
    return {"hl_stat": stat, "hl_pvalue": float(1 - chi2.cdf(stat, groups - 2)),
            "deciles": g.assign(obs_rate=g["obs"] / g["n"], exp_rate=g["exp"] / g["n"])}
