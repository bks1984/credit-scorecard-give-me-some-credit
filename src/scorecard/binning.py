"""Supervised, monotonic coarse classing and Weight-of-Evidence (WoE) encoding.

Conventions
-----------
* Target ``y`` is 1 for a *bad* (default) and 0 for a *good*.
* WoE = ln(%Good / %Bad). Positive WoE -> lower risk than average.
* IV  = sum((%Good - %Bad) * WoE).

Each numeric feature is split into at most ``max_bins`` bins with a shallow
decision tree (each leaf holding at least ``min_bin_frac`` of the sample), then
adjacent bins are merged until the bad rate is monotonic in the feature value.
Missing values and declared special codes get their own bins.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

SMOOTH = 0.5  # Laplace-style smoothing so empty cells never give inf WoE


def _woe_iv(bad: np.ndarray, good: np.ndarray, tot_bad: float, tot_good: float):
    pb = (bad + SMOOTH) / (tot_bad + SMOOTH * len(bad))
    pg = (good + SMOOTH) / (tot_good + SMOOTH * len(good))
    woe = np.log(pg / pb)
    iv = (pg - pb) * woe
    return woe, iv


@dataclass
class FeatureBinner:
    """Fit monotonic bins for one numeric feature and map values to WoE."""

    name: str
    max_bins: int = 6
    min_bin_frac: float = 0.05
    special_values: tuple = ()
    monotonic: bool = True
    edges_: list = field(default_factory=list, init=False)
    table_: pd.DataFrame | None = field(default=None, init=False)
    woe_map_: dict = field(default_factory=dict, init=False)
    trend_: str = field(default="", init=False)

    # ------------------------------------------------------------------ fit
    def fit(self, x: pd.Series, y: pd.Series) -> "FeatureBinner":
        x = pd.Series(x).astype(float).reset_index(drop=True)
        y = pd.Series(y).astype(int).reset_index(drop=True)
        is_missing = x.isna()
        is_special = x.isin(self.special_values) & ~is_missing
        clean = ~is_missing & ~is_special
        xc, yc = x[clean].to_numpy(), y[clean].to_numpy()

        tree = DecisionTreeClassifier(
            max_leaf_nodes=self.max_bins,
            min_samples_leaf=max(int(self.min_bin_frac * len(x)), 1),
            random_state=0,
        ).fit(xc.reshape(-1, 1), yc)
        thr = sorted(t for t, f in zip(tree.tree_.threshold, tree.tree_.feature) if f != -2)
        edges = [-np.inf, *thr, np.inf]

        rho = pd.Series(xc).corr(pd.Series(yc), method="spearman")
        increasing = bool(rho >= 0)
        self.trend_ = "risk increases" if increasing else "risk decreases"
        if self.monotonic and len(edges) > 2:
            edges = self._merge_to_monotonic(xc, yc, edges, increasing)
        self.edges_ = edges

        labels = self._bin_labels(x)
        self.table_ = self._build_table(labels, y)
        self.woe_map_ = dict(zip(self.table_["bin"], self.table_["woe"]))
        return self

    @staticmethod
    def _merge_to_monotonic(xc, yc, edges, increasing):
        edges = list(edges)
        while len(edges) > 2:
            idx = np.digitize(xc, edges[1:-1], right=True)
            rates = (
                pd.DataFrame({"b": idx, "y": yc}).groupby("b")["y"].mean()
                .reindex(range(len(edges) - 1)).to_numpy()
            )
            diffs = np.diff(rates)
            bad = np.where(diffs < 0)[0] if increasing else np.where(diffs > 0)[0]
            if len(bad) == 0:
                break
            # merge the violating pair with the smallest rate gap
            i = bad[np.argmin(np.abs(diffs[bad]))]
            del edges[i + 1]
        return edges

    # ------------------------------------------------------------ transform
    def _bin_labels(self, x: pd.Series) -> pd.Series:
        x = pd.Series(x).astype(float).reset_index(drop=True)
        out = pd.Series(index=x.index, dtype=object)
        inner = self.edges_[1:-1]
        clean = x.notna() & ~x.isin(self.special_values)
        idx = np.digitize(x[clean].to_numpy(), inner, right=True)
        names = [self._interval_name(i) for i in range(len(self.edges_) - 1)]
        out[clean] = [names[i] for i in idx]
        for v in self.special_values:
            out[x == v] = f"Special={v:g}"
        out[x.isna()] = "Missing"
        return out

    def _interval_name(self, i: int) -> str:
        lo, hi = self.edges_[i], self.edges_[i + 1]
        fmt = lambda v: f"{v:.6g}"
        if np.isinf(lo):
            return f"(-inf, {fmt(hi)}]"
        if np.isinf(hi):
            return f"({fmt(lo)}, +inf)"
        return f"({fmt(lo)}, {fmt(hi)}]"

    def _build_table(self, labels: pd.Series, y: pd.Series) -> pd.DataFrame:
        order = [self._interval_name(i) for i in range(len(self.edges_) - 1)]
        order += [f"Special={v:g}" for v in self.special_values] + ["Missing"]
        g = pd.DataFrame({"bin": labels, "y": y}).groupby("bin")["y"].agg(["count", "sum"])
        g = g.reindex([b for b in order if b in g.index])
        bad = g["sum"].to_numpy(float)
        good = (g["count"] - g["sum"]).to_numpy(float)
        woe, iv = _woe_iv(bad, good, bad.sum(), good.sum())
        return pd.DataFrame({
            "feature": self.name,
            "bin": g.index,
            "count": g["count"].to_numpy(),
            "pct_count": g["count"].to_numpy() / g["count"].sum(),
            "bads": bad.astype(int),
            "goods": good.astype(int),
            "bad_rate": bad / g["count"].to_numpy(),
            "woe": woe,
            "iv": iv,
        })

    @property
    def iv_(self) -> float:
        return float(self.table_["iv"].sum())

    def transform(self, x: pd.Series) -> np.ndarray:
        labels = self._bin_labels(x)
        # unseen special/missing bins fall back to neutral WoE (0 = population average)
        return labels.map(self.woe_map_).fillna(0.0).to_numpy(float)

    def bin_labels(self, x: pd.Series) -> pd.Series:
        return self._bin_labels(x)


class WoETransformer:
    """Fit one :class:`FeatureBinner` per column and WoE-encode a frame."""

    def __init__(self, special_values: dict | None = None, **binner_kwargs):
        self.special_values = special_values or {}
        self.binner_kwargs = binner_kwargs
        self.binners_: dict[str, FeatureBinner] = {}

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "WoETransformer":
        for col in X.columns:
            self.binners_[col] = FeatureBinner(
                name=col, special_values=tuple(self.special_values.get(col, ())), **self.binner_kwargs
            ).fit(X[col], y)
        return self

    def transform(self, X: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
        cols = columns or list(self.binners_)
        return pd.DataFrame({c: self.binners_[c].transform(X[c]) for c in cols}, index=X.index)

    def iv_summary(self) -> pd.DataFrame:
        rows = [{"feature": n, "iv": b.iv_, "n_bins": len(b.table_), "trend": b.trend_}
                for n, b in self.binners_.items()]
        df = pd.DataFrame(rows).sort_values("iv", ascending=False).reset_index(drop=True)
        df["predictive_power"] = pd.cut(
            df["iv"], [-np.inf, 0.02, 0.1, 0.3, 0.5, np.inf],
            labels=["Useless", "Weak", "Medium", "Strong", "Very strong (check leakage)"],
        )
        return df

    def binning_tables(self) -> pd.DataFrame:
        return pd.concat([b.table_ for b in self.binners_.values()], ignore_index=True)
