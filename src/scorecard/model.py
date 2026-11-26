"""Feature selection, logistic regression and points-based scorecard scaling."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .binning import WoETransformer


def select_features(iv: pd.DataFrame, X_woe: pd.DataFrame, min_iv: float = 0.02,
                    max_iv: float = 1.5, max_corr: float = 0.6) -> tuple[list[str], pd.DataFrame]:
    """Keep features with min_iv <= IV <= max_iv, then drop the lower-IV member of
    any pair whose WoE correlation exceeds ``max_corr``. Returns (kept, log)."""
    log = []
    ranked = iv.sort_values("iv", ascending=False)
    kept: list[str] = []
    for _, r in ranked.iterrows():
        f = r["feature"]
        if r["iv"] < min_iv:
            log.append((f, "dropped", f"IV {r['iv']:.3f} < {min_iv}"))
            continue
        if r["iv"] > max_iv:
            log.append((f, "dropped", f"IV {r['iv']:.3f} > {max_iv} (leakage suspect)"))
            continue
        clash = [k for k in kept if abs(X_woe[f].corr(X_woe[k])) > max_corr]
        if clash:
            c = X_woe[f].corr(X_woe[clash[0]])
            log.append((f, "dropped", f"|corr| {abs(c):.2f} with {clash[0]} (higher IV)"))
            continue
        kept.append(f)
        log.append((f, "kept", f"IV {r['iv']:.3f}"))
    return kept, pd.DataFrame(log, columns=["feature", "decision", "reason"])


def fit_logit(X_woe: pd.DataFrame, y: pd.Series) -> tuple[LogisticRegression, list[str]]:
    """Fit an (effectively unpenalised) logistic regression on WoE features.

    With WoE = ln(%G/%B) and target = bad, every coefficient must be negative.
    Features with a wrong-signed coefficient are removed iteratively, because a
    wrong sign means the variable is acting as a suppressor and the resulting
    points would be counter-intuitive."""
    feats = list(X_woe.columns)
    while True:
        lr = LogisticRegression(C=1e6, max_iter=2000).fit(X_woe[feats], y)
        wrong = [f for f, b in zip(feats, lr.coef_[0]) if b >= 0]
        if not wrong:
            return lr, feats
        feats.remove(wrong[0])


@dataclass
class ScorecardScaler:
    """Score = Offset + Factor * ln(odds_good).

    ``base_score`` points correspond to good:bad odds of ``base_odds``; every
    ``pdo`` points double the odds."""

    base_score: float = 600
    base_odds: float = 50
    pdo: float = 20

    @property
    def factor(self) -> float:
        return self.pdo / math.log(2)

    @property
    def offset(self) -> float:
        return self.base_score - self.factor * math.log(self.base_odds)


class Scorecard:
    """Points table + scoring for a fitted WoE / logistic-regression model."""

    def __init__(self, woe: WoETransformer, lr: LogisticRegression, features: list[str],
                 scaler: ScorecardScaler | None = None):
        self.woe, self.lr, self.features = woe, lr, features
        self.scaler = scaler or ScorecardScaler()
        self.table = self._build_points_table()

    def _build_points_table(self) -> pd.DataFrame:
        s, n = self.scaler, len(self.features)
        a = float(self.lr.intercept_[0])
        rows = []
        for f, b in zip(self.features, self.lr.coef_[0]):
            tbl = self.woe.binners_[f].table_
            for _, r in tbl.iterrows():
                # ln(odds_good) = -(a + sum b_i * woe_i); spread intercept evenly
                pts = s.offset / n - s.factor * (b * r["woe"] + a / n)
                rows.append({"feature": f, "bin": r["bin"], "woe": r["woe"], "coef": b,
                             "bad_rate": r["bad_rate"], "pct_count": r["pct_count"],
                             "points": int(round(pts))})
        return pd.DataFrame(rows)

    def points(self, X: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for f in self.features:
            lut = self.table[self.table.feature == f].set_index("bin")["points"]
            labels = self.woe.binners_[f].bin_labels(X[f])
            neutral = int(round(self.scaler.offset / len(self.features)
                                - self.scaler.factor * self.lr.intercept_[0] / len(self.features)))
            out[f] = labels.map(lut).fillna(neutral).astype(int).to_numpy()
        return pd.DataFrame(out, index=X.index)

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return self.points(X).sum(axis=1).to_numpy()

    def predict_pd(self, X: pd.DataFrame) -> np.ndarray:
        return self.lr.predict_proba(self.woe.transform(X, self.features))[:, 1]

    def score_to_pd(self, score: np.ndarray) -> np.ndarray:
        log_odds_good = (np.asarray(score, float) - self.scaler.offset) / self.scaler.factor
        return 1.0 / (1.0 + np.exp(log_odds_good))

    def to_json(self, path: str) -> None:
        payload = {
            "scaling": {"base_score": self.scaler.base_score, "base_odds": self.scaler.base_odds,
                        "pdo": self.scaler.pdo, "factor": self.scaler.factor,
                        "offset": self.scaler.offset},
            "intercept": float(self.lr.intercept_[0]),
            "features": {
                f: {"coef": float(b),
                    "edges": [None if np.isinf(e) else float(e) for e in self.woe.binners_[f].edges_],
                    "special_values": list(self.woe.binners_[f].special_values),
                    "bins": self.table[self.table.feature == f][["bin", "woe", "points"]]
                    .to_dict(orient="records")}
                for f, b in zip(self.features, self.lr.coef_[0])
            },
        }
        with open(path, "w") as fh:
            json.dump(payload, fh, indent=2)
