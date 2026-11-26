"""Export compact account-level data for the interactive dashboard (docs/).

    python export_dashboard_data.py

Writes docs/data/dashboard.json containing:
* ``meta``  - scaling, characteristic bins (label / points / WoE), IV ranking,
              selection log and the pipeline's headline metrics;
* ``rows``  - one fixed-width string per account, packed into a single string:
              score(3) | bad(1) | sample(1: 0=development, 1=holdout) | bin index per characteristic(1 each).
The browser recomputes every metric (Gini, KS, PSI, bad rates...) from these rows,
so all filters act on genuine account-level data.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_pipeline import main

ROOT = Path(__file__).parent


def export(data: str = "data/cs-training.csv", out: str = "docs/data/dashboard.json") -> None:
    metrics, ctx = main(data, "reports", return_context=True)
    sc, woe = ctx["scorecard"], ctx["woe"]
    feats = sc.features

    X = pd.concat([ctx["X_tr"], ctx["X_te"]])
    y = np.concatenate([ctx["y_tr"].to_numpy(), ctx["y_te"].to_numpy()])
    sample = np.r_[np.zeros(len(ctx["X_tr"]), int), np.ones(len(ctx["X_te"]), int)]
    score = np.r_[ctx["s_tr"], ctx["s_te"]].astype(int)
    assert score.min() >= 100 and score.max() <= 999, "score must fit in 3 digits"

    bins_meta, idx_cols = [], []
    for f in feats:
        t = sc.table[sc.table.feature == f].reset_index(drop=True)
        lut = {b: i for i, b in enumerate(t["bin"])}
        assert len(lut) <= 10
        idx = woe.binners_[f].bin_labels(X[f]).map(lut).to_numpy()
        assert not pd.isna(idx).any()
        idx_cols.append(idx.astype(int))
        bt = woe.binners_[f].table_.set_index("bin")
        bins_meta.append({
            "feature": f,
            "coef": float(t["coef"].iloc[0]),
            "iv": woe.binners_[f].iv_,
            "bins": [{"label": r.bin, "points": int(r.points), "woe": round(float(r.woe), 4),
                      "dev_bad_rate": round(float(bt.loc[r.bin, "bad_rate"]), 5)}
                     for r in t.itertuples()],
        })

    parts = [np.char.zfill(score.astype(str), 3), y.astype(str), sample.astype(str)]
    parts += [c.astype(str) for c in idx_cols]
    rows = "".join("".join(t) for t in zip(*parts))

    iv = ctx["iv"]
    sel = pd.read_csv(ROOT / "reports/feature_selection_log.csv")
    payload = {
        "meta": {
            "dataset": "Kaggle - Give Me Some Credit (cs-training.csv)",
            "target": "SeriousDlqin2yrs (90+ days past due within 2 years)",
            "row_width": 5 + len(feats),
            "n": int(len(score)),
            "scaling": metrics["scaling"],
            "intercept": metrics["intercept"],
            "characteristics": bins_meta,
            "iv_ranking": [{"feature": r.feature, "iv": round(float(r.iv), 4),
                            "power": str(r.predictive_power)} for r in iv.itertuples()],
            "selection_log": sel.to_dict(orient="records"),
            "pipeline_metrics": {k: metrics[k] for k in
                                 ["development", "holdout", "psi_score_dev_vs_holdout",
                                  "hosmer_lemeshow_holdout"]},
        },
        "rows": rows,
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh:
        json.dump(payload, fh, separators=(",", ":"))
    print(f"Wrote {out}: {len(score):,} accounts, {Path(out).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    export()
