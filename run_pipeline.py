"""End-to-end build of the Give Me Some Credit application scorecard.

    python run_pipeline.py --data data/cs-training.csv --out reports

Steps: clean -> stratified dev/holdout split -> monotonic WoE binning -> IV &
correlation-based selection -> logistic regression -> points scaling ->
validation (Gini, KS, PSI, CSI, Hosmer-Lemeshow, score bands) -> artefacts.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent / "src"))
from scorecard import (  # noqa: E402
    Scorecard, ScorecardScaler, WoETransformer, csi_by_feature, fit_logit, gini,
    hosmer_lemeshow, ks_stat, psi, score_bands, select_features,
)
from scorecard import plots  # noqa: E402

TARGET = "SeriousDlqin2yrs"
DELINQ = ["NumberOfTime30-59DaysPastDueNotWorse", "NumberOfTime60-89DaysPastDueNotWorse",
          "NumberOfTimes90DaysLate"]
SPECIAL = {c: (96, 98) for c in DELINQ}  # reporting codes, not real counts


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    n0 = len(df)
    df = df[df["age"] >= 18]                    # 1 record with age 0
    df = df.drop_duplicates()
    print(f"Loaded {n0:,} rows -> {len(df):,} after cleaning; bad rate {df[TARGET].mean():.2%}")
    return df


def main(data: str, out: str, seed: int = 42, return_context: bool = False):
    out = Path(out)
    fig = out / "figures"
    fig.mkdir(parents=True, exist_ok=True)

    df = load(data)
    X, y = df.drop(columns=TARGET), df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)

    # 1. Coarse classing + WoE
    woe = WoETransformer(special_values=SPECIAL, max_bins=6, min_bin_frac=0.05).fit(X_tr, y_tr)
    iv = woe.iv_summary()
    W_tr = woe.transform(X_tr)

    # 2. Characteristic selection
    selected, sel_log = select_features(iv, W_tr, min_iv=0.02, max_corr=0.6)

    # 3. Logistic regression with sign check
    lr, features = fit_logit(W_tr[selected], y_tr)
    for f in set(selected) - set(features):
        sel_log.loc[sel_log.feature == f, ["decision", "reason"]] = ["dropped", "wrong coefficient sign"]

    # 4. Scaling: 600 points = 50:1 good:bad odds, 20 points to double the odds
    sc = Scorecard(woe, lr, features, ScorecardScaler(base_score=600, base_odds=50, pdo=20))
    s_tr, s_te = sc.score(X_tr), sc.score(X_te)

    # 5. Validation
    metrics = {}
    for name, yy, s in [("development", y_tr, s_tr), ("holdout", y_te, s_te)]:
        metrics[name] = {"n": int(len(yy)), "bad_rate": float(yy.mean()),
                         "auc": (gini(yy, -s) + 1) / 2, "gini": gini(yy, -s), "ks": ks_stat(yy, -s)}
    metrics["psi_score_dev_vs_holdout"] = psi(s_tr, s_te)
    hl = hosmer_lemeshow(y_te, sc.score_to_pd(s_te))
    metrics["hosmer_lemeshow_holdout"] = {"stat": hl["hl_stat"], "p_value": hl["hl_pvalue"]}
    metrics["scaling"] = {"base_score": 600, "base_odds": 50, "pdo": 20,
                          "factor": sc.scaler.factor, "offset": sc.scaler.offset}
    metrics["features"] = {f: float(b) for f, b in zip(features, lr.coef_[0])}
    metrics["intercept"] = float(lr.intercept_[0])
    metrics["score_range_holdout"] = [int(s_te.min()), int(s_te.max())]

    csi = csi_by_feature(sc.points(X_tr), sc.points(X_te))
    bands = score_bands(s_te, y_te, width=20, pd_fn=sc.score_to_pd)

    # 6. Artefacts
    iv.to_csv(out / "iv_summary.csv", index=False)
    woe.binning_tables().to_csv(out / "binning_tables.csv", index=False)
    sel_log.to_csv(out / "feature_selection_log.csv", index=False)
    sc.table.to_csv(out / "scorecard_points.csv", index=False)
    bands.to_csv(out / "score_bands_holdout.csv", index=False)
    csi.to_csv(out / "csi_holdout.csv", index=False)
    hl["deciles"].to_csv(out / "calibration_deciles_holdout.csv")
    sc.to_json(out / "scorecard.json")
    with open(out / "metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2)

    plots.iv_ranking(iv, fig / "iv_ranking.png")
    plots.woe_panels(woe.binning_tables(), features, fig / "woe_bins.png")
    plots.roc({"Development": (y_tr, -s_tr), "Holdout": (y_te, -s_te)}, fig / "roc_curve.png")
    plots.ks_plot(y_te, s_te, fig / "ks_curve.png")
    plots.score_distribution(y_te, s_te, fig / "score_distribution.png")
    plots.bad_rate_by_band(bands, fig / "bad_rate_by_band.png")

    print("\nSelected characteristics:", features)
    print(json.dumps({k: metrics[k] for k in ["development", "holdout", "psi_score_dev_vs_holdout",
                                                "hosmer_lemeshow_holdout"]}, indent=2))
    if return_context:
        return metrics, {"scorecard": sc, "woe": woe, "iv": iv, "X_tr": X_tr, "X_te": X_te,
                         "y_tr": y_tr, "y_te": y_te, "s_tr": s_tr, "s_te": s_te}
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/cs-training.csv")
    p.add_argument("--out", default="reports")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    main(a.data, a.out, a.seed)
