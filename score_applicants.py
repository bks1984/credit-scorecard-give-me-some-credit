"""Score new applicants with the exported scorecard (reports/scorecard.json).

    python score_applicants.py --input data/cs-test.csv --output reports/test_scores.csv

Uses only the JSON rules (bin edges + points), so it mirrors how the scorecard
would be implemented in a decision engine - no Python model object needed.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd


def apply_scorecard(df: pd.DataFrame, card: dict) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for feat, spec in card["features"].items():
        x = df[feat].astype(float)
        edges = [-np.inf if e is None and i == 0 else np.inf if e is None else e
                 for i, e in enumerate(spec["edges"])]
        bins = spec["bins"]
        interval_pts = [b["points"] for b in bins if not b["bin"].startswith(("Special", "Missing"))]
        special = {float(b["bin"].split("=")[1]): b["points"] for b in bins if b["bin"].startswith("Special")}
        missing = next((b["points"] for b in bins if b["bin"] == "Missing"), None)
        neutral = int(round(np.median(interval_pts)))

        idx = np.digitize(x.fillna(0).to_numpy(), edges[1:-1], right=True)
        pts = np.asarray(interval_pts)[idx].astype(float)
        for v, p in special.items():
            pts[x.to_numpy() == v] = p
        pts[x.isna().to_numpy()] = missing if missing is not None else neutral
        out[f"pts_{feat}"] = pts.astype(int)

    out["score"] = out.sum(axis=1)
    s = card["scaling"]
    out["pd"] = 1 / (1 + np.exp((out["score"] - s["offset"]) / s["factor"]))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/cs-test.csv")
    ap.add_argument("--card", default="reports/scorecard.json")
    ap.add_argument("--output", default="reports/test_scores.csv")
    a = ap.parse_args()
    data = pd.read_csv(a.input, index_col=0)
    card = json.load(open(a.card))
    res = apply_scorecard(data, card)
    res.to_csv(a.output)
    print(f"Scored {len(res):,} applicants -> {a.output}")
    print(res["score"].describe().round(1).to_string())
