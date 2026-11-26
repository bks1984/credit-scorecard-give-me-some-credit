import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scorecard import (FeatureBinner, Scorecard, ScorecardScaler, WoETransformer,  # noqa: E402
                       fit_logit, gini, ks_stat, psi)
from score_applicants import apply_scorecard  # noqa: E402


@pytest.fixture(scope="module")
def synthetic():
    rng = np.random.default_rng(0)
    n = 20_000
    util = rng.uniform(0, 1.2, n)
    age = rng.integers(21, 80, n).astype(float)
    late = rng.poisson(0.3, n).astype(float)
    late[rng.random(n) < 0.003] = 98
    income = rng.lognormal(8.5, 0.5, n)
    income[rng.random(n) < 0.15] = np.nan
    logit = -3 + 2.5 * util - 0.03 * (age - 45) + 0.8 * np.minimum(late, 5)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    X = pd.DataFrame({"util": util, "age": age, "late": late, "income": income})
    return X, pd.Series(y)


def test_bad_rate_is_monotonic(synthetic):
    X, y = synthetic
    b = FeatureBinner("util", max_bins=8).fit(X["util"], y)
    rates = b.table_["bad_rate"].to_numpy()
    assert np.all(np.diff(rates) >= 0)
    assert b.iv_ > 0.1


def test_missing_and_special_bins(synthetic):
    X, y = synthetic
    w = WoETransformer(special_values={"late": (98,)}).fit(X, y)
    assert "Missing" in set(w.binners_["income"].table_["bin"])
    assert "Special=98" in set(w.binners_["late"].table_["bin"])
    assert not w.transform(X).isna().any().any()


def test_scaling_anchor_points():
    s = ScorecardScaler(base_score=600, base_odds=50, pdo=20)
    # score at odds 50 == 600, at odds 100 == 620
    assert s.offset + s.factor * math.log(50) == pytest.approx(600)
    assert s.offset + s.factor * math.log(100) == pytest.approx(620)


def test_scorecard_matches_model_and_json_export(synthetic, tmp_path):
    X, y = synthetic
    w = WoETransformer(special_values={"late": (98,)}).fit(X, y)
    lr, feats = fit_logit(w.transform(X), y)
    assert all(c < 0 for c in lr.coef_[0])
    sc = Scorecard(w, lr, feats)
    score = sc.score(X)
    # points-based score must rank like the model PD (rounding aside)
    p = sc.predict_pd(X)
    assert np.corrcoef(score, np.log((1 - p) / p))[0, 1] > 0.99
    assert gini(y, -score) > 0.3 and ks_stat(y, -score) > 0.2

    import json
    path = tmp_path / "card.json"
    sc.to_json(path)
    res = apply_scorecard(X, json.load(open(path)))
    np.testing.assert_array_equal(res["score"].to_numpy(), score)


def test_psi_identical_is_zero():
    a = np.random.default_rng(1).normal(size=5000)
    assert psi(a, a) == pytest.approx(0, abs=1e-9)
    assert psi(a, a + 1) > 0.25
