"""``sp.overlap_weighted_did`` against R ``PSweight`` (overlap weights).

Reference: ``_fixtures/overlap_did_R.json``, written by
``_fixtures/_generate_overlap_did_R.R`` (R 4.5.2, PSweight 2.1.2) on
``_fixtures/overlap_did_panel.csv`` (``_generate_overlap_did_data.py``): a
two-period panel of 400 units where treatment and the outcome trend both
depend on the covariates, so the weights matter (the unweighted 2x2 DiD is
2.01, the overlap-weighted one 1.05).

On a two-period panel the overlap-weighted DiD is the overlap-weighted
(ATO) contrast of the outcome change, which is what::

    PSweight(ps.formula = treat ~ x1 + x2, yname = "dy", weight = "overlap")

computes: treated units weighted by ``1 - e(X)``, controls by ``e(X)``.

What is compared
----------------
* The point estimate with a maximum-likelihood logit score, PSweight's
  model (``ps_model=LogisticRegression(C=np.inf)``): 1e-8 relative. Observed
  1.7e-13; the bound leaves room for scikit-learn's Newton solver stopping
  elsewhere on another BLAS.
* The point estimate with R's own fitted scores handed over: 1e-10
  relative (observed 1.7e-13, summation order only).
* The default score model is scikit-learn's ridge-penalised logit
  (``C = 1``), a documented convention: it is 1.2% from the reference here
  and is not asserted equal.

Not compared: the standard error. PSweight reports the M-estimation
sandwich that accounts for the estimated score (0.0646 here); StatsPAI
reports a bootstrap with the weights held fixed, which estimates the
fixed-weight variance (0.1139 in closed form on this panel) and is
conservative once the score is estimated. The bootstrap is checked against
that closed form as a stochastic screen.

Until 1.60.0 every row was weighted by ``e (1 - e)``, which does not
balance the groups; the last test is the known-truth case that separates
the two.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import statspai as sp

_FIX = Path(__file__).resolve().parent / "_fixtures"
MODELS = {"x1_x2": ["x1", "x2"], "x1": ["x1"]}


class _GivenScores:
    """A 'classifier' that returns scores fitted elsewhere, by unit id."""

    def __init__(self, scores: np.ndarray):
        self.scores = np.asarray(scores, dtype=float)

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = np.tile(self.scores, len(X) // len(self.scores))
        return np.column_stack([1.0 - p, p])


@pytest.fixture(scope="module")
def ref():
    return json.loads((_FIX / "overlap_did_R.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def panel(ref):
    d = pd.read_csv(_FIX / "overlap_did_panel.csv", float_precision="round_trip")
    # rows are stacked pre then post, units in the reference's order
    assert d["id"].to_numpy()[: len(ref["id"])].tolist() == ref["id"]
    return d


def _fit(panel, covariates, ps_model):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.overlap_weighted_did(
            panel,
            y="y",
            treat="treat",
            time="post",
            covariates=covariates,
            ps_model=ps_model,
            id="id",
        )


@pytest.mark.parametrize("model", sorted(MODELS))
def test_estimate_matches_psweight_with_an_ml_logit_score(ref, panel, model):
    logit = LogisticRegression(
        C=np.inf, tol=1e-13, max_iter=10000, solver="newton-cholesky"
    )
    res = _fit(panel, MODELS[model], logit)
    got = np.r_[logit.intercept_, logit.coef_.ravel()]
    np.testing.assert_allclose(got, ref[model]["ps_coef"], rtol=1e-7)
    assert res.estimate == pytest.approx(ref[model]["estimate"], rel=1e-8)
    assert res.estimate == pytest.approx(
        ref[model]["muhat_treated"] - ref[model]["muhat_control"], rel=1e-8
    )


@pytest.mark.parametrize("model", sorted(MODELS))
def test_estimate_matches_psweight_given_its_scores(ref, panel, model):
    res = _fit(panel, MODELS[model], _GivenScores(ref[model]["ps"]))
    assert res.estimate == pytest.approx(ref[model]["estimate"], rel=1e-10)


def test_bootstrap_se_estimates_the_fixed_weight_variance(ref, panel):
    """Stochastic screen (S). With the weights fixed, the estimator is a
    difference of two Hajek means of dy and its variance is the sum of
    squared influence terms. A 200-draw bootstrap SE has a relative Monte
    Carlo SD of about 1 / sqrt(2 * 200) = 5%; the screen allows 15%."""
    scores = np.asarray(ref["x1_x2"]["ps"])
    res = _fit(panel, MODELS["x1_x2"], _GivenScores(scores))
    pre = panel[panel["post"] == 0].set_index("id")
    post = panel[panel["post"] == 1].set_index("id")
    dy = (post["y"] - pre["y"]).to_numpy()
    t = pre["treat"].to_numpy()
    w = np.where(t == 1, 1.0 - scores, scores)
    m1 = np.sum((w * dy)[t == 1]) / w[t == 1].sum()
    m0 = np.sum((w * dy)[t == 0]) / w[t == 0].sum()
    psi = np.where(
        t == 1, w * (dy - m1) / w[t == 1].sum(), -w * (dy - m0) / w[t == 0].sum()
    )
    assert res.estimate == pytest.approx(m1 - m0, rel=1e-12)
    assert res.se == pytest.approx(float(np.sqrt(np.sum(psi**2))), rel=0.15)


def test_recovers_a_constant_effect_when_trends_depend_on_x():
    """Known truth. The effect is 1.5 for everyone and the trend is 0.3 + x,
    with x driving treatment: only weights that balance x across the groups
    recover 1.5. Weighting every row by e (1 - e) returns about 2.12."""
    rng = np.random.default_rng(1)
    n = 20000
    x = rng.normal(size=n)
    t = rng.binomial(1, 1.0 / (1.0 + np.exp(-1.2 * x)))
    y0 = x + rng.normal(size=n)
    y1 = y0 + 0.3 + 1.0 * x + 1.5 * t + rng.normal(size=n)
    df = pd.DataFrame(
        {
            "id": np.tile(np.arange(n), 2),
            "post": np.repeat([0, 1], n),
            "treat": np.tile(t, 2),
            "x": np.tile(x, 2),
            "y": np.concatenate([y0, y1]),
        }
    )
    res = sp.overlap_weighted_did(
        df, y="y", treat="treat", time="post", covariates=["x"], id="id"
    )
    # se is about 0.019; the old weights were 30 standard errors away
    assert abs(res.estimate - 1.5) < 4 * res.se
    assert res.se < 0.03
