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
* The default call (``ps_model='logit'``, ``se_method='auto'``): estimate
  and standard error, 1e-8 relative. Observed 1.7e-13 and 7.5e-11. The
  standard-error bound leaves room for the convergence of the two logit
  fits (PSweight calls ``glm`` at its default epsilon of 1e-8).
* The estimate with R's own fitted scores handed over: 1e-10 relative.
* The bootstrap, which refits the score in every draw: a stochastic screen
  against PSweight's sandwich.

Conventions: PSweight's variance has no ``n / (n - 1)`` factor and neither
has ours; both use normal critical values.

Until 1.60.0 three things differed: every row was weighted by ``e (1 - e)``,
which does not balance the groups; the score was scikit-learn's ridge logit
(1.2% away here); the standard error was a bootstrap with the weights held
fixed (0.1139 in closed form on this panel against 0.0646).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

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
def test_default_call_matches_psweight(ref, panel, model):
    res = _fit(panel, MODELS[model], "logit")
    assert res.model_info["se_method"] == "sandwich"
    assert res.estimate == pytest.approx(ref[model]["estimate"], rel=1e-8)
    assert res.estimate == pytest.approx(
        ref[model]["muhat_treated"] - ref[model]["muhat_control"], rel=1e-8
    )
    assert res.se == pytest.approx(ref[model]["se_sandwich"], rel=1e-8)


def test_row_order_units_and_redundant_columns_do_not_matter(ref, panel):
    """The unit sums make the result free of row order; a copy of a
    covariate is left out and the scores stay the same."""
    shuffled = panel.sample(frac=1.0, random_state=3).assign(x3=lambda d: 2 * d["x1"])
    res = _fit(shuffled, ["x1", "x2", "x3"], "logit")
    assert res.estimate == pytest.approx(ref["x1_x2"]["estimate"], rel=1e-8)
    assert res.se == pytest.approx(ref["x1_x2"]["se_sandwich"], rel=1e-8)


def test_weighted_covariate_means_are_balanced_exactly(ref, panel):
    """The identity that needs the maximum-likelihood score: with the
    covariate in place of the outcome in the post period and zero before,
    the overlap-weighted contrast is the covariate imbalance, which is 0."""
    fake = panel.assign(y=np.where(panel["post"] == 1, panel["x1"], 0.0))
    res = _fit(fake, MODELS["x1_x2"], "logit")
    assert abs(res.estimate) < 1e-9 * panel["x1"].std()


@pytest.mark.parametrize("model", sorted(MODELS))
def test_estimate_matches_psweight_given_its_scores(ref, panel, model):
    res = _fit(panel, MODELS[model], _GivenScores(ref[model]["ps"]))
    assert res.estimate == pytest.approx(ref[model]["estimate"], rel=1e-10)


def test_bootstrap_refits_the_score(ref, panel):
    """Stochastic screen (S). A 400-draw bootstrap SE has a relative Monte
    Carlo SD of about 1 / sqrt(2 * 400) = 3.5%. The bound of 15% is above
    four of them and far from the 76% by which the fixed-weight SE
    (0.1139) exceeds the reference."""
    res = sp.overlap_weighted_did(
        panel,
        y="y",
        treat="treat",
        time="post",
        covariates=["x1", "x2"],
        id="id",
        se_method="bootstrap",
        n_boot=400,
    )
    assert res.model_info["n_boot_failed"] == 0
    assert res.se == pytest.approx(ref["x1_x2"]["se_sandwich"], rel=0.15)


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
