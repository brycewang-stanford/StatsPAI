"""Options of ``sp.optimal_rule`` against R.

``_fixtures/_generate_opt27_optimal_rule.R`` on ``opt27_tmle_curves.csv``. In
sample the numbers are R polle's (``maximize``, ``budget``, ``min_propensity``,
known ``propensity``). polle has no weights, clusters or TMLE, so those cases are
composed from ``lm`` / ``glm`` / ``survey::svymean``; the generator stops unless
the composition equals polle where both apply.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "opt27_optimal_rule_R.json").read_text(encoding="utf-8"))
DATA = pd.read_csv(FX / "opt27_tmle_curves.csv")
# least squares and converged logits on both sides
TOL = 1e-8


def _fit(y="y2", a="a2", **options):
    kw = dict(
        outcome_learner="linear",
        propensity_learner="linear",
        blip_learner="linear",
        inner_folds=1,
        propensity_bounds=(0.0, 1.0),
        n_folds=1,
    )
    kw.update(options)
    return sp.optimal_rule(DATA, y, a, ["x", "z"], **kw)


@pytest.mark.parametrize(
    "case, options",
    [
        ("minimize", dict(maximize=False)),
        ("budget", dict(budget=0.25)),
        ("min_propensity", dict(min_propensity=0.45)),
        ("propensity", dict(y="y", a="ak", propensity=DATA["pk"])),
    ],
)
def test_polle(case, options):
    fit, ref = _fit(estimator="onestep", **options), R[case]["polle"]
    treated = fit.model_info["share_treated"]
    np.testing.assert_allclose(fit.estimate, ref["value"], rtol=TOL)
    # polle counts the arm "1"
    np.testing.assert_allclose(treated, ref["treated"], rtol=TOL)
    if case != "budget":  # polle's variance ignores that the budget binds
        np.testing.assert_allclose(fit.se, ref["se"], rtol=TOL)


@pytest.mark.parametrize("estimator", ["onestep", "tmle"])
@pytest.mark.parametrize(
    "case, options",
    [
        ("plain", {}),
        ("minimize", dict(maximize=False)),
        ("binary", dict(y="b2")),
        ("budget", dict(budget=0.25)),
        ("budget_minimize_reference", dict(budget=0.2, maximize=False, reference=1)),
        ("weights", dict(weights="wt")),
        ("cluster", dict(cluster="cl")),
        ("budget_weights_cluster", dict(budget=0.3, weights="wt", cluster="cl")),
        ("min_propensity", dict(min_propensity=0.45)),
        ("min_propensity_budget", dict(min_propensity=0.45, budget=0.15)),
        ("propensity", dict(y="y", a="ak", propensity=DATA["pk"])),
        (
            "propensity_weights_budget",
            dict(y="y", a="ak", propensity=DATA["pk"], weights="wt", budget=0.3),
        ),
    ],
)
def test_cross_fitted(case, options, estimator):
    ref = R[f"{case}_{estimator}"]
    fit = _fit(estimator=estimator, fold_indices=DATA["fold"], **options)
    got = fit.detail.set_index("parameter")
    want = pd.DataFrame(ref["table"]).set_index("parameter").loc[got.index]
    np.testing.assert_allclose(got["estimate"], want["estimate"], rtol=TOL)
    np.testing.assert_allclose(got["se"], want["se"], rtol=TOL)
    np.testing.assert_allclose(
        fit.model_info["share_treated"], ref["treated"], rtol=TOL
    )


@pytest.mark.parametrize("reference", [None, "none", "mix"])
def test_three_arms_do_not_depend_on_the_reference(reference):
    """Without a budget the best arm is the best arm (polle, type = 'drql')."""
    fit = _fit(
        y="y3",
        a="a3",
        estimator="onestep",
        propensity_learner=DummyClassifier(strategy="prior"),
        reference=reference,
    )
    np.testing.assert_allclose(fit.estimate, R["three_arms"]["value"], rtol=TOL)
    np.testing.assert_allclose(fit.se, R["three_arms"]["se"], rtol=TOL)
