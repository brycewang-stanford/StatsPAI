"""sp.optimal_rule(estimator='onestep') vs R polle 1.6.7, same folds."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
DATA = pd.read_csv(FIX / "optimal_rule.csv")
REF = pd.read_csv(FIX / "optimal_rule_r.csv").set_index(["case", "name"])["value"]
LINEAR = dict(
    outcome_learner="linear",
    propensity_learner="linear",
    blip_learner="linear",
    inner_folds=1,  # polle predicts the scores of the rule in sample (L = 1)
    estimator="onestep",
    propensity_bounds=(1e-9, 1 - 1e-9),
)


@pytest.mark.parametrize(
    "case, arms, extra",
    [
        ("binary_in_sample", 2, dict(n_folds=1)),
        ("binary_cross_fit", 2, {}),
        ("binary_only_x", 2, dict(rule_covariates=["x"])),
        # g_empir: the arm shares of the training folds
        (
            "three_cross_fit",
            3,
            dict(propensity_learner=DummyClassifier(strategy="prior")),
        ),
    ],
)
def test_value_of_the_rule(case, arms, extra):
    folds = DATA.get(f"fold_{case}")
    r = sp.optimal_rule(
        DATA,
        f"y{arms}",
        f"a{arms}",
        ["x", "z"],
        fold_indices=None if folds is None else folds.to_numpy(),
        **{**LINEAR, **extra},
    )
    n = len(DATA)
    # 2e-9: glm's IRLS stops at a deviance change of 1e-8, our logit at 1e-10
    assert r.estimate == pytest.approx(REF[case, "value"], rel=2e-9)
    # polle divides the sum of squares by n, sp. by n - 1
    assert r.se * np.sqrt((n - 1) / n) == pytest.approx(REF[case, "se"], rel=2e-9)
