"""Influence-function mediation estimators against R packages.

``_fixtures/mediation_dml.csv`` is synthetic; R 4.5.2 wrote
``mediation_dml_r.csv`` (medshift 0.1.4, medoutcon 0.2.5, causalweight 1.1.6;
generator beside them).

* medshift ran with GLM learners on folds that are stored in the CSV, so the
  comparison is deterministic.
* medDML (cross-fitted lasso) and medoutcon (five random folds) draw their
  own splits and, for medDML, its own penalty. The same estimand on the same
  rows must agree to a fraction of a standard error: the bound is half of
  one, and the standard errors agree within 15%.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
C = ["x1", "x2"]


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(FIX / "mediation_dml.csv")


@pytest.fixture(scope="module")
def ref():
    t = pd.read_csv(FIX / "mediation_dml_r.csv")
    return {(r.case, str(r.what)): (r.estimate, r.se) for r in t.itertuples()}


def test_shifted_mean_matches_medshift_on_the_same_folds(df, ref):
    r = sp.mediate_shift(
        df,
        "y",
        "d",
        ["m1", "m2"],
        C,
        delta=[0.5, 3],
        fold_indices=df["fold"],
        interaction=False,  # medshift's GLM outcome model has main effects
        normalize=True,
    )
    means = r.model_info["means"].set_index("delta")
    n = len(df)
    for delta, key in ((0.5, "0.5"), (3.0, "3")):
        est, se = ref["medshift", key]
        # R's glm stops at a deviance change of 1e-8: agreement to 1e-7
        assert means.loc[delta, "mediators_observed"] == pytest.approx(est, rel=1e-7)
        # medshift divides the variance by n - 1
        ours = means.loc[delta, "se_mediators_observed"] * np.sqrt(n / (n - 1))
        assert ours == pytest.approx(se, rel=1e-6)


def _agree(row, ref_est, ref_se):
    assert abs(row["estimate"] - ref_est) < 0.5 * ref_se
    assert row["se"] == pytest.approx(ref_se, rel=0.15)


def test_natural_effects_agree_with_meddml(df, ref):
    from sklearn.linear_model import LassoCV, LogisticRegression

    r = sp.mediate_mr(
        df,
        "y",
        "d",
        ["m1", "m2"],
        C,
        outcome_learner=LassoCV(cv=3),
        treat_learner=LogisticRegression(),
        n_folds=3,
    ).detail.set_index("effect")
    # NIE sets the treatment to one, NDE sets the mediators to their values
    # without treatment
    _agree(r.loc["NIE"], *ref["medDML", "indir.treat"])
    _agree(r.loc["NDE"], *ref["medDML", "dir.control"])
    _agree(r.loc["TE"], *ref["medDML", "total"])


def test_interventional_effects_agree_with_medoutcon(df, ref):
    r = sp.mediate_mr(
        df, "y", "d", "m2", C, post_confounders=["l"], n_folds=5
    ).detail.set_index("effect")
    _agree(r.loc["IDE"], *ref["medoutcon", "direct"])
    _agree(r.loc["IIE"], *ref["medoutcon", "indirect"])
