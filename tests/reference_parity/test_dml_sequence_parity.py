"""``sp.dml_sequence`` against R causalweight and ltmle on the same rows.

``_fixtures/_generate_dml_sequence.R`` wrote the data (synthetic) and the
results. causalweight::dyntreatDML 1.1.6 cross-fits a lasso on its own random
folds; ltmle 1.3-0 targets the same parameter with GLMs. Neither is the same
arithmetic, so the agreement required is a fraction of the sampling error: a
quarter of a standard error for the estimates, 5% for the standard errors.
"""

from pathlib import Path

import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
X = [["x0", "z0"], ["x1", "z1"]]


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(FIX / "dml_sequence.csv")


@pytest.fixture(scope="module")
def ref():
    return pd.read_csv(FIX / "dml_sequence_r.csv").set_index("case")


def _agree(r, row):
    t = r.detail["estimate"].to_numpy()
    assert abs(r.estimate - row["effect"]) < 0.25 * row["se"]
    assert r.se == pytest.approx(row["se"], rel=0.05)
    assert abs(t[0] - row["mean_treat"]) < 0.25 * row["se"]
    assert abs(t[1] - row["mean_control"]) < 0.25 * row["se"]


def test_cross_fitted_lasso_agrees_with_dyntreatdml(df, ref):
    from sklearn.linear_model import LassoCV, LogisticRegression

    r = sp.dml_sequence(
        df,
        "y",
        ["d1", "d2"],
        X,
        outcome_learner=LassoCV(cv=3),
        treat_learner=LogisticRegression(),
        n_folds=3,
    )
    assert r.model_info["n_trimmed"] == ref.loc["dyntreatDML", "n_trimmed"] == 0
    _agree(r, ref.loc["dyntreatDML"])


def test_working_models_agree_with_ltmle(df, ref):
    _agree(sp.dml_sequence(df, "y", ["d1", "d2"], X), ref.loc["ltmle"])
