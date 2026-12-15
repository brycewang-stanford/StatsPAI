"""Screeners, pipelines, folds and importance vs R SuperLearner and sl3."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
DATA = pd.read_csv(FIX / "sl_tools.csv")
X, Y = DATA.filter(like="x"), DATA["y"]
REF = pd.read_csv(FIX / "sl_tools_r.csv").set_index(["case", "name"])["value"]


def _library():
    rank = sp.sl_screener("correlation_rank", n_keep=2)
    return [
        LinearRegression(),
        DummyRegressor(),
        make_pipeline(rank, LinearRegression()),
    ]


def _learner(folds):
    return sp.SuperLearner(library=_library(), fold_indices=folds, meta="nnls")


@pytest.mark.parametrize(
    "case, screener",
    [
        ("corP", dict()),
        ("corP_min", dict(threshold=1e-12)),
        ("corRank", dict(method="correlation_rank", n_keep=4)),
    ],
)
def test_screened_columns(case, screener):
    kept = sp.sl_screener(**screener).fit(X, Y).selected_
    assert kept.tolist() == np.flatnonzero(REF[case].loc[list(X)] == 1).tolist()


def test_ensemble_with_a_screener_on_given_folds():
    """Lrnr_sl with Lrnr_nnls(convex = TRUE): weights and CV risks."""
    sl = _learner(DATA["fold"].to_numpy()).fit(X, Y)
    who = ["glm", "mean", "screened"]
    # least squares in both; 1e-10 is the round-off of two LAPACK routes
    np.testing.assert_allclose(sl.weights_, REF["kfold_weight"][who], atol=1e-10)
    np.testing.assert_allclose(sl.cv_risks_, REF["kfold_risk"][who], rtol=1e-10)


def test_ensemble_on_rolling_origin_folds():
    """Rows validated several times, or never, enter the meta-learner stacked."""
    cv = sp.cv_folds(
        60, "rolling_origin", first_window=24, validation_size=8, gap=1, batch=5
    )
    sl = _learner(cv).fit(X, Y)
    who = ["glm", "mean", "screened"]
    np.testing.assert_allclose(sl.weights_, REF["rolling_weight"][who], atol=1e-10)
    assert sl.cv_preds_.shape == (sum(v.size for _, v in cv), 3)


def test_removal_importance():
    """sl3::importance(type = 'remove', fold_number = 'validation')."""
    tab = sp.sl_importance(_learner(DATA["fold"].to_numpy()), X, Y, by="remove")
    ref = REF["remove_difference"]
    assert tab["feature"].tolist() == ref.index.tolist()
    np.testing.assert_allclose(tab["importance"], ref, atol=1e-10)
