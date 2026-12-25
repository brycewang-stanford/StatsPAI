"""Matching and weighting names that lead to the same estimator: equal
numbers. The estimators are compared with R and Stata in
``tests/reference_parity``.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "reference_parity/_fixtures"
X = ["x1", "x2", "x3"]


@pytest.fixture(scope="module")
def d():
    return pd.read_csv(FX / "option_values_matching.csv")


def _numbers(fit):
    for name in ("estimate", "ate", "att"):
        est = getattr(fit, name, None)
        if est is not None:
            break
    se = getattr(fit, "se", getattr(fit, "att_se", None))
    return float(est), float("nan" if se is None else se)


ROUTES = [
    (("ebalance", "entropy_balancing", "entropy"), "ebalance", {}),
    (("cbps",), "cbps", dict(seed=1)),
    (("sbw", "stable_balancing"), "sbw", dict(delta=0.05)),
    (
        ("overlap", "overlap_weights", "ow"),
        "overlap_weights",
        dict(n_bootstrap=20, seed=1),
    ),
    (("genmatch", "genetic"), "genmatch", dict(population_size=8, generations=2)),
    (("optimal", "optimal_match"), "optimal_match", dict(metric="euclidean")),
    (("cardinality", "cardinality_match"), "cardinality_match", {}),
    (("full", "full_match", "fullmatch"), "full_match", {}),
]


@pytest.mark.parametrize("names,direct,options", ROUTES, ids=[r[1] for r in ROUTES])
def test_match_method_is_the_named_function(d, names, direct, options):
    fn = getattr(sp, direct)
    if direct in ("optimal_match", "cardinality_match"):
        want = fn(d, treatment="t", outcome="y", covariates=X, **options)
    else:
        want = fn(d, y="y", treat="t", covariates=X, **options)
    for name in names:
        got = sp.match(d, y="y", treat="t", covariates=X, method=name, **options)
        assert _numbers(got) == pytest.approx(_numbers(want), rel=1e-12, nan_ok=True)


@pytest.mark.parametrize(
    "names",
    [
        ("stratify", "stratification", "subclass", "subclassification"),
        ("cem", "coarsened_exact"),
        ("llr", "local_linear", "local_linear_regression"),
        ("nnmatch", "teffects_nnmatch"),
    ],
    ids=lambda names: names[0],
)
def test_match_spellings(d, names):
    fits = [
        _numbers(sp.match(d, y="y", treat="t", covariates=X, method=name))
        for name in names
    ]
    # (the bootstrap standard error of "llr" takes no seed)
    k = 1 if names[0] == "llr" else 2
    assert all(np.array_equal(f[:k], fits[0][:k], equal_nan=True) for f in fits)


@pytest.mark.parametrize("method", ["nn", "nearest", "psm", "stratify", "cem"])
def test_psm_is_match(d, method):
    canon = {"nn": "nearest", "psm": "nearest"}.get(method, method)
    a = sp.psm(d, y="y", d="t", X=X, method=method)
    b = sp.match(d, y="y", treat="t", covariates=X, method=canon, distance="propensity")
    assert _numbers(a) == _numbers(b)


@pytest.mark.parametrize(
    "estimand,denominator",
    [("ATE", "pooled"), ("ATT", "treated"), ("ATC", "control")]
    + [("ATO", "weighted"), ("ATM", "weighted")],
)
def test_bal_tab_estimand_names_a_denominator(d, estimand, denominator):
    w = np.linspace(0.5, 1.5, len(d))
    a = sp.bal_tab(d, "t", X, weights=w, estimand=estimand).table
    b = sp.bal_tab(d, "t", X, weights=w, s_d_denom=denominator).table
    pd.testing.assert_frame_equal(a, b)
    same = sp.bal_tab(d, "t", X, weights=w, estimand=estimand, treat_type="binary")
    pd.testing.assert_frame_equal(a, same.table)


@pytest.mark.parametrize("estimand,focal", [("ATT", 1), ("ATC", 0)])
def test_weightit_focal_and_type_of_a_binary_treatment(d, estimand, focal):
    a = sp.weightit(d, "t", X, estimand=estimand).weights
    b = sp.weightit(d, "t", X, estimand=estimand, focal=focal, treat_type="binary")
    np.testing.assert_array_equal(a, b.weights)


def test_weightit_continuous_type_is_read_from_the_column(d):
    where = dict(treat="x3", covariates=["x1", "x2"], method="ebal")
    a = sp.weightit(d, treat_type="continuous", **where)
    b = sp.weightit(d, **where)
    np.testing.assert_array_equal(a.weights, b.weights)


@pytest.mark.parametrize("estimand", ["att", "atc", "ate"])
def test_sbw_entropy_weights_satisfy_the_first_order_conditions(d, estimand):
    # log w is linear in the covariates whose constraint binds; no weight can
    # be moved without leaving the balance region or raising the objective
    fit = sp.sbw(
        d,
        treat="t",
        covariates=X,
        estimand=estimand,
        objective="entropy",
        delta=0.05,
        y="y",
    )
    arms = {"att": (0,), "atc": (1,), "ate": (0, 1)}[estimand]
    for arm in arms:
        rows = (d.t == arm).to_numpy()
        lw = np.log(fit.weights[rows])
        Z = np.column_stack([np.ones(rows.sum()), d.loc[rows, X]])
        resid = lw - Z @ np.linalg.lstsq(Z, lw, rcond=None)[0]
        assert np.abs(resid).max() < 1e-8 * max(1.0, np.abs(lw).max())
