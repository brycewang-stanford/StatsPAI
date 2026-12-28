"""Options of the penalised models and of the subset search against R.

``_fixtures/_generate_opt27_selection.R`` (glmnet, leaps) on
``_fixtures/penalised_R_data.csv``. R ``gamlr`` and ``distrom`` are not
installed; at ``gamma=0`` their model is the lasso of ``glmnet``, and with
``gamma > 0`` a sequence of lassos with the weights of the step before.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
REF = json.loads((FIX / "opt27_selection_R.json").read_text(encoding="utf-8"))
X = [f"x{j}" for j in range(1, 11)]
COUNTS = [f"c{j}" for j in range(1, 7)]
OUTCOME = {"gaussian": "yg", "binomial": "yb", "poisson": "yp"}


def _data() -> pd.DataFrame:
    d = pd.read_csv(FIX / "penalised_R_data.csv", encoding="utf-8")
    d["off"] = np.log(1 + np.arange(1, len(d) + 1) % 5) / 2 + d["x3"] / 4
    return d


def _same(intercept, slopes, ref, tol=1e-9) -> None:
    want = np.r_[ref["intercept"], ref["beta"]]
    got = np.r_[intercept, slopes]
    np.testing.assert_array_equal(got == 0, want == 0)
    np.testing.assert_allclose(got, want, rtol=0, atol=tol * np.abs(want).max())


@pytest.mark.parametrize("rule", ["aicc", "min", "1se"])
@pytest.mark.parametrize("family", sorted(OUTCOME))
def test_gamma_lasso_with_an_offset(family, rule):
    ref = REF["offset"][family]
    fit = sp.gamma_lasso(
        _data(),
        OUTCOME[family],
        X,
        family=family,
        offset="off",
        n_lambda=30,
        lambda_min_ratio=0.05,
        select=rule,
        foldid="fold",
    )
    want = ref["se1" if rule == "1se" else rule]
    assert len(fit.path) == ref["n_lambda"] == 30
    assert fit.path["lambda"].iloc[-1] == pytest.approx(ref["last"], rel=1e-10)
    assert fit.penalty == pytest.approx(want["lambda"], rel=1e-10)
    _same(fit.intercept, fit.params, want)
    if rule != "aicc":
        np.testing.assert_allclose(fit.path["cvm"], ref["cvm"], rtol=1e-9)
        np.testing.assert_allclose(fit.path["cvsd"], ref["cvsd"], rtol=1e-8)


@pytest.mark.parametrize("rule", ["min", "1se"])
@pytest.mark.parametrize("family", sorted(OUTCOME))
def test_gamma_lasso_with_an_offset_and_a_concave_penalty(family, rule):
    ref = REF["gamma2"][family]
    fit = sp.gamma_lasso(
        _data(),
        OUTCOME[family],
        X,
        gamma=2.0,
        family=family,
        offset="off",
        n_lambda=30,
        lambda_min_ratio=0.05,
        select=rule,
        foldid="fold",
    )
    want = ref["se1" if rule == "1se" else rule]
    assert fit.penalty == pytest.approx(want["lambda"], rel=1e-10)
    _same(fit.intercept, fit.params, want, tol=1e-8)
    np.testing.assert_allclose(fit.path["cvm"], ref["cvm"], rtol=1e-8)
    np.testing.assert_allclose(fit.path["cvsd"], ref["cvsd"], rtol=1e-7)


def test_dmr_with_an_offset_in_place_of_the_row_total():
    fit = sp.dmr(_data(), COUNTS, X, offset="off", n_lambda=30, lambda_min_ratio=0.05)
    slopes = fit.params.loc[X] if X[0] in fit.params.index else fit.params[X].T
    for name, ref in zip(COUNTS, REF["dmr"]):
        assert fit.penalty[name] == pytest.approx(ref["lambda"], rel=1e-10)
        _same(fit.intercept[name], slopes[name], ref)


@pytest.mark.parametrize("rule", ["min", "1se"])
@pytest.mark.parametrize("family", ["gaussian", "binomial"])
def test_glmnet_path_ratio(family, rule):
    ref = REF["cv"][family]
    fit = sp.glmnet(
        _data(),
        OUTCOME[family],
        X,
        family=family,
        rule=rule,
        foldid="fold",
        n_lambda=40,
        lambda_min_ratio=0.05,
    )
    want = ref["se1" if rule == "1se" else rule]
    assert len(fit.path) == ref["n_lambda"]
    assert fit.path["lambda"].iloc[-1] == pytest.approx(ref["last"], rel=1e-10)
    assert fit.penalty == pytest.approx(want["lambda"], rel=1e-10)
    # both descents stop within 1e-9 or so of the optimum
    _same(fit.intercept, fit.params, want, tol=1e-8)
    np.testing.assert_allclose(fit.cv["cvm"], ref["cvm"], rtol=1e-8)
    np.testing.assert_allclose(fit.cv["cvsd"], ref["cvsd"], rtol=1e-8)


@pytest.mark.parametrize("n_folds", [4, 7])
def test_n_folds_only_draws_the_folds(n_folds):
    """The folds drawn with ``seed``, given back as ``foldid=``."""
    d = _data()
    labels = np.random.default_rng(3).permutation(np.arange(len(d)) % n_folds)
    kw = dict(select="min", n_lambda=20)
    a = sp.gamma_lasso(d, "yg", X, n_folds=n_folds, seed=3, **kw)
    b = sp.gamma_lasso(d, "yg", X, foldid=labels, **kw)
    np.testing.assert_allclose(a.path["cvm"], b.path["cvm"], rtol=1e-12)
    assert len(np.unique(labels)) == n_folds
    c = sp.glmnet(d, "yg", X, n_folds=n_folds, seed=3, n_lambda=20)
    e = sp.glmnet(d, "yg", X, foldid=labels, n_lambda=20)
    np.testing.assert_allclose(c.cv["cvm"], e.cv["cvm"], rtol=1e-12)


@pytest.mark.parametrize("name", ["gamma_lasso", "dmr", "glmnet"])
def test_the_optimum_does_not_depend_on_the_stopping_rule(name):
    d = _data()
    if name == "gamma_lasso":
        fits = [
            sp.gamma_lasso(d, "yp", X, family="poisson", tol=t, max_iter=m)
            for t, m in ((1e-8, 100_000), (1e-13, 1_000_000))
        ]
    elif name == "dmr":
        fits = [
            sp.dmr(d, COUNTS, X, tol=t, max_iter=m)
            for t, m in ((1e-8, 100_000), (1e-13, 1_000_000))
        ]
    else:
        fits = [
            sp.glmnet(d, "yb", X, family="binomial", foldid="fold", max_iter=m)
            for m in (100_000, 1_000_000)
        ]
    a, b = (np.asarray(f.params, float) for f in fits)
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-6 * np.abs(b).max())


def test_best_subset_up_to_two_regressors():
    ref = REF["subsets"]
    d = _data()
    fit = sp.best_subset(d, "yg", X, max_vars=2)
    assert fit.history["size"].tolist() == [1, 2]
    for ours, theirs in zip(fit.history["variables"], ref["which"]):
        assert sorted(ours) == sorted(np.atleast_1d(theirs))
    np.testing.assert_allclose(fit.history["rss"], ref["rss"], rtol=1e-10)
    np.testing.assert_allclose(fit.history["adj_r_squared"], ref["adjr2"], rtol=1e-10)
    np.testing.assert_allclose(fit.history["cp"], ref["cp"], rtol=1e-8)
    np.testing.assert_allclose(np.diff(fit.history["bic"]), ref["dbic"], rtol=1e-9)
    np.testing.assert_allclose(np.diff(fit.history["aic"]), ref["daic"], rtol=1e-9)
    # without the limit a larger model wins
    assert len(sp.best_subset(d, "yg", X).selected) == ref["full_bic_size"] > 2
    assert len(fit.selected) == 2
    for name in fit.selected:
        assert fit.coefficients[name] == pytest.approx(ref["coef"][name], rel=1e-10)
