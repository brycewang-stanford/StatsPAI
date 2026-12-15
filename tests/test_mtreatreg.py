"""``sp.mtreatreg``: structure of the estimator and refused calls."""

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import (
    ColumnNotFound,
    ConvergenceFailure,
    ConvergenceWarning,
    DataInsufficient,
    MethodIncompatibility,
)

T = "m ~ x + z"


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(4)
    n = 2500
    x, z, l1, l2 = rng.normal(size=(4, n))
    u = np.column_stack([np.zeros(n), 0.4 * x + 0.9 * z + l1, 0.3 - 0.7 * z + l2])
    m = np.argmax(u + rng.gumbel(size=(n, 3)), axis=1)
    y = 1 + 0.5 * x + np.array([0, 0.8, -0.5])[m] + 0.6 * l1 - 0.4 * l2
    y = y + 0.8 * rng.normal(size=n)
    return pd.DataFrame(
        {
            "x": x,
            "z": z,
            "m": m,
            "y": y,
            "name": np.array(["none", "basic", "full"])[m],
            "c": rng.poisson(np.exp(0.2 * y)),
            "two": (m > 0).astype(int),
            "w": np.repeat([1, 2], n // 2),
        }
    )


@pytest.fixture(scope="module")
def fit(df):
    return sp.mtreatreg("y ~ x", df, mtreat=T, family="gaussian", base_value=0)


def test_effects_are_recovered_where_least_squares_is_biased(df, fit):
    ols = sp.regress("y ~ x + C(m)", df).params
    for j, truth, at in ((1, 0.8, "C(m)[T.1]"), (2, -0.5, "C(m)[T.2]")):
        name = f"y:m[{j}]"
        assert abs(fit.params[name] - truth) < 3.5 * fit.std_errors[name]
        assert abs(ols[at] - truth) > 0.2
    assert fit.params["/lambda[1]"] == pytest.approx(0.6, abs=0.25)


def test_gaussian_effects_are_the_coefficients(fit):
    po = fit.predict("po")
    mean = po.mean().to_numpy()
    assert mean[1] - mean[0] == pytest.approx(fit.params["y:m[1]"], rel=1e-10)
    assert mean[2] - mean[0] == pytest.approx(fit.params["y:m[2]"], rel=1e-10)
    me = fit.margins("m")
    assert me["estimate"].tolist() == pytest.approx(
        [fit.params["y:m[1]"], fit.params["y:m[2]"]], rel=1e-8
    )
    assert me["std_error"].tolist() == pytest.approx(
        [fit.std_errors["y:m[1]"], fit.std_errors["y:m[2]"]], rel=1e-6
    )


def test_choice_probabilities_sum_to_one(df, fit):
    pr = fit.predict("pr").to_numpy()
    np.testing.assert_allclose(pr.sum(axis=1), 1, rtol=1e-12)
    share = df["m"].value_counts(normalize=True).sort_index().to_numpy()
    np.testing.assert_allclose(pr.mean(axis=0), share, atol=0.02)


def test_string_categories_are_the_same_model(df, fit):
    other = sp.mtreatreg(
        "y ~ x", df, mtreat="name ~ x + z", family="gaussian", base_value="none"
    )
    assert other.loglik == pytest.approx(fit.loglik, rel=1e-10)
    assert other.params["y:name[basic]"] == pytest.approx(
        fit.params["y:m[1]"], abs=1e-5
    )


def test_vanishing_residual_variance_is_never_silent(df):
    """Against base 1 the two factors of this design are correlated, which the
    model excludes: the likelihood drives the residual variance to zero. The
    search either stops there with a warning or reports the failure."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        with pytest.raises(
            (ConvergenceFailure, ConvergenceWarning),
            match=r"residual variance of 'y'|var\(e\.y\)",
        ):
            sp.mtreatreg(
                "y ~ x",
                df.head(1200),
                mtreat=T,
                family="gaussian",
                base_value=1,
                maxiter=30,
                intpoints=5,
            )


def test_simulated_likelihood_approaches_the_quadrature(df, fit):
    few, many = (
        sp.mtreatreg(
            "y ~ x",
            df.head(600),
            mtreat=T,
            family="gaussian",
            base_value=0,
            method="simulated",
            draws=r,
        ).loglik
        for r in (10, 100)
    )
    exact = sp.mtreatreg(
        "y ~ x",
        df.head(600),
        mtreat=T,
        family="gaussian",
        base_value=0,
        intpoints=11,
    ).loglik
    assert abs(many - exact) < abs(few - exact)


@pytest.mark.parametrize(
    "kw, error, text",
    [
        ({"family": "beta"}, MethodIncompatibility, "family"),
        ({"method": "mcmc"}, MethodIncompatibility, "quadrature"),
        ({"method": "simulated", "draws": 1}, MethodIncompatibility, "draws"),
        ({"mtreat": "nope ~ x"}, ColumnNotFound, "nope"),
        ({"mtreat": "two ~ x + z"}, DataInsufficient, "three or more"),
        ({"formula": "y ~ x + m"}, MethodIncompatibility, "already"),
        ({"alpha": 0}, MethodIncompatibility, "alpha"),
    ],
)
def test_refused_calls(df, kw, error, text):
    options = {"formula": "y ~ x", "mtreat": T, "family": "gaussian", **kw}
    with pytest.raises(error, match=text):
        sp.mtreatreg(data=df, **options)


def test_refused_predictions(fit):
    with pytest.raises(MethodIncompatibility, match="type must be"):
        fit.predict("median")
    with pytest.raises(ColumnNotFound, match="nope"):
        fit.margins("nope")
