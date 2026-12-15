"""``sp.rcal``, ``sp.qvf`` and ``sp.cme``: closed forms and refused calls."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import multivariate_normal

import statspai as sp
from statspai.exceptions import (
    ColumnNotFound,
    IdentificationFailure,
    MethodIncompatibility,
)

BOTH = {"x": ["w1", "w2"]}


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(21)
    n = 1500
    z = rng.normal(size=n)
    xt = 0.5 * z + rng.normal(size=n)
    u = 0.7 * rng.normal(size=(3, n))
    eta = 0.2 + 0.6 * xt - 0.3 * z
    return pd.DataFrame(
        {
            "z": z,
            "w1": xt + u[0],
            "w2": xt + u[1],
            "iv": xt + u[2],
            "iv2": 0.5 * xt + rng.normal(size=n),
            "y": eta + rng.normal(size=n),
            "c": rng.poisson(np.exp(eta)),
            "g": np.arange(n) % 50,
        }
    )


def _slopes(fit):
    return fit.params[["x", "z"]].to_numpy()


def test_calibration_removes_attenuation(df):
    for y, family in (("y", "gaussian"), ("c", "poisson")):
        fit = sp.rcal(f"{y} ~ x + z", df, measurements=BOTH, family=family)
        z = (_slopes(fit) - [0.6, -0.3]) / fit.std_errors[["x", "z"]].to_numpy()
        assert np.abs(z).max() < 3.5
        naive = fit.model_info["naive_params"]["x"]
        assert naive < 0.54 < fit.params["x"]


def test_linear_calibration_with_known_variance_is_eivreg(df):
    """One measurement, a linear model: the moment correction in closed form
    ``(S - Suu)^{-1} Sxy`` up to the n - 1 of the covariance matrix."""
    fit = sp.rcal("y ~ x + z", df, measurements={"x": "w1"}, error_cov=0.49)
    S = np.cov(df[["w1", "z", "y"]].to_numpy().T)
    A = S[:2, :2] - np.diag([0.49, 0.0])
    np.testing.assert_allclose(_slopes(fit), np.linalg.solve(A, S[:2, 2]), rtol=1e-8)


def test_no_error_is_the_ordinary_glm(df):
    d = df.assign(v=df["w1"])
    fit = sp.rcal("c ~ x + z", d, measurements={"x": ["w1", "v"]}, family="poisson")
    ref = sp.poisson("c ~ w1 + z", df, robust="hc0")
    np.testing.assert_allclose(_slopes(fit), ref.params[["w1", "z"]], rtol=1e-8)


def test_bootstrap_agrees_with_the_stacked_sandwich(df):
    d = df.head(500)
    a = sp.rcal("y ~ x + z", d, measurements=BOTH)
    b = sp.rcal("y ~ x + z", d, measurements=BOTH, vce="bootstrap", reps=300, seed=1)
    np.testing.assert_array_equal(a.params, b.params)
    # 300 resamples give a standard error to about 4 per cent
    np.testing.assert_allclose(b.std_errors["x"], a.std_errors["x"], rtol=0.15)


def test_naive_errors_take_the_calibrated_regressor_as_data(df):
    fit = sp.rcal("c ~ x + z", df, measurements=BOTH, family="poisson", vce="naive")
    d = df.assign(xc=np.ravel(fit.model_info["calibrated"]))
    ref = sp.poisson("c ~ xc + z", d)
    assert fit.params["x"] == pytest.approx(ref.params["xc"], rel=1e-8)
    assert fit.std_errors["x"] == pytest.approx(ref.std_errors["xc"], rel=1e-7)


def test_linear_qvf_is_two_stage_least_squares(df):
    fit = sp.qvf("y ~ w1 + z", df, endog="w1", instruments=["iv", "iv2"])
    ref = sp.ivreg("y ~ z + (w1 ~ iv + iv2)", df)
    for name in ("w1", "z"):
        assert fit.params[name] == pytest.approx(ref.params[name], rel=1e-9)
    assert abs(fit.params["w1"] - 0.6) < 3.5 * fit.std_errors["w1"]


def test_qvf_with_the_regressor_as_instrument_is_the_glm(df):
    d = df.assign(v=df["w1"])
    fit = sp.qvf("c ~ w1 + z", d, endog="w1", instruments="v", family="poisson")
    ref = sp.poisson("c ~ w1 + z", df, robust="hc0")
    np.testing.assert_allclose(
        fit.params[["w1", "z"]], ref.params[["w1", "z"]], rtol=1e-8
    )


def test_gaussian_cme_reaches_the_normal_likelihood(df):
    fit = sp.cme("y ~ x + z", df, measurements=BOTH)
    p = fit.params
    b, v = p["y:x"], p["/var(e.x)"]
    mx = p["x:_cons"] + p["x:z"] * df["z"]
    my = p["y:_cons"] + b * mx + p["y:z"] * df["z"]
    cov = v * np.outer([b, 1, 1], [b, 1, 1])
    cov += np.diag([p["/var(e.y)"], p["/var(error)"], p["/var(error)"]])
    resid = df[["y", "w1", "w2"]].to_numpy() - np.column_stack([my, mx, mx])
    exact = multivariate_normal(np.zeros(3), cov).logpdf(resid).sum()
    assert fit.loglik == pytest.approx(exact, rel=1e-10)
    assert p["/var(error)"] == pytest.approx(0.49, abs=0.06)
    assert abs(b - 0.6) < 3.5 * fit.std_errors["y:x"]


def test_cme_with_a_tiny_known_error_is_the_glm(df):
    fit = sp.cme(
        "c ~ x + z", df, measurements={"x": "w1"}, family="poisson", error_var=1e-8
    )
    ref = sp.poisson("c ~ w1 + z", df)
    assert fit.params["c:x"] == pytest.approx(ref.params["w1"], abs=1e-6)


def test_cme_accepts_a_missing_replicate(df):
    d = df.copy()
    d.loc[:499, "w2"] = np.nan
    fit = sp.cme("c ~ x + z", d, measurements=BOTH, family="poisson")
    assert fit.n_obs == len(d)
    assert abs(fit.params["c:x"] - 0.6) < 3.5 * fit.std_errors["c:x"]
    assert list(fit.predict("mu").columns) == ["c"]


@pytest.mark.parametrize(
    "call, error, text",
    [
        (lambda d: sp.rcal("y ~ x + z", d, measurements={}), None, "measurements"),
        (
            lambda d: sp.rcal("y ~ x + z", d, measurements={"x": "w1"}),
            IdentificationFailure,
            "two measurements",
        ),
        (
            lambda d: sp.rcal("y ~ x", d, measurements={"x": "w1"}, error_cov=50.0),
            IdentificationFailure,
            "as large as",
        ),
        (lambda d: sp.rcal("y ~ x", d, measurements=BOTH, vce="hc3"), None, "vce"),
        (lambda d: sp.rcal("y ~ x", d, measurements=BOTH, family="q"), None, "family"),
        (
            lambda d: sp.rcal("y ~ z", d, measurements={"z": ["w1", "w2"]}),
            None,
            "new name",
        ),
        (
            lambda d: sp.qvf("y ~ w1 + w2", d, endog=["w1", "w2"], instruments="iv"),
            IdentificationFailure,
            "1 instruments for 2",
        ),
        (
            lambda d: sp.qvf("y ~ w1 + z", d, endog="w1", instruments="z"),
            None,
            "instruments and regressors",
        ),
        (
            lambda d: sp.qvf("y ~ w1", d, endog="w1", instruments="iv", family="logit"),
            None,
            "0/1",
        ),
        (
            lambda d: sp.cme("y ~ x + z", d, measurements={"x": "w1"}),
            IdentificationFailure,
            "error variance",
        ),
        (
            lambda d: sp.cme("y ~ x", d, measurements=BOTH, error_var=-1),
            None,
            "positive",
        ),
        (
            lambda d: sp.cme("y ~ x", d, measurements={"x": ["w1", "q"]}),
            ColumnNotFound,
            "q",
        ),
        (
            lambda d: sp.cme("y ~ x * z", d, measurements=BOTH),
            None,
            "once, as a plain term",
        ),
    ],
)
def test_refused_calls(df, call, error, text):
    with pytest.raises(error or MethodIncompatibility, match=text):
        call(df)
