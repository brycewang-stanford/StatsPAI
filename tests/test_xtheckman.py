"""``sp.xtheckman``: known truth, invariances and refused calls."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import statspai as sp
from statspai.exceptions import (
    ColumnNotFound,
    ConvergenceFailure,
    DataInsufficient,
    MethodIncompatibility,
)

TRUTH = {
    "y:_cons": 1.0,
    "y:x": 1.0,
    "s:_cons": 0.3,
    "s:x": 0.4,
    "s:z": 0.8,
    "/var(e.y)": 1.0,
    "/corr(e.s,e.y)": 0.5,
    "/var(y[id])": 0.64,
    "/var(s[id])": 0.49,
    "/corr(s[id],y[id])": 0.4,
}


def _panel(seed=3, units=300, periods=5, corr=0.4):
    rng = np.random.default_rng(seed)
    n = units * periods
    id_ = np.repeat(np.arange(units), periods)
    x, z, u, e = rng.normal(size=(4, n))
    a, b = rng.normal(size=(2, units))
    c = 0.7 * (corr * a + np.sqrt(1 - corr**2) * b)
    s = (0.3 + 0.4 * x + 0.8 * z + c[id_] + u > 0).astype(int)
    y = 1 + x + 0.8 * a[id_] + 0.5 * u + np.sqrt(0.75) * e
    return pd.DataFrame(
        {"id": id_, "x": x, "z": z, "s": s, "y": np.where(s == 1, y, np.nan)}
    )


@pytest.fixture(scope="module")
def df():
    return _panel()


@pytest.fixture(scope="module")
def fit(df):
    return sp.xtheckman("y ~ x", df, select="s ~ x + z", id="id")


def test_recovers_the_simulated_parameters(fit):
    z = (fit.params - pd.Series(TRUTH))[list(TRUTH)] / fit.std_errors[list(TRUTH)]
    assert z.abs().max() < 3.5
    assert list(fit.params.index) == list(TRUTH)


def test_selection_bias_is_removed(df, fit):
    naive = sp.regress("y ~ x", df.dropna())
    # selection on x and correlated errors biases the constant upwards
    assert naive.params["Intercept"] > 1.15
    assert abs(fit.params["y:_cons"] - 1) < abs(naive.params["Intercept"] - 1)


def test_row_order_does_not_matter(df, fit):
    other = sp.xtheckman(
        "y ~ x", df.sample(frac=1, random_state=1), select="s ~ x + z", id="id"
    )
    assert other.loglik == pytest.approx(fit.loglik, rel=1e-12)
    np.testing.assert_allclose(other.params, fit.params, atol=1e-6)


def test_predictions_cover_unselected_rows(df, fit):
    p = fit.params
    xb = p["y:_cons"] + p["y:x"] * df["x"]
    np.testing.assert_allclose(fit.predict("mu")["y"], xb, rtol=1e-12)
    zg = p["s:_cons"] + p["s:x"] * df["x"] + p["s:z"] * df["z"]
    scale = np.sqrt(1 + p["/var(s[id])"])
    np.testing.assert_allclose(
        fit.predict("pselect")["s"], norm.cdf(zg / scale), rtol=1e-12
    )
    cov = p["/corr(e.s,e.y)"] * np.sqrt(p["/var(e.y)"])
    cov += p["/corr(s[id],y[id])"] * np.sqrt(p["/var(s[id])"] * p["/var(y[id])"])
    mills = norm.pdf(zg / scale) / norm.cdf(zg / scale)
    np.testing.assert_allclose(
        fit.predict("ycond")["y"], xb + cov / scale * mills, rtol=1e-10
    )


def test_unselected_rows_may_lack_outcome_covariates(df):
    d = df.assign(q=np.where(df["s"] == 1, df["x"], np.nan))
    a = sp.xtheckman("y ~ q", d, select="s ~ x + z", id="id")
    b = sp.xtheckman("y ~ x", d, select="s ~ x + z", id="id")
    assert a.loglik == pytest.approx(b.loglik, rel=1e-12)
    mu = a.predict("mu")["y"]
    assert mu.isna().to_numpy().tolist() == (d["s"] == 0).tolist()


def test_a_shared_unit_effect_is_named_as_the_problem():
    d = _panel(seed=7, units=150, corr=1.0)
    with pytest.raises(ConvergenceFailure, match="edge of its range"):
        sp.xtheckman("y ~ x", d, select="s ~ x + z", id="id")


def test_refused_calls(df):
    with pytest.raises(ColumnNotFound, match="nope"):
        sp.xtheckman("y ~ x", df, select="s ~ x", id="nope")
    with pytest.raises(MethodIncompatibility, match="0 / 1"):
        sp.xtheckman("y ~ x", df, select="x ~ z", id="id")
    with pytest.raises(DataInsufficient, match="does not vary"):
        sp.xtheckman("y ~ x", df[df["s"] == 1], select="s ~ z", id="id")
    with pytest.raises(MethodIncompatibility, match="not nested"):
        bad = df.assign(k=np.arange(len(df)) % 7)
        sp.xtheckman("y ~ x", bad, select="s ~ x + z", id="id", cluster="k")
    with pytest.raises(MethodIncompatibility, match="type must be"):
        sp.xtheckman("y ~ x", df, select="s ~ x + z", id="id").predict("hazard")
