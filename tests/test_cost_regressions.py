"""``sp.gengam`` and ``sp.pglm``: nested models, invariances, refused calls."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import ColumnNotFound, DataInsufficient, MethodIncompatibility


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(6)
    n = 1200
    x = rng.uniform(0, 2, size=n)
    s = rng.integers(0, 3, size=n)
    mu = np.exp(1 + 0.5 * x + 0.3 * (s == 1))
    return pd.DataFrame(
        {
            "x": x,
            "s": np.array(["a", "b", "c"])[s],
            "cost": rng.gamma(2.0, mu / 2.0),
            "lcost": mu * np.exp(0.5 * rng.normal(size=n)),
            "visits": rng.poisson(mu),
            "w": rng.integers(1, 4, size=n),
            "g": np.arange(n) % 40,
        }
    )


def test_gengam_likelihood_is_the_transformed_gamma(df):
    """``kappa^-2 exp(kappa w)`` is a standard gamma variable of shape
    ``kappa^-2``: its scipy density and the Jacobian give the likelihood."""
    fit = sp.gengam("cost ~ x", df)
    p = fit.params
    k, sg = p["kappa:_cons"], np.exp(p["log(sigma):_cons"])
    w = (np.log(df["cost"]) - p["_cons"] - p["x"] * df["x"]) / sg
    a = k**-2
    v = a * np.exp(k * w)
    exact = (stats.gamma(a).logpdf(v) + np.log(v) + np.log(abs(k) / sg)).sum()
    assert fit.loglik == pytest.approx(exact, rel=1e-10)
    levels = exact - np.log(df["cost"]).sum()
    assert fit.model_info["loglik_levels"] == pytest.approx(levels, rel=1e-10)
    # the mean it predicts is the mean of that variable
    draws = stats.gamma(a).ppf((np.arange(200000) + 0.5) / 200000)
    mean = np.mean((draws / a) ** (sg / k))
    first = np.exp(p["_cons"] + p["x"] * df["x"].iloc[0])
    assert fit.predict().iloc[0] == pytest.approx(first * mean, rel=1e-4)


def test_special_cases_are_recognised(df):
    def p_values(y):
        table = sp.gengam(f"{y} ~ x", df).model_info["special_cases"]
        return table.set_index("distribution")["p_value"]

    # in 400 simulated samples of this design the two true hypotheses were
    # rejected in 4.3 and 5.5 per cent of the cases at the 5 per cent level
    a, b = p_values("cost"), p_values("lcost")
    assert a["gamma"] > 0.01 and a["lognormal"] < 0.001
    assert b["lognormal"] > 0.01 and b["gamma"] < 0.001
    assert b["weibull"] < 0.001


def test_near_lognormal_fit_is_least_squares_of_the_log(df):
    fit = sp.gengam("lcost ~ x", df)
    ols = sp.regress("lly ~ x", df.assign(lly=np.log(df["lcost"])))
    assert abs(fit.params["kappa:_cons"]) < 0.2
    assert fit.params["x"] == pytest.approx(ols.params["x"], abs=0.02)


def test_units_of_the_outcome(df):
    a = sp.gengam("cost ~ x", df)
    b = sp.gengam("cost ~ x", df.assign(cost=df["cost"] * 100))
    assert b.params["_cons"] - a.params["_cons"] == pytest.approx(np.log(100), abs=1e-5)
    np.testing.assert_allclose(b.std_errors, a.std_errors, rtol=1e-4)
    np.testing.assert_allclose(b.predict(), 100 * a.predict(), rtol=1e-5)
    c = sp.pglm("cost ~ x", df)
    d = sp.pglm("cost ~ x", df.assign(cost=df["cost"] * 100))
    assert d.params["/lambda"] == pytest.approx(c.params["/lambda"], abs=1e-6)
    assert d.params["/theta2"] == pytest.approx(c.params["/theta2"], abs=1e-6)
    np.testing.assert_allclose(d.predict(), 100 * c.predict(), rtol=1e-7)
    np.testing.assert_allclose(
        d.margins("x")["std_error"], 100 * c.margins("x")["std_error"], rtol=1e-4
    )


def test_fixed_link_and_variance_give_the_glm(df):
    fit = sp.pglm("visits ~ x", df, link_lambda=0, power=1)
    ref = sp.poisson("visits ~ x", df, robust="hc0")
    assert fit.params["x"] == pytest.approx(ref.params["x"], rel=1e-8)
    assert fit.std_errors["x"] == pytest.approx(ref.std_errors["x"], rel=1e-6)
    gam = sp.pglm("cost ~ x", df, link_lambda=0, power=2)
    ref = sp.glm("cost ~ x", df, family="gamma", link="log")
    assert gam.params["x"] == pytest.approx(ref.params["x"], rel=1e-7)
    lin = sp.pglm("cost ~ x", df, link_lambda=1, power=0)
    ols = sp.regress("cost ~ x", df, robust="hc0")
    assert lin.params["x"] == pytest.approx(ols.params["x"], rel=1e-8)
    assert lin.std_errors["x"] == pytest.approx(ols.std_errors["x"], rel=1e-6)


def test_log_link_and_gamma_variance_are_found(df):
    fit = sp.pglm("cost ~ x", df)
    assert abs(fit.params["/lambda"]) < 3.5 * fit.std_errors["/lambda"]
    assert abs(fit.params["/theta2"] - 2) < 3.5 * fit.std_errors["/theta2"]
    assert fit.params["/theta1"] == pytest.approx(0.5, abs=0.3)


def test_quadratic_variance_of_a_poisson_count(df):
    fit = sp.pglm("visits ~ x + C(s)", df, variance="quadratic")
    assert abs(fit.params["/theta1"] - 1) < 3.5 * fit.std_errors["/theta1"]
    assert abs(fit.params["/theta2"]) < 3.5 * fit.std_errors["/theta2"]


def test_factor_effects_and_new_rows(df):
    for fit in (
        sp.gengam("cost ~ x + C(s)", df),
        sp.pglm("cost ~ x + C(s)", df),
    ):
        me = fit.margins("*").set_index("term")
        b = fit.predict(df.assign(s="b")) - fit.predict(df.assign(s="a"))
        row = [t for t in me.index if "b" in str(t)][0]
        assert me.loc[row, "estimate"] == pytest.approx(b.mean(), rel=1e-8)
        out = fit.predict(df.assign(s="c").head(3), se=True)
        assert len(out) == 3 and (out["std_error"] > 0).all()


def test_frequency_weights_are_repeated_rows(df):
    long = df.loc[df.index.repeat(df["w"])].reset_index(drop=True)
    for fn in (sp.gengam, sp.pglm):
        a = fn("cost ~ x", df, weights="w", weights_as="frequency")
        b = fn("cost ~ x", long)
        np.testing.assert_allclose(a.params, b.params, atol=1e-5)
        np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-4)


def test_scale_covariates_enter_the_mean(df):
    rng = np.random.default_rng(2)
    n = len(df)
    sg = np.exp(-1 + 0.4 * df["x"])
    y = np.exp(0.3 * df["x"] + sg * rng.normal(size=n))
    d = df.assign(y=y)
    fit = sp.gengam("y ~ x", d, scale="x")
    assert fit.params["log(sigma):x"] == pytest.approx(0.4, abs=0.15)
    flat = sp.gengam("y ~ x", d)
    assert fit.loglik > flat.loglik + 10
    assert "special_cases" not in fit.model_info


def test_cluster_and_text(df):
    for fn in (sp.gengam, sp.pglm):
        fit = fn("cost ~ x", df, cluster="g")
        assert "cluster" in fit.vce
        assert "x" in fit.summary()
        assert list(fit.tidy()["term"]) == list(fit.params.index)


@pytest.mark.parametrize(
    "call, error, text",
    [
        (
            lambda d: sp.gengam("y ~ x", d.assign(y=d["cost"] - 1)),
            MethodIncompatibility,
            "zero or negative",
        ),
        (lambda d: sp.gengam("cost ~ q", d), ColumnNotFound, "q"),
        (lambda d: sp.gengam("cost ~ x", d.head(3)), DataInsufficient, "rows"),
        (
            lambda d: sp.pglm("y ~ x", d.assign(y=-d["cost"])),
            MethodIncompatibility,
            "non-negative",
        ),
        (
            lambda d: sp.pglm("cost ~ x", d, variance="cubic"),
            MethodIncompatibility,
            "variance must be",
        ),
        (
            lambda d: sp.pglm("cost ~ x", d, variance="quadratic", power=2),
            MethodIncompatibility,
            "power=",
        ),
        (lambda d: sp.pglm("cost ~ x", d, vce="hc3"), MethodIncompatibility, "vce"),
        (
            lambda d: sp.gengam("cost ~ x", d).margins("q"),
            ColumnNotFound,
            "not covariates",
        ),
        (
            lambda d: sp.pglm("cost ~ x", d).predict(type="median"),
            MethodIncompatibility,
            "choose one of",
        ),
    ],
)
def test_refused_calls(df, call, error, text):
    with pytest.raises(error, match=text):
        call(df)
