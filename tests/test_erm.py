"""Extended regression models: nested special cases, identities, options and
refusals. Numbers against Stata are in
``tests/reference_parity/test_erm_stata_parity.py``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import ColumnNotFound, DataInsufficient, MethodIncompatibility
from statspai.regression._mvn_cdf import INF, mvn_cdf, mvn_logcdf


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(4)
    n = 600
    x, z, u, v, e, q = rng.normal(size=(6, n))
    w = 0.5 * x + z + u
    t = (0.3 * x + q + v > 0).astype(int)
    y = 1 + x + 0.5 * w + t + 0.6 * u + 0.5 * v + e
    s = (0.5 + q + 0.5 * u + e > 0).astype(int)
    return pd.DataFrame(
        {
            "x": x,
            "z": z,
            "q": q,
            "w": w,
            "t": t,
            "y": y,
            "b": (y > 1).astype(int),
            "s": s,
            "ys": np.where(s == 1, y, np.nan),
            "f": rng.integers(1, 4, n),
            "fw": rng.integers(1, 4, n),
            "g": rng.integers(0, 40, n),
        }
    )


# special cases of estimators that exist on their own -------------------------
def test_no_options_is_least_squares(df):
    res = sp.eregress("y ~ x + w", df)
    ols = sp.regress("y ~ x + w", data=df)
    np.testing.assert_allclose(
        res.params[["y:x", "y:w"]], ols.params[["x", "w"]], rtol=1e-8
    )
    resid = df.y - ols.predict()
    assert res.params["/var(e.y)"] == pytest.approx((resid**2).mean(), rel=1e-8)


def test_selection_is_the_heckman_mle(df):
    res = sp.eregress("ys ~ x", df, select="s ~ x + q")
    ref = sp.heckman(df, y="ys", x=["x"], select="s", z=["x", "q"], method="ml")
    assert res.params["ys:x"] == pytest.approx(ref.params["x"], rel=1e-5)
    assert res.loglik == pytest.approx(ref.model_info["log_likelihood"], abs=1e-5)


def test_continuous_endogenous_just_identified_is_iv(df):
    """One instrument, linear normal system: LIML = 2SLS."""
    res = sp.eregress("y ~ x", df, endogenous="w ~ x + z")
    iv = sp.ivreg("y ~ x + (w ~ z)", data=df)
    assert res.params["y:w"] == pytest.approx(iv.params["w"], rel=1e-6)
    assert res.params["y:x"] == pytest.approx(iv.params["x"], rel=1e-6)


def test_recursive_bivariate_probit(df):
    res = sp.eprobit("b ~ x", df, endogenous="t ~ x + q", endogenous_kind="probit")
    ref = sp.biprobit(df, y1="b", y2="t", x1=["x", "t"], x2=["x", "q"])
    assert res.params["/corr(e.t,e.b)"] == pytest.approx(ref.params["rho"], abs=1e-5)


def test_exact_intervals_are_eregress(df):
    a = sp.eregress("y ~ x", df, endogenous="w ~ x + z")
    b = sp.eintreg("lo + hi ~ x", df.assign(lo=df.y, hi=df.y), endogenous="w ~ x + z")
    assert b.loglik == pytest.approx(a.loglik)
    np.testing.assert_allclose(b.params, a.params, rtol=1e-7)


# identities ------------------------------------------------------------------
def test_frequency_weights_equal_duplicated_rows(df):
    long = df.loc[df.index.repeat(df.fw)]
    kw = dict(entreat="t ~ x + q", vce="robust")
    a = sp.eregress("y ~ x", df, weights="fw", **kw)
    b = sp.eregress("y ~ x", long, **kw)
    assert a.n_obs == b.n_obs == len(long)
    np.testing.assert_allclose(a.params, b.params, rtol=1e-7)
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-6)
    np.testing.assert_allclose(
        a.teffects()[["estimate", "std_error"]],
        b.teffects()[["estimate", "std_error"]],
        rtol=1e-6,
    )


def test_potential_outcome_means_difference_is_the_ate(df):
    res = sp.eprobit("b ~ x", df, entreat="t ~ x + q")
    pom = res.teffects("pomean")["estimate"].to_numpy()
    assert res.teffects()["estimate"][0] == pytest.approx(pom[1] - pom[0])
    # without interactions and correlation it is the probit effect by hand
    ex = sp.eprobit("b ~ x", df, extreat="t", interact=False)
    from scipy.stats import norm

    xb = ex.params["b:_cons"] + ex.params["b:x"] * df.x
    want = (norm.cdf(xb + ex.params["b:1.t"]) - norm.cdf(xb)).mean()
    assert ex.teffects()["estimate"][0] == pytest.approx(want)


def test_atet_subpopulation_of_a_three_level_treatment(df):
    d3 = df.assign(t3=np.digitize(0.3 * df.x + df.q, [-0.5, 0.5]))
    res = sp.eregress("y ~ x", d3, extreat="t3")
    b = res.params
    for lev in (1, 2):
        mean = d3.x[d3.t3 == lev].mean()
        want = b["y:2.t3"] - b["y:0.t3"] + (b["y:2.t3#x"] - b["y:0.t3#x"]) * mean
        table = res.teffects("atet", treated=lev)
        assert table["estimate"][1] == pytest.approx(want)


def test_ordered_probabilities_sum_to_one(df):
    d3 = df.assign(o=np.digitize(df.y, [0.0, 2.0]))
    res = sp.eoprobit("o ~ x", d3, endogenous="w ~ x + z")
    for kind in ("asf", "fix"):
        np.testing.assert_allclose(res.predict(kind).sum(axis=1), 1.0)
        effects = res.margins(dydx="w", predict=kind)["estimate"]
        assert abs(effects.sum()) < 1e-8


def test_factor_covariate_and_string_treatment(df):
    d = df.assign(arm=np.where(df.t == 1, "new", "control"))
    res = sp.eregress("y ~ x + C(f)", d, entreat="arm ~ x + q")
    num = sp.eregress("y ~ x + C(f)", d, entreat="t ~ x + q")
    assert res.loglik == pytest.approx(num.loglik)
    assert res.teffects()["level"][0] == "new vs control"
    table = res.margins(dydx="f")
    assert list(table["term"]) == ["f=2", "f=3"]
    # weighted average of the two arms' coefficients
    share = (d.t == 1).mean()
    want = (1 - share) * res.params["y:control.arm#C(f)[T.2]"] + share * res.params[
        "y:new.arm#C(f)[T.2]"
    ]
    assert table["estimate"][0] == pytest.approx(want, rel=1e-6)


def test_summary_tidy_and_row_handling(df):
    d = df.copy()
    d.loc[d.index[:5], "z"] = np.nan
    res = sp.eregress("y ~ x", d, endogenous="w ~ x + z", cluster="g")
    assert res.n_obs == len(d) - 5 and res.vce == "cluster"
    t = res.tidy().set_index("name")
    assert t.loc["/corr(e.w,e.y)", "conf_high"] < 1
    assert t.loc["/var(e.y)", "conf_low"] > 0
    assert "Extended regression model (eregress)" in res.summary()
    assert res.bic - res.aic == pytest.approx((np.log(res.n_obs) - 2) * len(t))
    assert list(res.predict().index) == list(d.index[5:])


# the normal distribution function --------------------------------------------
def test_orthant_probabilities_have_closed_forms():
    """Three dimensions: 1/8 + (sum of arcsines)/(4 pi) at the origin. Four
    independent pairs: a product."""
    R = np.array([[1, 0.5, -0.3], [0.5, 1, 0.2], [-0.3, 0.2, 1]])
    want = 0.125 + (np.arcsin(0.5) + np.arcsin(-0.3) + np.arcsin(0.2)) / (4 * np.pi)
    assert mvn_cdf(np.zeros((1, 3)), R)[0] == pytest.approx(want, abs=1e-14)
    R4 = np.eye(4)
    R4[0, 1] = R4[1, 0] = 0.6
    R4[2, 3] = R4[3, 2] = -0.4
    a = np.array([[0.3, -0.5, 1.0, 0.2]])
    pair = mvn_cdf(a[:, :2], R4[:2, :2]) * mvn_cdf(a[:, 2:], R4[2:, 2:])
    assert mvn_cdf(a, R4)[0] == pytest.approx(pair[0], abs=1e-14)
    b = np.array([[0.3, -0.5, INF]])
    assert mvn_cdf(b, R)[0] == pytest.approx(mvn_cdf(b[:, :2], R[:2, :2])[0])


def test_complex_step_is_the_derivative():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(5, 3))
    R = np.array([[1, 0.5, -0.3], [0.5, 1, 0.2], [-0.3, 0.2, 1]])
    h = 1e-5
    for i in range(3):
        d = h * np.eye(3)[i]
        num = (mvn_logcdf(a + d, R) - mvn_logcdf(a - d, R)) / (2 * h)
        exact = np.imag(mvn_logcdf(a + 1e-30j * np.eye(3)[i], R)) / 1e-30
        np.testing.assert_allclose(exact, num, rtol=1e-7)


# refusals --------------------------------------------------------------------
@pytest.mark.parametrize(
    "fn,formula,kw,error,message",
    [
        ("eregress", "y ~ x", {"entreat": "t ~ q", "extreat": "t"}, None, "not both"),
        ("eregress", "y ~ x + t", {"extreat": "t"}, None, "also in formula"),
        ("eregress", "y ~ x", {"endogenous": "w"}, None, "formula"),
        (
            "eregress",
            "y ~ x",
            {"endogenous": "w ~ z", "endogenous_kind": "logit"},
            None,
            "endogenous_kind",
        ),
        ("eregress", "y ~ x", {"povariance": True}, None, "need a treatment"),
        ("eregress", "y ~ x", {"vce": "hc3"}, None, "vce"),
        ("eregress", "y ~ x", {"vce": "cluster"}, None, "cluster"),
        ("eprobit", "y ~ x", {}, None, "0 / 1"),
        ("eoprobit", "b ~ x", {}, None, "three or more"),
        ("eintreg", "y ~ x", {}, None, "upper bound"),
        ("eregress", "y ~ x", {"select": "w ~ z"}, None, "selection indicator"),
        (
            "eregress",
            "y ~ x",
            {"endogenous": "w ~ z", "endogenous_kind": "oprobit"},
            None,
            "values",
        ),
        ("eregress", "y ~ x", {"endogenous": "w ~ nope"}, ColumnNotFound, "nope"),
        ("eregress", "y ~ x", {"cluster": "nope"}, ColumnNotFound, "nope"),
    ],
)
def test_bad_calls_are_refused(df, fn, formula, kw, error, message):
    with pytest.raises(error or MethodIncompatibility, match=message):
        getattr(sp, fn)(formula, df, **kw)


def test_degenerate_samples_are_refused(df):
    with pytest.raises(DataInsufficient, match="every row is selected"):
        sp.eregress("y ~ x", df.assign(s=1), select="s ~ q")
    with pytest.raises(DataInsufficient, match="only one value"):
        sp.eregress("y ~ x", df.assign(t=1), extreat="t")
    res = sp.eregress("y ~ x", df)
    with pytest.raises(MethodIncompatibility, match="no treatment"):
        res.teffects()
    with pytest.raises(ColumnNotFound):
        res.margins(dydx="q")
    with pytest.raises(MethodIncompatibility):
        res.predict("nonsense")
