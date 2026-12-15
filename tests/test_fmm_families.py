"""``sp.fmm`` families beyond gaussian / logit / poisson: identities, labels,
options and errors. Numbers against Stata are in
``tests/reference_parity/test_fmm_families_stata_parity.py``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import ColumnNotFound, MethodIncompatibility


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(11)
    n = 700
    x = rng.normal(size=n)
    two = rng.uniform(size=n) < 0.5
    mu = np.exp(np.where(two, 2.0 - 0.3 * x, 0.3 + 0.5 * x))
    star = np.where(two, 1.5 + x, -1.0 - 0.5 * x) + rng.logistic(size=n)
    dur = mu * rng.exponential(size=n) ** 0.5
    cens = rng.exponential(12.0, size=n)
    return pd.DataFrame(
        {
            "x": x,
            "g": rng.integers(0, 3, n),
            "cost": mu * rng.gamma(2.0, 0.5, size=n),
            "count": rng.poisson(mu * rng.gamma(2.0, 0.5, size=n)),
            "grade": np.array(["low", "mid", "top"])[np.digitize(star, [-0.5, 1.0])],
            "cat": np.digitize(star, [-0.5, 1.0]) + 1,
            "time": np.minimum(dur, cens),
            "died": (dur <= cens).astype(int),
            "lim": np.maximum(star, 0.0),
        }
    )


# one class is the ordinary regression --------------------------------------
@pytest.mark.parametrize("disp,name", [("mean", "nb2"), ("constant", "nb1")])
def test_one_class_nbreg_is_nbreg(df, disp, name):
    one = sp.fmm("count ~ x", df, 1, family="nbreg", dispersion=disp)
    ref = sp.nbreg("count ~ x", data=df, dispersion=disp)
    b = one.params[["count:1.Class#x", "count:1.Class#_cons"]].to_numpy()
    r = ref.params
    cons = "Intercept" if "Intercept" in r.index else "_cons"
    np.testing.assert_allclose(b, [r["x"], r[cons]], rtol=1e-5)


def test_one_class_duration_models_solve_the_exponential_score(df):
    """Exponential: sum(d) = sum(t exp(x'b)), and the same with x."""
    one = sp.fmm("time ~ x", df, 1, family="exponential", event="died")
    b1, b0 = one.params[["time:1.Class#x", "time:1.Class#_cons"]]
    resid = df.died - df.time * np.exp(b0 + b1 * df.x)
    assert abs(resid.sum()) < 1e-6 and abs((resid * df.x).sum()) < 1e-6


def test_one_class_tobit_is_tobit(df):
    one = sp.fmm("lim ~ x", df, 1, family="tobit", ll=0)
    ref = sp.tobit(df, y="lim", x=["x"], ll=0)
    assert one.params["lim:1.Class#x"] == pytest.approx(ref.params["x"], rel=1e-5)


# parameterisations -----------------------------------------------------------
def test_weibull_metrics_are_one_model(df):
    ph = sp.fmm("time ~ x", df, 2, family="weibull", event="died", n_starts=3, seed=1)
    aft = sp.fmm(
        "time ~ x",
        df,
        2,
        family="weibull",
        event="died",
        metric="aft",
        n_starts=3,
        seed=1,
    )
    assert aft.loglik == pytest.approx(ph.loglik, rel=1e-10)
    for k in (1, 2):
        p = np.exp(ph.params[f"/ln_p#{k}.Class"])
        want = -ph.params[f"time:{k}.Class#x"] / p
        assert aft.params[f"time:{k}.Class#x"] == pytest.approx(want, rel=1e-5)
    np.testing.assert_allclose(aft.posterior, ph.posterior, atol=1e-6)


def test_lcbase_flips_the_membership_equation_only(df):
    kw = dict(family="gamma", class_covariates="x", n_starts=3, seed=1)
    one = sp.fmm("cost ~ 1", df, 2, **kw)
    two = sp.fmm("cost ~ 1", df, 2, lcbase=2, **kw)
    assert two.loglik == one.loglik
    for t in ("x", "_cons"):
        assert two.params[f"1.Class:{t}"] == pytest.approx(-one.params[f"2.Class:{t}"])
        assert two.std_errors[f"1.Class:{t}"] == pytest.approx(
            one.std_errors[f"2.Class:{t}"]
        )
    pd.testing.assert_frame_equal(one.class_means, two.class_means)


def test_string_categories_keep_their_labels(df):
    res = sp.fmm("grade ~ x", df, 1, family="ologit")
    num = sp.fmm("cat ~ x", df, 1, family="ologit")
    assert list(res.fitted["1.Class"].columns) == ["low", "mid", "top"]
    np.testing.assert_allclose(res.params, num.params)
    np.testing.assert_allclose(res.fitted.sum(axis=1), 1.0)
    new = res.predict(df.head(5).drop(columns="grade"), type="mu")
    np.testing.assert_allclose(new, res.fitted.head(5))


def test_mlogit_base_changes_the_contrast_not_the_fit(df):
    a = sp.fmm("cat ~ x", df, 1, family="mlogit")
    b = sp.fmm("cat ~ x", df, 1, family="mlogit", base_value=3)
    assert a.loglik == pytest.approx(b.loglik)
    # log odds 2 vs 1 from either parameterisation
    want = b.params["cat:1.Class#[2]x"] - b.params["cat:1.Class#[1]x"]
    assert a.params["cat:1.Class#[2]x"] == pytest.approx(want, abs=1e-8)


# margins ----------------------------------------------------------------------
def test_margins_aggregate_over_classes(df):
    res = sp.fmm("cost ~ x", df, 2, family="gamma", n_starts=3, seed=1)
    mean = res.margins()["estimate"][0]
    want = (res.prior.to_numpy() * res.fitted.to_numpy()).sum(axis=1).mean()
    assert mean == pytest.approx(want)
    by = res.margins(predict="mu")
    np.testing.assert_allclose(by["estimate"], res.class_means["estimate"])
    np.testing.assert_allclose(by["std_error"], res.class_means["std_error"])
    # log link and constant class shares: effect = sum_k pi_k b_k E(mu_k)
    b = [res.params[f"cost:{k}.Class#x"] for k in (1, 2)]
    effect = (res.prior.to_numpy() * res.fitted.to_numpy() * b).sum(axis=1).mean()
    assert res.margins(dydx="x")["estimate"][0] == pytest.approx(effect, rel=1e-7)
    assert len(res.margins(dydx="x", predict="mu", cls=2)) == 1


def test_margins_of_a_factor_are_discrete_changes(df):
    res = sp.fmm("cost ~ x + C(g)", df, 1, family="gamma")
    b = res.params["cost:1.Class#C(g)[T.2]"]
    at0 = res.margins(at={"g": 0})["estimate"][0]
    row = res.margins(dydx="g").set_index("term").loc["g=2"]
    assert row["estimate"] == pytest.approx(at0 * (np.exp(b) - 1.0))


def test_predict_newdata_with_one_factor_level_and_by_class(df):
    res = sp.fmm("cost ~ x + C(g)", df, 2, family="gamma", n_starts=3, seed=1)
    sub = df[df.g == 2]
    new = res.predict(sub.drop(columns="cost"))
    np.testing.assert_allclose(new, res.fitted.loc[sub.index])
    np.testing.assert_allclose(res.predict(sub, cls=2), new["2.Class"])
    post = res.predict(sub, type="classposteriorpr")
    np.testing.assert_allclose(post, res.posterior.loc[sub.index])
    mix = res.predict(sub, type="marginal")["marginal"]
    np.testing.assert_allclose(
        mix, (res.prior.loc[sub.index].to_numpy() * new.to_numpy()).sum(axis=1)
    )


# refusals ---------------------------------------------------------------------
@pytest.mark.parametrize(
    "formula,kw,message",
    [
        ("lim ~ x", {"family": "tobit"}, "ll"),
        ("cost ~ x", {"family": "gamma", "ll": 0}, "ll"),
        ("cost ~ x", {"family": "gamma", "dispersion": "constant"}, "dispersion"),
        ("cost ~ x", {"family": "gamma", "event": "died"}, "event"),
        ("time ~ x", {"family": "lognormal", "metric": "ph"}, "metric"),
        ("cost ~ x", {"family": "gamma", "base_value": 1}, "base_value"),
        ("cat ~ x", {"family": "mlogit", "base_value": 9}, "base_value"),
        ("x ~ cost", {"family": "gamma"}, "positive"),
        ("x ~ cost", {"family": "nbreg"}, "integer"),
        ("cost ~ x", {"family": "gamma", "lcbase": 3}, "lcbase"),
        ("cost ~ x", {"family": "beta"}, "family"),
    ],
)
def test_bad_options_are_refused(df, formula, kw, message):
    with pytest.raises(MethodIncompatibility, match=message):
        sp.fmm(formula, df, 2, **kw)


def test_margins_and_predict_refuse_unknown_names(df):
    res = sp.fmm("cost ~ x", df, 1, family="gamma")
    with pytest.raises(ColumnNotFound):
        res.margins(dydx="nope")
    with pytest.raises(ColumnNotFound):
        res.margins(at={"nope": 1})
    with pytest.raises(MethodIncompatibility):
        res.margins(predict="median")
    with pytest.raises(MethodIncompatibility):
        res.predict(cls=2)
