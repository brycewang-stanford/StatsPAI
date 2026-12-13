"""Defects found by the retest of 1.51.0 on the textbook scripts (Dec 2026).

Regression, panel, mixed-model and dynamic-treatment estimators. Each test
checks a number that is known: an identity, an exact reparametrisation, or
the output of Stata 18 on the same data.
"""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


# ------------------------------------------------------- near collinearity


@pytest.mark.parametrize(
    "kw",
    [
        {"robust": "hc0"},
        {"robust": "hc1"},
        {"robust": "hc2"},
        {"robust": "hc3"},
        {"cluster": "g"},
        {"robust": "hac", "hac_lags": 4},
    ],
)
def test_robust_se_on_a_nearly_collinear_design(kw):
    """``w = a + b + c + 1e-8 z``: the same fit written with ``z`` is well
    conditioned, with b_w = b_z / eps and the same t statistic and F. The
    standard error was two to three times too large or NaN, F anything."""
    rng = np.random.default_rng(3)
    n, eps = 400, 1e-8
    d = pd.DataFrame(rng.normal(size=(n, 3)), columns=["a", "b", "c"])
    total = d.a + d.b + d.c
    d["w"] = total + eps * rng.normal(size=n)
    d["z"] = (d.w - total) / eps
    d["g"] = np.repeat(np.arange(40), 10)
    d["y"] = 1 + d.a + d.z + rng.normal(size=n) * (1 + np.abs(d.a))
    near = _quiet(sp.regress, "y ~ a + b + c + w", data=d, **kw)
    good = _quiet(sp.regress, "y ~ a + b + c + z", data=d, **kw)
    assert near.std_errors["w"] * eps == pytest.approx(good.std_errors["z"], rel=1e-6)
    assert near.params["w"] * eps == pytest.approx(good.params["z"], rel=1e-6)
    f_near, f_good = (r.diagnostics["F-statistic"] for r in (near, good))
    assert f_near == pytest.approx(f_good, rel=1e-5)


# ------------------------------------------------------- margins, lrtest


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(5)
    n, t = 150, 5
    i = np.repeat(np.arange(n), t)
    d = pd.DataFrame({"id": i, "t": np.tile(np.arange(t), n)})
    d["x"] = rng.normal(size=n * t) + rng.normal(size=n)[i] * 0.5
    d["male"] = rng.integers(0, 2, n)[i]
    u = 0.4 * d.x.groupby(i).transform("mean") + 0.6 * rng.normal(size=n)[i]
    d["y"] = (0.2 + 0.8 * d.x + 0.5 * d.male + u + rng.logistic(size=n * t) > 0).astype(
        float
    )
    return d


@pytest.mark.parametrize("fn", [sp.panel_logit, sp.panel_probit])
def test_margins_after_panel_binary_use_the_estimation_sample(panel, fn):
    """Rows with a missing outcome are not in the fit, so they are not in
    the average either: the same numbers as on the complete rows."""
    d = panel.copy()
    d.loc[d.x > 1.0, "y"] = np.nan  # missing where x is large
    full = d.dropna(subset=["y"])
    a = _quiet(fn, d, "y", ["x", "male"], id="id", time="t", method="re")
    b = _quiet(fn, full, "y", ["x", "male"], id="id", time="t", method="re")
    ma, mb = _quiet(sp.margins, a, d), _quiet(sp.margins, b, full)
    np.testing.assert_allclose(ma["dy/dx"], mb["dy/dx"], rtol=1e-10)


@pytest.mark.parametrize("fn", [sp.panel_logit, sp.panel_probit])
def test_cre_leaves_out_the_mean_of_a_time_invariant_regressor(panel, fn):
    """The unit mean of ``male`` is ``male``. The device is the random
    effects model with the mean of ``x`` only; both columns used to enter
    and the coefficient was split between them arbitrarily."""
    cre = _quiet(fn, panel, "y", ["x", "male"], id="id", time="t", method="cre")
    assert cre.model_info["cre_means_omitted"] == ["male"]
    d = panel.assign(xbar=panel.groupby("id").x.transform("mean"))
    re = _quiet(fn, d, "y", ["x", "male", "xbar"], id="id", time="t", method="re")
    for name in ("x", "male"):
        assert cre.params[name] == pytest.approx(re.params[name], rel=1e-5)
        assert cre.std_errors[name] == pytest.approx(re.std_errors[name], rel=1e-5)


def test_lrtest_counts_the_dispersion_parameter():
    rng = np.random.default_rng(6)
    n = 800
    d = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n)})
    d["y"] = rng.poisson(np.exp(0.5 + 0.3 * d.x) * rng.gamma(2, 0.5, n))
    p0 = sp.poisson("y ~ x", data=d)
    nb0, nb1 = sp.nbreg("y ~ x", data=d), sp.nbreg("y ~ x + z", data=d)
    assert sp.lrtest(p0, nb0, force=True).df == 1
    assert sp.lrtest(p0, nb1, force=True).df == 2
    assert sp.lrtest(nb0, nb1).df == 1
    plain = sp.lrtest(p0, nb0, force=True)
    edge = sp.lrtest(p0, nb0, force=True, boundary=True)
    assert edge.p_value == pytest.approx(plain.p_value / 2, rel=1e-10)
    with pytest.raises(MethodIncompatibility, match="edge of its range"):
        sp.lrtest(nb0, nb1, boundary=True)


# ------------------------------------------------------- dynamic panel


def test_overidentification_df_is_the_instrument_rank():
    """With T instruments close to N some columns of Z repeat others. The
    Sargan degrees of freedom are rank(Z) - k, as Stata's e(sargan) df, not
    the number of columns less k."""
    from statspai.gmm._dynpanel._estimate import psd_rank

    rng = np.random.default_rng(1)
    n, t = 8, 12
    i = np.repeat(np.arange(n), t)
    d = pd.DataFrame({"id": i, "time": np.tile(np.arange(t), n)})
    y = np.zeros((n, t))
    for s in range(1, t):
        y[:, s] = 0.5 * y[:, s - 1] + rng.normal(size=n)
    d["y"], d["x"] = y.ravel(), rng.normal(size=n * t)
    r = _quiet(sp.xtabond, d, "y", ["x"], id="id", time="time", robust=False)
    info = r.model_info
    rank = info["instrument_rank"]
    assert rank <= n * (t - 2)  # rank(Z) cannot exceed the rows of Z
    assert rank < info["n_instruments"]
    rows = sp.estat(r, "sargan", print_results=False)["rows"]
    assert [row["df"] for row in rows] == [rank - 2] * 2  # L.y and x
    # the rank does not depend on the units of the instruments
    Z = rng.normal(size=(30, 4))
    Z = np.column_stack([Z, Z[:, 0] + Z[:, 1]]) * [1.0, 1e-6, 1e5, 1.0, 1.0]
    Z[:, 4] = Z[:, 0] + 1e6 * Z[:, 1]
    assert psd_rank(Z.T @ Z) == 4


# ------------------------------------------------------- mixed models


def test_meologit_random_effects_sit_at_the_posterior_mode():
    """The random effects minimise the negative log posterior. Newton steps
    jumped back and forth for a few groups and the last one was reported."""
    from scipy.optimize import minimize
    from scipy.special import expit

    from statspai.multilevel._core import _GroupBlock
    from statspai.multilevel._ordinal import _ordinal_find_mode

    rng = np.random.default_rng(0)
    kappa = np.array([-2.0, 0.0, 2.0])
    G = np.array([[9.0, 2.0], [2.0, 4.0]])
    Ginv = np.linalg.inv(G)
    cut = np.r_[-np.inf, kappa, np.inf]

    def negpost(u, Z, y, eta0):
        eta = eta0 + Z @ u
        p = expit(cut[y] - eta) - expit(cut[y - 1] - eta)
        return -np.log(np.maximum(p, 1e-300)).sum() + 0.5 * u @ Ginv @ u

    m = 4
    Z = np.column_stack([np.ones(m), np.linspace(-3, 3, m)])
    for _ in range(300):
        eta0 = rng.normal(scale=3, size=m)
        y = rng.integers(1, 5, m)
        block = _GroupBlock(
            key=0,
            y=y.astype(float),
            X=np.zeros((m, 1)),
            Z=Z,
            n=m,
            row_idx=np.arange(m),
        )
        u, _, _, ok = _ordinal_find_mode(
            block, y, np.zeros(1), kappa, G, Ginv, eta0, np.zeros(2)
        )
        best = minimize(negpost, np.zeros(2), args=(Z, y, eta0), method="BFGS")
        assert ok
        assert negpost(u, Z, y, eta0) <= best.fun + 1e-6


def test_three_level_variance_at_zero_is_zero_and_flagged():
    """An outer variance whose maximum is at zero leaves the two-level
    model: the same likelihood and the same inner variance."""
    for seed in range(20):
        rng = np.random.default_rng(seed)
        d = pd.DataFrame(
            {"a": np.repeat(np.arange(20), 30), "b": np.repeat(np.arange(120), 5)}
        )
        d["x"] = rng.normal(size=600)
        d["y"] = np.repeat(rng.normal(size=120), 5) + rng.normal(size=600)
        three = sp.mixed(d, y="y", x_fixed=["x"], group=["a", "b"])
        if three.on_boundary:
            break
    assert three.on_boundary
    two = sp.mixed(d, y="y", x_fixed=["x"], group="b")
    assert three.variance_components["var(_cons|a)"] == 0.0
    assert three.log_likelihood == pytest.approx(two.log_likelihood, abs=1e-6)
    assert three.variance_components["var(_cons|b)"] == pytest.approx(
        two.variance_components["var(_cons)"], rel=1e-4
    )
    assert "boundary" in three.summary()


def test_three_level_boundary_fit_finishes_the_other_variances(monkeypatch):
    """With the outer variance at zero the rest is optimised again. A search
    that stopped early (as on Linux) left the likelihood 6e-6 short."""
    from statspai.multilevel import lmm

    minimize = lmm.minimize

    def early(fun, x0, **kwargs):
        res = minimize(fun, x0, **kwargs)
        res.x = res.x + np.array([-20.0, 0.02, -0.01])
        res.fun = float(fun(res.x, *kwargs.get("args", ())))
        return res

    rng = np.random.default_rng(0)
    d = pd.DataFrame(
        {"a": np.repeat(np.arange(20), 30), "b": np.repeat(np.arange(120), 5)}
    )
    d["x"] = rng.normal(size=600)
    d["y"] = np.repeat(rng.normal(size=120), 5) + rng.normal(size=600)
    # no variation between the outer groups beyond the inner ones
    d["y"] -= d.groupby("a")["y"].transform("mean")
    two = sp.mixed(d, y="y", x_fixed=["x"], group="b")
    monkeypatch.setattr(lmm, "minimize", early)
    three = sp.mixed(d, y="y", x_fixed=["x"], group=["a", "b"])
    assert three.on_boundary
    assert three.log_likelihood == pytest.approx(two.log_likelihood, abs=1e-8)


def test_mepoisson_without_group_variance_is_the_poisson_regression():
    """A trial step sent the log variance far out: ``OverflowError``."""
    rng = np.random.default_rng(4)
    d = pd.DataFrame({"x": rng.normal(2, 1.2, 600), "s": np.repeat(np.arange(20), 30)})
    d["lo"] = np.log(rng.uniform(1, 5, 600))
    for seed in range(4, 9):
        d["n"] = np.random.default_rng(seed).poisson(np.exp(0.2 * d.x + d.lo))
        m = _quiet(sp.mepoisson, d, y="n", x_fixed=["x"], group="s", offset="lo")
        p = sp.poisson("n ~ x", data=d, offset="lo")
        ll = p.diagnostics.get("Log-likelihood", p.model_info.get("ll"))
        assert m.log_likelihood >= ll - 1e-6  # it nests the Poisson model


def test_icc_at_zero_variance_does_not_warn():
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"g": np.repeat(np.arange(30), 4)})
    e = rng.normal(size=120)
    d["y"] = e - pd.Series(e).groupby(d.g).transform("mean")  # no group variance
    m = _quiet(sp.mixed, d, y="y", x_fixed=[], group="g")
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="divide by zero")
        warnings.filterwarnings("ignore", message="icc")
        out = sp.icc(m)
    assert float(getattr(out, "estimate", out)) == pytest.approx(0.0, abs=1e-12)


# ------------------------------------------------------- other estimators


def test_g_estimation_bootstrap_with_a_rare_indicator():
    """A resample can lose a rare category; the column is then constant.
    The bootstrap raised ``LinAlgError`` and returned nothing."""
    rng = np.random.default_rng(0)
    n = 120
    d = pd.DataFrame({"x": rng.normal(size=n)})
    d["rare"] = 0.0
    d.loc[[3, 50], "rare"] = 1.0
    d["a"] = (rng.random(n) < 0.5).astype(int)
    d.loc[[3, 50], "a"] = [0, 1]
    d["y"] = 1 + 2 * d.a + d.x + rng.normal(size=n)
    r = _quiet(sp.g_estimation, d, "y", ["a"], [["x", "rare"]], n_bootstrap=200)
    assert r.estimate == pytest.approx(2.0, abs=4 * r.se)
    assert 0.1 < r.se < 0.4  # 2 / sqrt(n) = 0.18


def test_g_estimation_takes_formula_terms():
    rng = np.random.default_rng(1)
    n = 400
    d = pd.DataFrame({"x": rng.normal(size=n)})
    d["a"] = (rng.random(n) < 1 / (1 + np.exp(-d.x))).astype(int)
    d["y"] = d.a + d.x**2 + rng.normal(size=n)
    d["x2"] = d.x**2
    one = _quiet(sp.g_estimation, d, "y", ["a"], [["x", "I(x**2)"]], n_bootstrap=20)
    two = _quiet(sp.g_estimation, d, "y", ["a"], [["x", "x2"]], n_bootstrap=20)
    assert one.estimate == pytest.approx(two.estimate, rel=1e-12)
    with pytest.raises(MethodIncompatibility, match="treatment"):
        sp.g_estimation(d, "y", ["a"], [["x", "I(x*a)"]], n_bootstrap=20)


@pytest.mark.parametrize("term", ["m:x", "I(m**2)", "I(d*x)"])
def test_mediation_refuses_terms_built_from_the_mediator(term):
    rng = np.random.default_rng(1)
    n = 200
    d = pd.DataFrame({"x": rng.normal(size=n), "d": rng.integers(0, 2, n)})
    d["m"] = d.d + d.x + rng.normal(size=n)
    d["y"] = d.d + d.m + rng.normal(size=n)
    with pytest.raises(MethodIncompatibility, match="computed from the"):
        sp.mediate_interventional(
            d, "y", "d", "m", covariates=["x", term], n_mc=20, n_boot=5
        )


def test_qreg_on_a_mass_of_ties_reports_missing_standard_errors():
    """70% of the outcomes are zero: the sparsity estimate at the median is
    zero. A standard error of 0 read as an exact coefficient."""
    rng = np.random.default_rng(0)
    n = 300
    d = pd.DataFrame({"x": rng.normal(size=n)})
    d["y"] = np.where(rng.random(n) < 0.85, 0.0, rng.exponential(size=n))
    with pytest.warns(UserWarning, match="density of the outcome"):
        r = sp.qreg("y ~ x", data=d, quantile=0.5)
    assert np.isnan(r.std_errors).all()


def test_garch_standard_errors_are_the_exact_hessians():
    """Central differences of the analytic score at two step sizes agree
    when the step is small enough. Next to an explosive root 1e-5 was not
    (2% in a GARCH(2,2)); here the OIM is compared with a Richardson
    extrapolation on the log likelihood itself."""
    rng = np.random.default_rng(2)
    n = 600
    e, h = np.zeros(n), np.ones(n)
    for t in range(1, n):
        h[t] = 0.1 + 0.15 * e[t - 1] ** 2 + 0.75 * h[t - 1]
        e[t] = np.sqrt(h[t]) * rng.normal()
    g = _quiet(sp.garch, e, p=1, q=1, mean=False)
    b = np.asarray(g.params, dtype=float)
    h0 = float(np.mean(e**2))

    def ll(th):
        v = np.empty(n)
        prev_e, prev_h = h0, h0
        for t in range(n):
            v[t] = th[0] + th[1] * prev_e + th[2] * prev_h
            prev_e, prev_h = e[t] ** 2, v[t]
        return -0.5 * np.sum(np.log(2 * np.pi) + np.log(v) + e**2 / v)

    assert ll(b) == pytest.approx(g.log_likelihood, abs=1e-6)

    def hess(s):
        k = np.eye(3) * s
        return np.array(
            [
                [
                    (
                        ll(b + k[i] + k[j])
                        - ll(b + k[i] - k[j])
                        - ll(b - k[i] + k[j])
                        + ll(b - k[i] - k[j])
                    )
                    / (4 * s * s)
                    for j in range(3)
                ]
                for i in range(3)
            ]
        )

    H = (4 * hess(1e-3) - hess(2e-3)) / 3
    se = np.sqrt(np.diag(np.linalg.inv(-H)))
    np.testing.assert_allclose(np.asarray(g.std_errors, dtype=float), se, rtol=1e-3)


def test_mprobit_result_survives_pickling():
    rng = np.random.default_rng(0)
    n = 200
    X = rng.normal(size=(n, 3))
    c = (0.8 * X + rng.normal(size=(n, 3))).argmax(axis=1)
    d = pd.DataFrame(
        {
            "id": np.repeat(np.arange(n), 3),
            "alt": np.tile(list("abc"), n),
            "price": X.ravel(),
            "ch": (np.tile(np.arange(3), n) == np.repeat(c, 3)).astype(int),
        }
    )
    m = sp.mprobit(d, y="ch", x=["price"], chid="id", alt="alt", n_points=30)
    back = pickle.loads(pickle.dumps(m))
    pd.testing.assert_series_equal(back.params, m.params)
    effects = [m._choice_effect("price", j, "b")[0] for j in "abc"]
    assert sum(effects) == pytest.approx(0.0, abs=1e-8)  # probabilities add to 1
    assert back._choice_effect("price", "a", "b") == m._choice_effect("price", "a", "b")


def test_streg_proportional_hazards_is_translated():
    """Stata 18 ``streg x z, dist(weibull) nohr`` (see
    test_book_problems_dec02): x = -0.81899857278 (0.06330556833), ln_p =
    0.39488521455. The translation was refused."""
    rng = np.random.default_rng(2)
    n = 500
    x = rng.normal(size=n)
    z = rng.binomial(1, 0.4, n)
    t = np.exp(1 + 0.5 * x - 0.3 * z) * rng.weibull(1.5, n)
    c = rng.exponential(8, n)
    d = pd.DataFrame(dict(t=np.minimum(t, c), e=(t <= c).astype(int), x=x, z=z))
    r = sp.stata("stset t, failure(e)\nstreg x z, dist(weibull) nohr", d)
    assert r.params["x"] == pytest.approx(-0.81899857278, rel=1e-8)
    assert r.std_errors["x"] == pytest.approx(0.06330556833, rel=1e-8)
    assert r.params["ln_p"] == pytest.approx(0.39488521455, rel=1e-8)
    # `time` is the other metric of the same fit: b_ph = -b_aft * p
    aft = sp.stata("stset t, failure(e)\nstreg x z, dist(weibull) time", d)
    p = np.exp(r.params["ln_p"])
    assert r.params["x"] == pytest.approx(-aft.params["x"] * p, rel=1e-8)
    out = sp.from_stata("streg x, dist(gompertz) time")
    assert "error" in {k for k, v in out.items() if v} or not out.get("ok", True)


def test_lassopack_rlasso_converges_on_correlated_columns():
    """lassopack stops at 1e-10 on standardised coefficients; the 1e-5 on the
    raw ones left a polynomial in one variable short of the optimum, by an
    amount that depended on the units of the columns."""
    rng = np.random.default_rng(3)
    n = 2000
    e = rng.uniform(0, 4, n)
    powers = [e, e**2 / 10, e**3 / 100, e**4 / 1000]
    X = np.column_stack(powers + [rng.normal(size=n) for _ in range(20)])
    y = np.sin(e) * 2 + 0.2 * X[:, 4] + 0.2 * rng.normal(size=n)
    control = {"iteration": "lassopack"}
    fit = sp.rlasso(X, y, post=False, control=control)
    resid = y - np.ravel(fit.predict(X))
    # lassopack `rlasso` in Stata 18 on the same data: RSS 282.69090988
    assert resid @ resid == pytest.approx(282.69090988, rel=1e-9)
    big = sp.rlasso(X * 1000, y, post=False, control=control)
    np.testing.assert_allclose(big.beta * 1000, fit.beta, rtol=1e-9, atol=1e-12)


def test_statespace_standard_errors_do_not_depend_on_the_units_of_the_data():
    """Rescaling y rescales the loadings and variances and nothing else. The
    Hessian step was up to one standard error wide for small parameters, which
    moved their standard errors by 4e-3 here."""

    def ratios(scale):
        rng = np.random.default_rng(1)
        s = np.zeros(300)
        for i in range(1, 300):
            s[i] = 0.8 * s[i - 1] + rng.normal()
        Y = (np.c_[0.5 * s, 0.4 * s] + rng.normal(size=(300, 2))) * scale

        def build(th):
            p, g1, g2, v1, v2 = th
            return {
                "F": np.array([[p]]),
                "Q": np.eye(1),
                "G": np.array([[g1], [g2]]),
                "R": np.diag([v1, v2]),
            }

        start = [0.7, 0.5 * scale, 0.4 * scale, scale**2, scale**2]
        m = sp.statespace(Y, build, start, param_names=list("abcde"))
        units = np.array([1, scale, scale, scale**2, scale**2])
        return np.asarray(m.std_errors) / units

    np.testing.assert_allclose(ratios(0.007), ratios(1.0), rtol=2e-6)


def test_interior_maximum_is_judged_without_units():
    """A sharply identified parameter has scores so large that their sum is
    rounding and still exceeds 1e-3 in its natural scale. That is a maximum
    (Windows dropped the standard errors of the federal funds ARCH(2))."""
    from statspai.timeseries._garch_exog import interior_maximum

    rng = np.random.default_rng(0)
    S = rng.normal(size=(500, 3)) * np.array([1.0, 1e4, 10.0])
    S -= S.mean(axis=0)
    S[0, 1] += 2e-3
    scale = np.ones(3)
    assert abs(S[:, 1].sum()) > 1e-3
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert interior_maximum(S, scale)
        assert interior_maximum(S, np.array([1e-3, 1.0, 1e3]))
    # a likelihood that still rises: the mean score is 0.3 of its spread
    with pytest.warns(RuntimeWarning, match="not an interior maximum"):
        assert not interior_maximum(S + np.array([0.3, 0.0, 0.0]), scale)
    with pytest.warns(RuntimeWarning):
        assert not interior_maximum(np.full((500, 3), np.nan), scale)
