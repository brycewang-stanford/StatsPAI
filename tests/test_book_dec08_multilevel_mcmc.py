"""December 2026 book reports: ``sp.mixed`` boundary fits, ``sp.lrtest(force=)``,
``sp.bayes_mixed`` (observation-level effects, ``trials=``, ``family='negbin'``)
and ``sp.bayes_custom``.

Exact-posterior evidence for the samplers is in
``tests/reference_parity/test_bayes_mixed_families_exact_posterior.py`` and
``tests/reference_parity/test_bayes_custom_exact_posterior.py``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import (
    ConvergenceWarning,
    DataInsufficient,
    MethodIncompatibility,
)

# ---------------------------------------------------------------------------
# sp.mixed: a variance whose maximum is zero is reported as zero
# ---------------------------------------------------------------------------


def _boundary_frame() -> pd.DataFrame:
    # 30 groups of 3 with negatively correlated errors within groups, so the
    # ML / REML between-group variance is zero (written to CSV for Stata)
    rng = np.random.default_rng(7)
    g = np.repeat(np.arange(30), 3)
    x = np.round(rng.normal(size=90), 3)
    e = rng.normal(size=90)
    e = e - 0.6 * pd.Series(e).groupby(g).transform("mean").to_numpy()
    y = np.round(1 + 0.5 * x + e, 3)
    return pd.DataFrame({"y": y, "x": x, "g": g})


def test_mixed_ml_boundary_is_exactly_zero():
    # Stata 18 on the same CSV:
    #   xtreg y x, mle   -> sigma_u = 0, sigma_e^2 = .64826960292974356,
    #                       e(ll) = -108.199280302085938
    #   regress y x      -> e(rss) = 58.34426426369709 (ML sigma2 = rss / 90)
    # sp.mixed stopped at var(_cons) ~ 1e-9 before the fix.
    d = _boundary_frame()
    r = sp.mixed(d, "y", ["x"], "g", method="ml")
    assert r.variance_components["var(_cons)"] == 0.0
    assert r.on_boundary
    assert r.icc == 0.0
    # closed form at G = 0: the ML residual variance is RSS / n
    assert r.variance_components["var(Residual)"] == pytest.approx(
        58.34426426369709 / 90, rel=1e-9
    )
    assert r.log_likelihood == pytest.approx(-108.199280302085938, rel=1e-12)
    # no standard errors on the boundary (Stata prints "."), LR test 0 / p 1
    assert r.variance_components_se == {}
    assert r._lr_test["chi2"] == 0.0 and r._lr_test["p"] == 1.0
    # fixed effects are OLS; their SE uses the ML variance: Stata regress
    # _se[x] = .0998832038 times sqrt(88 / 90)
    assert r.fixed_effects["x"] == pytest.approx(0.4131608685, abs=1e-9)
    assert r.std_errors["x"] == pytest.approx(
        0.09988320381 * np.sqrt(88 / 90), rel=1e-8
    )


def test_mixed_reml_boundary_matches_stata():
    # Stata 18: mixed y x || g:, reml -> e(ll) = -111.131828204596 (Stata stops
    # at var(_cons) = 5.7e-11), var(Residual) = .663003003 = regress e(rmse)^2
    # = .663003002996557789, _se[x] = .09988320381361
    d = _boundary_frame()
    r = sp.mixed(d, "y", ["x"], "g", method="reml")
    assert r.variance_components["var(_cons)"] == 0.0
    assert r.on_boundary
    assert r.variance_components["var(Residual)"] == pytest.approx(
        0.663003002996557789, rel=1e-9
    )
    # ours sits at the boundary maximum, Stata 5.7e-11 inside it
    assert r.log_likelihood == pytest.approx(-111.131828204596, abs=1e-8)
    assert r.std_errors["x"] == pytest.approx(0.09988320381361, rel=1e-8)
    assert "boundary" in r.summary()


def test_mixed_interior_fit_is_not_on_boundary():
    rng = np.random.default_rng(42)
    g = np.repeat(np.arange(30), 10)
    x = rng.normal(size=300)
    y = 2.0 + 0.5 * x + rng.normal(0, 1.0, 30)[g] + rng.normal(0, 0.5, 300)
    r = sp.mixed(pd.DataFrame({"y": y, "x": x, "g": g}), "y", ["x"], "g")
    assert not r.on_boundary
    assert r.variance_components["var(_cons)"] > 0.5
    assert set(r.variance_components_se) == set(r.variance_components)


# ---------------------------------------------------------------------------
# sp.lrtest(force=True)
# ---------------------------------------------------------------------------


def _ordinal_frame(n=80):
    # the frame of tests/test_book_dec08_ldv.py::_frame
    i = np.arange(n)
    x1 = ((i * 37) % 17) / 4.0
    x2 = ((i * 11) % 7) - 3.0
    u = ((i * 53) % 29) / 29.0 - 0.5
    v = ((i * 19) % 23) / 23.0 - 0.5
    lat = 0.5 * x1 - 0.4 * x2 + 3.0 * u
    m = np.where(lat + 2 * v > 2.0, 3, np.where(lat - 2 * v < 0.5, 1, 2))
    return pd.DataFrame({"m": m, "x1": x1, "x2": x2})


def test_lrtest_force_ologit_in_mlogit():
    # Stata 18: ologit m x1 x2; est sto o; mlogit m x1 x2; est sto ml;
    #           lrtest o ml, force -> chi2(2) = 24.947504222302,
    #           Prob > chi2 = .000003825765
    d = _ordinal_frame()
    o = sp.ologit("m ~ x1 + x2", data=d)
    ml = sp.mlogit("m ~ x1 + x2", data=d)
    with pytest.warns(UserWarning, match="different models"):
        r = sp.lrtest(o, ml, force=True)
    assert r.chi2 == pytest.approx(24.947504222302, rel=1e-8)
    assert r.df == 2.0
    assert r.p_value == pytest.approx(0.000003825765, rel=1e-6)


def test_lrtest_without_force_still_refuses_different_models():
    d = _ordinal_frame()
    o = sp.ologit("m ~ x1 + x2", data=d)
    ml = sp.mlogit("m ~ x1 + x2", data=d)
    with pytest.raises(MethodIncompatibility, match="force=True"):
        sp.lrtest(o, ml)


# ---------------------------------------------------------------------------
# MEGLMResult.std_errors (mcnulty D3): the same numbers as .bse
# ---------------------------------------------------------------------------


def test_meglm_std_errors_equal_bse():
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(25), 8)
    x = rng.normal(size=200)
    p = 1 / (1 + np.exp(-(-0.3 + 0.8 * x + rng.normal(0, 0.7, 25)[g])))
    d = pd.DataFrame({"y": (rng.uniform(size=200) < p).astype(int), "x": x, "g": g})
    fit = sp.melogit(d, "y", ["x"], "g")
    pd.testing.assert_series_equal(fit.std_errors, fit.bse)


# ---------------------------------------------------------------------------
# sp.bayes_mixed: observation-level effects, trials=, negbin
# ---------------------------------------------------------------------------


def _counts(seed=3, G=30, T=5):
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(G), T)
    x = rng.normal(size=G * T)
    eta = 0.5 + 0.4 * x + rng.normal(scale=0.6, size=G)[g]
    mu = np.exp(eta)
    c = rng.negative_binomial(2.0, 2.0 / (2.0 + mu))
    n = rng.integers(1, 8, size=G * T)
    s = rng.binomial(n, 1 / (1 + np.exp(-(eta - 0.5))))
    return pd.DataFrame({"id": g, "x": x, "c": c, "n": n, "s": s})


def test_one_observation_per_group_poisson_runs_others_refuse():
    d = _counts().assign(obs=lambda f: np.arange(len(f)))
    kw = dict(group="obs", draws=50, burnin=50, seed=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.bayes_mixed("c ~ x", d, family="poisson", **kw)
        assert fit.n_groups == len(d)
        bfit = sp.bayes_mixed("s ~ x", d, family="logit", trials="n", **kw)
        assert bfit.n_groups == len(d)
    d["b"] = (d["c"] > 1).astype(int)
    for formula, fam in (("c ~ x", "normal"), ("b ~ x", "logit"), ("c ~ x", "negbin")):
        with pytest.raises(DataInsufficient, match="single observation"):
            sp.bayes_mixed(formula, d, family=fam, **kw)
    with pytest.raises(DataInsufficient, match="random slopes"):
        sp.bayes_mixed("c ~ x", d, family="poisson", random=["x"], **kw)


def test_trials_validation():
    d = _counts()
    kw = dict(group="id", draws=50, burnin=50, seed=1)
    with pytest.raises(MethodIncompatibility, match="trials= is for family='logit'"):
        sp.bayes_mixed("c ~ x", d, family="poisson", trials="n", **kw)
    bad = d.assign(s=d["n"] + 1)
    with pytest.raises(MethodIncompatibility, match="between 0 and"):
        sp.bayes_mixed("s ~ x", bad, family="logit", trials="n", **kw)
    with pytest.raises(MethodIncompatibility, match="positive integers"):
        sp.bayes_mixed("s ~ x", d.assign(n=0), family="logit", trials="n", **kw)
    with pytest.raises(MethodIncompatibility, match="size_prior= is for"):
        sp.bayes_mixed("c ~ x", d, family="poisson", size_prior=(1, 1), **kw)


def test_trials_of_one_is_the_bernoulli_model():
    # binomial with n = 1 is the Bernoulli likelihood: same chain, draw for draw
    d = _counts().assign(one=1)
    d["b"] = (d["s"] > 0).astype(int)
    kw = dict(group="id", family="logit", draws=200, burnin=100, seed=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = sp.bayes_mixed("b ~ x", d, **kw)
        b = sp.bayes_mixed("b ~ x", d, trials="one", **kw)
    np.testing.assert_array_equal(a.draws.to_numpy(), b.draws.to_numpy())


def test_negbin_names_continuation_and_inits():
    d = _counts()
    kw = dict(group="id", family="negbin", seed=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        long = sp.bayes_mixed("c ~ x", d, draws=200, burnin=200, **kw)
        first = sp.bayes_mixed("c ~ x", d, draws=100, burnin=200, **kw)
        cont = sp.bayes_mixed("c ~ x", d, draws=100, continue_from=first, **kw)
        start = {"Intercept": 0.3, "x": 0.2, "alpha": 1.0, "var(Intercept)": 0.3}
        init_fit = sp.bayes_mixed("c ~ x", d, draws=50, burnin=50, inits=start, **kw)
    assert list(long.params.index) == ["Intercept", "x", "alpha", "var(Intercept)"]
    assert (long.draws["alpha"] > 0).all()
    # the sampler reads its random numbers iteration by iteration
    np.testing.assert_array_equal(cont.draws.to_numpy(), long.draws.to_numpy())
    assert init_fit.inits.iloc[0].to_dict() == start
    with pytest.raises(MethodIncompatibility):
        sp.bayes_mixed(
            "c ~ x", d, draws=50, burnin=50, inits={**start, "alpha": -1.0}, **kw
        )


# ---------------------------------------------------------------------------
# sp.bayes_custom: argument checks
# ---------------------------------------------------------------------------


def _lp(theta):
    return float(-0.5 * theta @ theta)


def test_bayes_custom_standard_normal_and_names():
    # the target is N(0, I): posterior mean 0, sd 1
    fit = sp.bayes_custom(_lp, [1.0, -1.0], draws=20000, burnin=1000, seed=3)
    assert list(fit.params.index) == ["theta1", "theta2"]
    t = fit.table
    assert (np.abs(t["mean"]) < 4 * t["mcse"]).all()
    assert np.allclose(t["sd"], 1.0, atol=0.05)  # 5 percent, as the reference tests
    assert fit.model == "custom" and fit.n_obs == 0


def test_bayes_custom_refuses_bad_input():
    with pytest.raises(MethodIncompatibility, match="finite log posterior"):
        sp.bayes_custom(lambda t: -np.inf, [0.0], draws=10, burnin=0)
    with pytest.raises(MethodIncompatibility, match="drop param_names"):
        sp.bayes_custom(_lp, {"a": 0.0}, param_names=["a"], draws=10)
    with pytest.raises(MethodIncompatibility, match="positive definite"):
        sp.bayes_custom(_lp, [0.0, 0.0], proposal_cov=[[1, 2], [2, 1]], draws=10)
    with pytest.raises(MethodIncompatibility, match="one number"):
        sp.bayes_custom(lambda t: np.zeros(2), [0.0, 0.0], draws=10)
    with pytest.raises(MethodIncompatibility, match="param_names has"):
        sp.bayes_custom(_lp, [0.0, 0.0], param_names=["a"], draws=10)
    with pytest.warns(ConvergenceWarning):  # 20 draws: effective size < 100
        fit = sp.bayes_custom(_lp, [0.0], draws=20, burnin=0, proposal_cov=1.0, seed=1)
    with pytest.raises(MethodIncompatibility):
        fit.predict()
    with pytest.raises(MethodIncompatibility):
        fit.log_marginal_likelihood()


def test_chain_digest_accepts_a_dataframe():
    import hashlib

    from statspai.mcmc._chains import _feed

    def digest(v):
        h = hashlib.sha256()
        _feed(h, v)
        return h.hexdigest()

    a = pd.DataFrame({"a": [1.0, 2.0]})
    assert digest(a) == digest(a.copy())
    assert digest(a) != digest(a.rename(columns={"a": "b"}))
