"""Estimates do not depend on the units of the data.

With the outcome times ``c`` an estimate and its standard error are ``c``
times what they were and a p-value is unchanged; with a regressor (or the
running variable, its cutoff and its bandwidth) times ``c`` the effect is
unchanged. Each function below failed one of these before 1.61.0, because a
solver stopped on an absolute tolerance, a floor or a ridge was in the units
of the data, or least squares on raw powers dropped a term.

The factors are powers of two, which are exact in floating point. The default
tolerance, 1e-7, leaves room for the rounding of the linear algebra and for
the last steps of the one-dimensional searches (Brent's method finds a
minimum to about the square root of machine precision).
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.core._binary_scale import binary_scale
from statspai.regression.quantile import _qreg_irls

UP, DOWN = 2.0**10, 2.0**-10
FACTORS = [UP, DOWN, 2.0**17, 2.0**-17]


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _smooth(cy=1.0, cx=1.0, n=120):
    rng = np.random.default_rng(1)
    d = pd.DataFrame({"x": rng.normal(size=n), "z": rng.uniform(0, 3, n)})
    d["w"] = rng.normal(size=n) + 0.5 * d.z
    d["y"] = np.sin(2 * d.x) + 0.4 * d.z + 0.5 * d.w + rng.normal(size=n) * 0.3
    d["y"] *= cy
    d["x"] *= cx
    return d


def _rd(cy=1.0, cx=1.0, n=500):
    rng = np.random.default_rng(2)
    x = rng.normal(size=n) * 0.6 + 0.1
    d = pd.DataFrame({"x": x, "w": rng.normal(size=n), "v": rng.normal(size=n)})
    d["y"] = np.sin(2 * x) + (0.5 + 0.3 * d.w) * (x >= 0) + 0.3 * d.v
    d["y"] = (d.y + rng.normal(size=n) * 0.4) * cy
    d["x"] *= cx
    return d


def _iv(cy=1.0, cx=1.0, n=400):
    rng = np.random.default_rng(8)
    z, z2, w, v = rng.normal(size=(4, n)) * np.array([[1.4], [1.0], [2.3], [1.0]])
    d = pd.DataFrame({"z": z * cx, "z2": z2, "w": w * cx})
    e = 0.5 * v + rng.normal(size=n)
    d["d"] = ((0.8 * z + 0.3 * w + v) > 0).astype(int)
    d["dc"] = 0.6 * z + 0.3 * w + 0.4 * z2 + v
    d["y"] = cy * (1 + 1.5 * d.d + 0.4 * w + e)
    d["yc"] = cy * (1 + 1.5 * d.dc + 0.4 * w + e)
    return d


def _numbers(*values):
    return np.concatenate([np.atleast_1d(np.asarray(v, dtype=float)) for v in values])


def _close(got, want, rtol=1e-7):
    """Equal up to ``rtol`` of the largest entry: an entry that happens to be
    near zero carries the rounding of the others."""
    np.testing.assert_allclose(got, want, rtol=rtol, atol=rtol * np.abs(want).max())


def test_binary_scale_is_exact():
    size = np.array([3.0e-9, 0.7, 1.0, 900.0, 0.0, np.nan])
    unit = binary_scale(size)
    assert unit[2:].tolist() == [1.0, 1024.0, 1.0, 1.0]
    assert np.all(np.frexp(unit)[0] == 0.5)  # a power of two
    assert np.array_equal(binary_scale(size * 8)[:4], unit[:4] * 8)
    x = np.random.default_rng(0).normal(size=50)
    assert np.array_equal(x / unit[0] * unit[0], x)


# --------------------------------------------------------------------------
# Bandwidth searches. ``fit(cy, cx)`` returns the numbers in the units of the
# outcome and those that must not change.
# --------------------------------------------------------------------------


def _npregress(cy, cx):
    r = sp.npregress(_smooth(cy, cx), "y", ["x"])
    return _numbers(r.fitted, r.criterion**0.5), _numbers(r.bandwidths["x"] / cx)


def _semipar(cy, cx):
    r = sp.semipar(_smooth(cy, cx), "y", ["w"], "x")
    return _numbers(r.params["w"], r.std_errors["w"]), _numbers(r.pvalues["w"])


def _smooth_coef(cy, cx):
    r = sp.smooth_coef(_smooth(cy, cx), "y", ["w"], ["x"])
    return _numbers(r.fitted), _numbers(1.0)


def _single_index(cy, cx):
    r = sp.single_index(_smooth(cy), "y", ["w", "z"])
    return _numbers(r.fitted_values()), _numbers(r.params, r.std_errors)


def _npsig(cy, cx):
    r = sp.npsig_test(_smooth(cy, cx, 80), "y", ["x", "z"], "z", n_boot=19, seed=0)
    return _numbers(1.0 * cy), _numbers(r.statistic, r.pvalue)


@pytest.mark.parametrize("c", FACTORS)
@pytest.mark.parametrize(
    "fit", [_npregress, _semipar, _smooth_coef, _single_index, _npsig]
)
def test_bandwidth_search(fit, c):
    outcome, free = fit(1.0, 1.0)
    for cy, cx in ((c, 1.0), (1.0, c)):
        got_outcome, got_free = fit(cy, cx)
        _close(got_outcome / cy, outcome)
        _close(got_free, free)


@pytest.mark.parametrize("c", FACTORS)
def test_density_search(c):
    # a density is per unit of the variable
    base = sp.npdensity(_smooth(), ["x"], bandwidth="cv_ls")
    got = sp.npdensity(_smooth(1.0, c), ["x"], bandwidth="cv_ls")
    _close(got.bandwidths["x"] / c, base.bandwidths["x"])
    _close(np.asarray(got.density) * c, np.asarray(base.density))


# --------------------------------------------------------------------------
# Regression discontinuity
# --------------------------------------------------------------------------

# R: RDHonest(y ~ x, cutoff = 0) 1.0.1 on the draw of _reference_rd(), and
# rdd::DCdensity(x, 0) 0.57. Both give these numbers with x, 1000 x and
# x / 1000 (M in units of x^-2).
_R_HONEST = {"estimate": 0.5136608, "ci": (0.2988298, 0.7284918), "M": 9.909641}
_R_MCCRARY = {"theta": 0.3426631, "se": 0.1342024, "p": 0.01066981}


def _reference_rd():
    rng = np.random.default_rng(3)
    x = rng.normal(size=1500) * 0.6 + 0.1
    y = np.sin(2 * x) + 0.5 * (x >= 0) + rng.normal(size=1500) * 0.4
    return pd.DataFrame({"x": x, "y": y})


@pytest.mark.parametrize("c", [1.0, 1000.0, 0.001])
def test_rd_honest_and_mccrary_match_r_in_any_units(c):
    d = _reference_rd()
    d["x"] *= c
    r = sp.rd_honest(d, "y", "x", 0.0)
    # seven printed digits of R
    np.testing.assert_allclose(r.estimate, _R_HONEST["estimate"], rtol=3e-7)
    np.testing.assert_allclose(r.ci, _R_HONEST["ci"], rtol=3e-7)
    np.testing.assert_allclose(r.model_info["M"] * c**2, _R_HONEST["M"], rtol=3e-7)
    m = sp.mccrary_test(d, "x", c=0.0)
    np.testing.assert_allclose(
        [m.estimate, m.se, m.pvalue], list(_R_MCCRARY.values()), rtol=3e-7
    )


def _effect(r):
    return _numbers(r.estimate, r.se, r.ci), r.pvalue


_RD_FITS = {
    "rd_honest": lambda d, c: _effect(sp.rd_honest(d, "y", "x", 0.1 * c)),
    "rd_optimized": lambda d, c: _effect(sp.rd_optimized(d, "y", "x", 0.1 * c)),
    "rd_discrete": lambda d, c: _effect(
        sp.rd_discrete(d.assign(x=np.round(d.x / c, 1) * c), "y", "x", 0.0)
    ),
    "rd_forest": lambda d, c: _effect(
        sp.rd_forest(d, "y", "x", covs=["w", "v"], c=0.1 * c, n_trees=40)
    ),
    "rd_boost": lambda d, c: _effect(
        sp.rd_boost(d, "y", "x", covs=["w", "v"], c=0.1 * c, n_estimators=20)
    ),
    "rd_lasso": lambda d, c: _effect(
        sp.rd_lasso(d, "y", "x", covs=["w", "v"], c=0.1 * c)
    ),
}


# The weights of rd_optimized come from a quadratic program and the bandwidth
# of rd_honest from a line search: 1e-5 is their accuracy, not a rounding
# error. Before, the largest of these errors was above one.
@pytest.mark.parametrize("c", [UP, DOWN])
@pytest.mark.parametrize("name", sorted(_RD_FITS))
def test_rd_effects(name, c):
    n = 200 if name == "rd_optimized" else 500
    fit = _RD_FITS[name]
    base, p = fit(_rd(n=n), 1.0)
    for cy, cx in ((c, 1.0), (1.0, c)):
        got, got_p = fit(_rd(cy, cx, n), cx)
        _close(got / cy, base, rtol=1e-5)
        np.testing.assert_allclose(got_p, p, rtol=1e-3, atol=1e-12)


@pytest.mark.parametrize("c", FACTORS)
def test_rd_covariate_units(c):
    d, e = _rd(), _rd()
    e["w"] *= c
    a = sp.rd_lasso(d, "y", "x", covs=["w", "v"], c=0.1)
    b = sp.rd_lasso(e, "y", "x", covs=["w", "v"], c=0.1)
    _close(_effect(b)[0], _effect(a)[0])
    for learner in ("ridge", "lasso", "boost"):
        a = sp.rd_flex(d, "y", "x", 0.1, ["w", "v"], learner=learner, random_state=0)
        b = sp.rd_flex(e, "y", "x", 0.1, ["w", "v"], learner=learner, random_state=0)
        _close(_effect(b)[0], _effect(a)[0])

    def posterior(data):
        r = sp.rd_bayes_hte(data, "y", "x", ["w"], 0.1, 0.8)
        return _numbers(r.posterior_mean, r.posterior_sd, r.posterior_ci, r.cate)

    _close(posterior(e), posterior(d))
    _close(posterior(_rd(c)) / c, posterior(d))


@pytest.mark.parametrize("c", FACTORS)
def test_rdhte_covariate_units(c):
    d, e = _rd(), _rd()
    e["w"] *= c
    a = sp.rdhte(d, "y", "x", "w", c=0.1, h=0.8)
    b = sp.rdhte(e, "y", "x", "w", c=0.1, h=0.8)
    _close(_numbers(b.estimate, b.se), _numbers(a.estimate, a.se))


# --------------------------------------------------------------------------
# Instrumental variables, quantiles, Gaussian processes
# --------------------------------------------------------------------------


@pytest.mark.parametrize("c", FACTORS)
def test_ivmte_bounds(c):
    def fit(cy, cx, **kw):
        b = sp.ivmte_bounds("y", "d", ["z"], ["w"], data=_iv(cy, cx), **kw)
        return _numbers(b.lower_bound, b.upper_bound) / cy

    for kw in ({}, {"criterion_tol": 1e-4}):
        base = fit(1.0, 1.0, **kw)
        _close(fit(c, 1.0, **kw), base)
        _close(fit(1.0, c, **kw), base)
        # not a power of two: the slack is in standard deviations
        _close(fit(1000.0, 1.0, **kw), base)
    boxed = fit(1.0, 1.0, bounds_outcome=(-8.0, 10.0))
    _close(fit(c, 1.0, bounds_outcome=(-8.0 * c, 10.0 * c)), boxed)


@pytest.mark.parametrize("c", FACTORS)
@pytest.mark.parametrize("model", ["logit", "probit", "linear"])
def test_mte(model, c):
    def fit(cy, cx):
        r = sp.mte("y", "d", ["z"], ["w"], _iv(cy, cx), propensity_model=model)
        scale = np.array([1.0, cx])  # theta is per unit of [1, w]
        return (
            _numbers(r.ate, r.ate_se, r.att, r.atu, r.mte_curve["se"]) / cy,
            np.ravel(r.theta1_se * scale) / cy,
        )

    base = fit(1.0, 1.0)
    for units in ((c, 1.0), (1.0, c)):
        for got, want in zip(fit(*units), base):
            _close(got, want)


@pytest.mark.parametrize("instruments", [["z"], ["z", "z2"]])
def test_ivqreg(instruments):
    def fit(cy, cx):
        r = sp.ivqreg(_iv(cy, cx, 200), "yc", "dc", instruments, ["w"])
        return r.params.to_numpy() * np.array([1.0, 1.0, cx]) / cy

    base = fit(1.0, 1.0)
    for c in (UP, DOWN, 1000.0):
        _close(fit(c, 1.0), base, rtol=2e-6)  # the stopping rule of Brent
        _close(fit(1.0, c), base, rtol=2e-6)


@pytest.mark.parametrize("c", [UP, DOWN])
def test_weak_iv_sets_and_posterior(c):
    for name in ("anderson_rubin_ci", "conditional_lr_ci", "k_test_ci"):
        f = getattr(sp.iv, name)
        a = f("yc", "dc", ["z", "z2"], ["w"], data=_iv(n=200))
        b = f("yc", "dc", ["z", "z2"], ["w"], data=_iv(c, 1.0, 200))
        _close(_numbers(b.lower, b.upper) / c, _numbers(a.lower, a.upper))

    def posterior(cy):
        return sp.iv.bayesian_iv(
            "yc",
            "dc",
            ["z", "z2"],
            ["w"],
            data=_iv(cy),
            prior_sd=10.0 * cy,
            n_draws=1500,
            n_warmup=300,
            random_state=0,
        )

    a, b = posterior(1.0), posterior(c)
    _close(b.posterior_draws / c, a.posterior_draws)
    # the chain moves: near the best acceptance rate of a random walk, 0.44
    assert 0.3 < b.acceptance_rate < 0.6
    tsls = sp.ivreg("yc ~ (dc ~ z + z2) + w", data=_iv())
    # flat prior, strong instruments: the posterior is the 2SLS sampling law.
    # 1500 correlated draws have a Monte Carlo error of a few percent of sd.
    assert abs(a.posterior_mean - tsls.params["dc"]) < 0.3 * a.posterior_sd
    assert 0.8 < a.posterior_sd / tsls.std_errors["dc"] < 1.25


def test_bayesian_iv_warns_when_the_default_prior_binds():
    with pytest.warns(sp.exceptions.StatsPAIWarning, match="default prior"):
        r = sp.iv.bayesian_iv(
            "yc", "dc", ["z"], data=_iv(UP), n_draws=200, n_warmup=50, random_state=0
        )
    assert len(r.extra["warnings"]) == 1


@pytest.mark.parametrize("c", FACTORS)
def test_quantile_helpers(c):
    d = _iv(n=300)
    X = np.column_stack([np.ones(300), d.dc, d.w])
    y = d.yc.to_numpy()
    _close(_qreg_irls(y * c, X, 0.3) / c, _qreg_irls(y, X, 0.3))
    # quantreg's constant, 1.5e-8 in the units of the outcome, is capped at
    # 1e-6 residual standard deviations: that is the tolerance for 'nid'
    for vce, rtol in (("nid", 5e-6), ("powell", 1e-7), ("robust", 1e-7)):
        a = sp.qreg(d, "yc ~ dc + w", quantile=0.3, vce=vce)
        b = sp.qreg(d.assign(yc=y * c), "yc ~ dc + w", quantile=0.3, vce=vce)
        _close(_numbers(b.estimate, b.se) / c, _numbers(a.estimate, a.se), rtol)


def test_powell_se_of_an_outcome_in_large_units():
    # the density of an outcome with a standard deviation of 1e8 is 4e-9,
    # below the floor of 1e-6 that used to be put under it
    d = _iv(n=300)
    a = sp.qreg(d, "yc ~ dc + w", vce="powell")
    b = sp.qreg(d.assign(yc=d.yc * 2.0**26), "yc ~ dc + w", vce="powell")
    _close(b.se / 2.0**26, a.se)


@pytest.mark.parametrize("c", FACTORS)
def test_gaussian_processes(c):
    new = pd.DataFrame({"x": [-0.5, 0.3], "z": [1.0, 2.0]})

    def local(cy):
        fit = sp.local_gp(_smooth(cy), "y", ["x", "z"], end=30, nugget="estimate")
        t = fit.predict_table(new)
        return _numbers(t.prediction, t.sd) / cy, _numbers(t.nugget, t.lengthscale)

    for got, want in zip(local(c), local(1.0)):
        _close(got, want)

    def full(cy, cx):
        r = sp.gp_regress("y ~ x", _smooth(cy, cx, 60), seed=0, restarts=1)
        unit = np.array([cx, cy**2, cy**2, cy])
        return r.params.to_numpy() / unit

    _close(full(c, 1.0), full(1.0, 1.0))
    _close(full(1.0, c), full(1.0, 1.0))


def test_local_gp_finds_the_noise_of_an_outcome_in_the_thousands():
    # known truth: noise sd 0.3 around a surface that a local design of 60
    # rows follows; the surface used to be smoothed to the mean
    d = _smooth(1000.0, n=600)
    d["y"] -= 500.0 * d.w
    fit = sp.local_gp(d, "y", ["x", "z"], end=60, nugget="estimate")
    new = pd.DataFrame({"x": [-0.8, 0.0, 0.8], "z": [1.5] * 3})
    truth = 1000 * (np.sin(2 * new.x) + 0.6)
    # 60 rows leave a standard error of about 0.1 of the noise-free surface
    assert np.all(np.abs(fit.predict(new) - truth) < 300)
