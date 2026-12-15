"""``sp.bivariate_count`` / ``sp.bipoisson``: known truths and edge cases.

The comparison with ``bivcnto`` and ``mybipoisson`` is in
``reference_parity/test_count_models_b7_parity``."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import MethodIncompatibility


def _shock(n=500, seed=8, shock=0.6):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame(
        {
            "x1": rng.normal(size=n),
            "x2": (rng.random(n) < 0.5).astype(float),
            "g": rng.integers(0, 50, n),
            "w": rng.integers(1, 4, n),
            "expo": 1 + rng.random(n),
        }
    )
    v = rng.poisson(shock, n)
    d["a"] = rng.poisson(np.exp(0.3 + 0.4 * d.x1)) + v
    d["b"] = rng.poisson(np.exp(0.1 - 0.3 * d.x1 + 0.2 * d.x2)) + v
    return d


MODELS = [
    dict(model="common_shock"),
    dict(model="shared_frailty"),
    dict(model="famoye"),
    dict(model="copula", copula="normal"),
    dict(model="copula", copula="frank", dist1="nb2", dist2="poisson"),
    dict(model="copula", copula="clayton"),
]


def test_common_shock_likelihood_written_out():
    # Pr(j, k) = sum_v Poisson(v) Poisson(j - v) Poisson(k - v)
    d = _shock()
    fit = sp.bipoisson("a ~ x1", "b ~ x1 + x2", data=d)
    p = fit.params
    m1 = np.exp(p["a:Intercept"] + p["a:x1"] * d.x1)
    m2 = np.exp(p["b:Intercept"] + p["b:x1"] * d.x1 + p["b:x2"] * d.x2)
    m0 = np.exp(p.iloc[-1])
    prob = np.zeros(len(d))
    for v in range(int(min(d.a.max(), d.b.max())) + 1):
        prob += (
            stats.poisson.pmf(v, m0)
            * stats.poisson.pmf(d.a - v, m1)
            * stats.poisson.pmf(d.b - v, m2)
        )
    assert fit.model_info["ll"] == pytest.approx(np.log(prob).sum(), abs=1e-9)
    assert fit.model_info["dependence"]["estimate"] == pytest.approx(m0, rel=1e-12)
    np.testing.assert_allclose(fit.predict(what="n1"), m1 + m0, rtol=1e-12)
    np.testing.assert_allclose(fit.predict(what="cov"), m0, rtol=1e-12)
    corr = m0 / np.sqrt((m1 + m0) * (m2 + m0))
    np.testing.assert_allclose(fit.predict(what="corr"), corr, rtol=1e-10)


@pytest.mark.parametrize("opts", MODELS)
def test_joint_probabilities(opts):
    # the probabilities sum to one, their margins are the two counts'
    # distributions and their moments are the predicted ones
    # (Famoye's factor allows only a weak association)
    d = _shock(300, shock=0.2)
    fit = sp.bivariate_count("a ~ x1", "b ~ x1", data=d, **opts)
    row = d.iloc[[4]]
    size = 24
    P = np.array(
        [
            [fit.predict(row, what=f"pr({j},{k})")[0] for k in range(size)]
            for j in range(size)
        ]
    )
    j = np.arange(size)
    assert P.sum() == pytest.approx(1, abs=1e-8)
    n1, n2 = (fit.predict(row, what=w)[0] for w in ("n1", "n2"))
    assert j @ P.sum(axis=1) == pytest.approx(n1, rel=1e-6)
    assert j @ P.sum(axis=0) == pytest.approx(n2, rel=1e-6)
    cov = j @ P @ j - n1 * n2
    assert fit.predict(row, what="cov")[0] == pytest.approx(cov, rel=1e-5)


@pytest.mark.parametrize("opts", MODELS)
def test_independence_test_compares_with_separate_fits(opts):
    d = _shock(300)
    fit = sp.bivariate_count("a ~ x1", "b ~ x1 + x2", data=d, **opts)
    one = sp.count_reg("a ~ x1", data=d, dist=opts.get("dist1", "poisson"))
    two = sp.poisson("b ~ x1 + x2", data=d)
    apart = one.model_info["ll"] + two.model_info["ll"]
    chi2 = fit.model_info["lr_independence"]["chi2"]
    assert chi2 == pytest.approx(2 * (fit.model_info["ll"] - apart), abs=1e-6)


def test_negative_association():
    rng = np.random.default_rng(1)
    n = 300
    u = stats.norm.cdf(rng.multivariate_normal([0, 0], [[1, -0.6], [-0.6, 1]], n))
    d = pd.DataFrame({"x": rng.normal(size=n)})
    d["a"] = stats.poisson.ppf(u[:, 0], np.exp(0.8 + 0.3 * d.x))
    d["b"] = stats.poisson.ppf(u[:, 1], np.exp(1.0 - 0.2 * d.x))
    fit = sp.bivariate_count("a ~ x", "b ~ x", data=d, model="copula")
    dep = fit.model_info["dependence"]
    assert abs(dep["estimate"] + 0.6) < 3 * dep["std_error"]
    # a common shock cannot be negative: it goes to zero, with a warning, and
    # what is left are the two Poisson regressions
    with pytest.warns(Warning, match="no positive association"):
        zero = sp.bipoisson("a ~ x", "b ~ x", data=d)
    pois = sp.poisson("a ~ x", data=d)
    np.testing.assert_allclose(
        zero.params[["a:Intercept", "a:x"]], pois.params, atol=1e-4
    )
    np.testing.assert_allclose(
        zero.std_errors[["a:Intercept", "a:x"]], pois.std_errors, rtol=1e-3
    )
    assert np.isnan(zero.std_errors.iloc[-1])


def test_frequency_weights_are_repeated_rows():
    d = _shock(200)
    long = d.loc[d.index.repeat(d.w)].reset_index(drop=True)
    a = sp.bipoisson("a ~ x1", "b ~ x1", data=d, weights="w", weights_as="frequency")
    b = sp.bipoisson("a ~ x1", "b ~ x1", data=long)
    np.testing.assert_allclose(a.params, b.params, atol=1e-7)
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-6)


def test_one_cluster_per_row_is_the_robust_variance():
    d = _shock(300)
    d["row"] = np.arange(len(d))
    a = sp.bipoisson("a ~ x1", "b ~ x1", data=d, cluster="row")
    b = sp.bipoisson("a ~ x1", "b ~ x1", data=d, vce="robust")
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-10)


def test_order_of_the_equations_does_not_matter():
    d = _shock(300)
    a = sp.bivariate_count("a ~ x1", "b ~ x2", data=d, model="famoye")
    b = sp.bivariate_count("b ~ x2", "a ~ x1", data=d, model="famoye")
    assert a.model_info["ll"] == pytest.approx(b.model_info["ll"], abs=1e-8)
    assert a.params["a:x1"] == pytest.approx(b.params["a:x1"], abs=1e-6)


def test_shock_with_regressors_and_exposure():
    d = _shock(400)
    plain = sp.bipoisson("a ~ x1", "b ~ x1", data=d, lnshock=["x2"])
    assert plain.params.index[-1].endswith("x2")
    new = d.iloc[[3, 11]]
    for what in ("n1", "corr", "pr(1,0)"):
        np.testing.assert_allclose(
            plain.predict(new, what=what), plain.predict(what=what)[[3, 11]], rtol=1e-10
        )
    d["lne"] = np.log(d.expo)
    one = sp.bipoisson("a ~ x1", "b ~ x1", data=d, exposure1="expo")
    two = sp.bipoisson("a ~ x1", "b ~ x1", data=d, offset1="lne")
    np.testing.assert_allclose(one.params, two.params, atol=1e-8)


def test_missing_rows_are_dropped_from_both_equations():
    d = _shock(300)
    holes = d.copy()
    holes.loc[5, "x2"] = np.nan  # in the second equation only
    holes.index = [f"r{i}" for i in range(len(d))]
    a = sp.bipoisson("a ~ x1", "b ~ x1 + x2", data=holes)
    b = sp.bipoisson("a ~ x1", "b ~ x1 + x2", data=d.drop(5))
    np.testing.assert_allclose(a.params, b.params, atol=1e-8)
    assert a.data_info["nobs"] == 299


@pytest.mark.parametrize(
    "opts",
    [
        dict(model="sarmanov"),
        dict(model="copula", copula="gumbel"),
        dict(model="copula", dist1="geometric"),
        dict(model="copula", lnshock=["x2"]),
        dict(model="common_shock", dist1="nb2"),
    ],
)
def test_refusals(opts):
    with pytest.raises(MethodIncompatibility):
        sp.bivariate_count("a ~ x1", "b ~ x1", data=_shock(80), **opts)


def test_refuses_fractional_outcomes():
    d = _shock(80)
    d["b"] = d.b + 0.5
    with pytest.raises(MethodIncompatibility):
        sp.bipoisson("a ~ x1", "b ~ x1", data=d)
