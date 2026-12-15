"""Margins after two-part count models and parametric survival models.

Known truth: closed forms, quadrature and simulation. The comparison with
Stata is in ``reference_parity/test_{twopart,survreg}_margins_parity.py``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

import statspai as sp
from statspai.exceptions import MethodIncompatibility


@pytest.fixture(scope="module")
def counts() -> pd.DataFrame:
    rng = np.random.default_rng(21)
    n = 700
    d = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n)})
    d["f"] = rng.choice(["a", "b"], size=n)
    zero = rng.uniform(size=n) < 1 / (1 + np.exp(0.4 - 0.8 * d.z))
    mu = np.exp(0.6 + 0.4 * d.x - 0.3 * (d.f == "b"))
    d["y"] = np.where(zero, 0, rng.poisson(mu * rng.gamma(2, 0.5, n)))
    # positive counts less dispersed than Poisson
    d["yp"] = np.where(zero, 0, rng.binomial(5, 1 / (1 + np.exp(-0.5 * d.x))))
    d.index = np.arange(n)[::-1] + 10
    return d


@pytest.fixture(scope="module")
def zinb(counts):
    return sp.zinb("y ~ x + C(f)", data=counts, inflate=["z", "x"])


# ------------------------------------------------------- two-part counts


def test_count_probabilities_add_up(counts, zinb) -> None:
    """The margins of Pr(0), ..., Pr(60) are a distribution whose mean is
    the margin of the expected count."""
    top = 60
    p = np.array(
        [
            sp.margins_at(zinb, counts, at={}, predict=f"pr({k})")["margin"].iloc[0]
            for k in range(top)
        ]
    )
    mean = sp.margins_at(zinb, counts, at={})["margin"].iloc[0]
    assert p.sum() == pytest.approx(1.0, abs=1e-7)
    assert p @ np.arange(top) == pytest.approx(mean, rel=1e-5)
    interval = sp.margins_at(zinb, counts, at={}, predict="pr(1,3)")
    assert interval["margin"].iloc[0] == pytest.approx(p[1:4].sum(), rel=1e-10)


def test_the_average_prediction_is_the_mean_of_predict(counts, zinb) -> None:
    for of in (None, "pr(0)"):
        each = zinb.predict(counts, what=of or "mean")
        table = sp.avg_predictions(zinb, type=of)
        assert table["estimate"].iloc[0] == pytest.approx(np.mean(each), rel=1e-10)


def test_hurdle_expected_count_fits_the_sample_mean_of_zeros(counts) -> None:
    """A logit first stage with a constant reproduces the share of zeros."""
    fit = sp.hurdle("y ~ x | z", data=counts, count_model="negbin")
    p0 = sp.avg_predictions(fit, type="pr(0)")["estimate"].iloc[0]
    assert p0 == pytest.approx(np.mean(counts.y == 0), abs=1e-8)


def test_row_order_index_and_missing_rows_do_not_matter(counts, zinb) -> None:
    ref = sp.margins(zinb, counts, predict="pr(0)")
    shuffled = counts.sample(frac=1.0, random_state=1)
    extra = counts.iloc[:5].assign(x=np.nan)
    again = sp.margins(zinb, pd.concat([shuffled, extra]), predict="pr(0)")
    np.testing.assert_allclose(again["dy/dx"], ref["dy/dx"], rtol=1e-9)
    np.testing.assert_allclose(again["se"], ref["se"], rtol=1e-9)


def test_dispersion_at_the_boundary_is_held_fixed(counts) -> None:
    """ln(alpha) has no standard error there; the margins are those of zip."""
    with pytest.warns(Warning):
        nb = sp.zinb("yp ~ x", data=counts, inflate=["z"])
    alpha = np.exp(nb.params["ln_alpha"])
    assert alpha < 1e-6  # the counts are underdispersed by construction
    with pytest.warns(Warning, match="boundary"):
        a = sp.margins(nb, counts, predict="pr(0)")
    b = sp.margins(
        sp.zip_model("yp ~ x", data=counts, inflate=["z"]), counts, predict="pr(0)"
    )
    # the two likelihoods differ by O(alpha)
    np.testing.assert_allclose(a["dy/dx"], b["dy/dx"], rtol=1e-5)
    np.testing.assert_allclose(a["se"], b["se"], rtol=1e-4)


def test_two_part_refusals(counts, zinb) -> None:
    for predict in ("pr(3,1)", "pr(-1)", "median", "pr(1.5)"):
        with pytest.raises(MethodIncompatibility) as err:
            sp.margins(zinb, counts, predict=predict)
        assert err.value.recovery_hint
    with pytest.raises(MethodIncompatibility, match="of="):
        zinb.predict(counts, of="pr(0)")  # would be ignored


# ------------------------------------------------------------- survival


@pytest.fixture(scope="module")
def times() -> pd.DataFrame:
    rng = np.random.default_rng(4)
    n = 600
    d = pd.DataFrame({"x": rng.normal(size=n), "z": rng.uniform(1, 3, n)})
    frail = rng.gamma(2.0, 0.5, n)
    d["t"] = (
        np.exp(1 + 0.5 * d.x - 0.2 * d.z) * (rng.exponential(size=n) / frail) ** 0.6
    )
    d["c"] = rng.uniform(1, 12, n)
    d["e"] = (d.t <= d.c).astype(int)
    d["t"] = np.minimum(d.t, d.c)
    d.index = np.arange(n)[::-1]
    return d


def _fit(times, dist, **kw):
    return sp.survreg("t + e ~ x + z", data=times, dist=dist, **kw)


@pytest.mark.parametrize(
    "dist", ["exponential", "weibull", "lognormal", "loglogistic", "ggamma"]
)
def test_mean_and_log_time_are_integrals_of_the_survivor_function(times, dist) -> None:
    """E(T) and E(log T) at one covariate value against ``surv(t)``."""
    fit = _fit(times, dist)
    at = {"x": 0.0, "z": 2.0}

    def surv(t: float) -> float:
        table = sp.margins_at(fit, times, at=at, predict=f"surv({t!r})")
        return float(table["margin"].iloc[0])

    def value(predict: str) -> float:
        table = sp.margins_at(fit, times, at=at, predict=predict)
        return float(table["margin"].iloc[0])

    median = value("median time")
    assert surv(median) == pytest.approx(0.5, abs=1e-9)
    assert value("median lntime") == pytest.approx(np.log(median), rel=1e-12)
    # trapezoid in log time; the grid reaches S = 1 and S = 0
    u = np.linspace(np.log(median) - 16, np.log(median) + 9, 101)
    s = np.array([surv(float(np.exp(v))) for v in u])
    assert s[0] > 1 - 1e-5 and s[-1] < 1e-4
    mean = np.exp(u[0]) + integrate.simpson(s * np.exp(u), x=u)
    # the truncated tail of the heavy-tailed families is below 0.5%
    assert value("mean time") == pytest.approx(mean, rel=5e-3)
    mean_log = u[0] + integrate.simpson(s, x=u)
    assert value("mean lntime") == pytest.approx(mean_log, abs=2e-3)


@pytest.mark.parametrize("frailty", ["gamma", "invgaussian"])
def test_unconditional_frailty_statistics_by_quadrature(times, frailty) -> None:
    fit = _fit(times, "weibull", frailty=frailty)
    theta = np.exp(fit.params["log(theta)"])
    mix = (
        stats.gamma(1 / theta, scale=theta)
        if frailty == "gamma"
        else stats.invgauss(theta, scale=1 / theta)
    )
    assert mix.mean() == pytest.approx(1.0) and mix.var() == pytest.approx(theta)
    at = {"x": 0.3, "z": 2.0}

    def value(predict: str) -> float:
        table = sp.margins_at(fit, times, at=at, predict=predict)
        return float(table["margin"].iloc[0])

    def expect(f) -> float:
        # over the quantiles, where the mixing law is uniform
        node, weight = np.polynomial.legendre.leggauss(400)
        return float(0.5 * weight @ f(mix.ppf(0.5 * (node + 1))))

    log_s = np.log(value("surv(2) alpha1"))
    assert value("surv(2) unconditional") == pytest.approx(
        expect(lambda a: np.exp(a * log_s)), rel=1e-7
    )
    sigma = np.exp(fit.params["log(sigma)"])
    shift = value("mean lntime unconditional") - value("mean lntime alpha1")
    # log alpha is singular at 0: the quadrature is good to 1e-4
    ref = -sigma * expect(np.log)
    assert shift == pytest.approx(ref, rel=1e-3, abs=1e-5)


def test_transformed_regressors_and_index(times) -> None:
    fit = sp.survreg("t + e ~ x + I(x**2) + z", data=times, dist="lognormal")
    slope = sp.margins(fit, times, variables=["x"], predict="mean lntime")
    exact = fit.params["x"] + 2 * fit.params["I(x ** 2)"] * times.x.mean()
    assert slope["dy/dx"].iloc[0] == pytest.approx(exact, rel=1e-7)


def test_survival_refusals(times) -> None:
    weibull = _fit(times, "weibull")
    gompertz = _fit(times, "gompertz")
    cases = [
        (weibull, "surv(0)"),
        (weibull, "surv"),
        (weibull, "median"),
        (weibull, "median time unconditional"),
        (_fit(times, "lognormal"), "hr"),
        (gompertz, "mean time"),
    ]
    for fit, predict in cases:
        with pytest.raises(MethodIncompatibility) as err:
            sp.margins(fit, times, predict=predict)
        assert err.value.recovery_hint


def test_interval_data_rows_open_at_both_ends_do_not_count() -> None:
    rng = np.random.default_rng(6)
    n = 300
    d = pd.DataFrame({"x": rng.normal(size=n)})
    t = np.exp(0.8 + 0.4 * d.x) * rng.weibull(1.5, n)
    d["lo"], d["hi"] = np.floor(t), np.floor(t) + 1
    d.loc[d.lo >= 3, "hi"] = np.nan
    holes = d.copy()
    holes.loc[:19, ["lo", "hi"]] = np.nan
    fit = sp.stintreg("lo + hi ~ x", data=holes, dist="weibull")
    a = sp.margins(fit, holes)
    b = sp.margins(fit, holes.iloc[20:])
    assert fit.data_info["nobs"] == 280
    np.testing.assert_allclose(a["dy/dx"], b["dy/dx"], rtol=1e-12)


def test_mixed_effects_survival_is_refused_with_a_pointer(times) -> None:
    d = times.assign(g=np.arange(len(times)) % 40)
    fit = sp.mestreg("t + e ~ x", data=d, group="g", dist="exponential")
    with pytest.raises(MethodIncompatibility, match="mestreg") as err:
        sp.margins(fit, d)
    assert "predict" in err.value.recovery_hint
