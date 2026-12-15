"""Options, refusals and exact continuation of the Bayesian tools whose
posteriors are checked in ``tests/reference_parity``."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import (
    AssumptionWarning,
    DataInsufficient,
    MethodIncompatibility,
    NumericalInstability,
)

SHORT = dict(draws=60, burnin=40, seed=3)


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(0)
    n = 80
    d = pd.DataFrame({"x": rng.normal(size=n), "z": rng.uniform(1, 3, size=n)})
    u = rng.normal(size=n)
    d["y"] = 1 + 0.5 * d["x"] + rng.normal(size=n)
    d["d"] = np.digitize(d["z"] - 2 + u, [-0.6, 0.6])
    d["yo"] = np.digitize(0.5 * d["d"] + 0.4 * u + rng.normal(size=n), [0.2, 1.2])
    d["b"] = (d["x"] + rng.logistic(size=n) > 0).astype(int)
    d["t"] = rng.exponential(np.exp(-0.5 * d["x"])) + 0.01
    d["e"] = (rng.uniform(size=n) < 0.7).astype(int)
    d["when"] = np.arange(n)
    return d


def fits(df):
    reg, nl = sp.bayes_regress, "y ~ {a} + {b} * x"
    pr = {"a": "normal(0, sd=5)", "b": "normal(0, sd=5)", "sigma": "half_cauchy(0, 2)"}
    return {
        "cauchy": lambda **k: reg("y ~ x", df, coef_prior="cauchy(0, 1)", **k),
        "constraint": lambda **k: reg(
            "b ~ x", df, model="logit", constraints="x > 0", **k
        ),
        "ar": lambda **k: reg("y ~ x", df, ar=1, time="when", **k),
        "variance": lambda **k: reg("y ~ x", df, variance="np.log(z)", **k),
        "t dof": lambda **k: reg("y ~ x", df, model="t", dof="estimate", **k),
        "skewnormal": lambda **k: reg("y ~ x", df, model="skewnormal", **k),
        "acat": lambda **k: reg("yo ~ x", df, model="acat", **k),
        "cut_prior": lambda **k: reg(
            "yo ~ x", df, model="oprobit", cut_prior="normal(0, sd=2)", **k
        ),
        "pointmass": lambda **k: sp.bayes_shrink(
            "y ~ x + z + t", df, prior="pointmass", **k
        ),
        "cox": lambda **k: sp.bayes_cox("Surv(t, e) ~ x", df, **k),
        "treatment": lambda **k: sp.bayes_ordered_treatment("yo ~ x", "d ~ z", df, **k),
        "nl": lambda **k: sp.bayes_nl(nl, df, pr, **k),
    }


GIBBS = ["cauchy", "ar", "variance", "t dof", "skewnormal", "pointmass"]
METROPOLIS = ["constraint", "acat", "cut_prior", "cox", "treatment", "nl"]


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("name", GIBBS)
def test_gibbs_continuation_is_exact(df, name):
    """Same seed, same draws; 60 = 20 + 40 draws from a continued chain."""
    fit = fits(df)[name]
    whole = fit(**SHORT)
    assert whole.draws.equals(fit(**SHORT).draws)
    rest = fit(draws=40, continue_from=fit(draws=20, burnin=40, seed=3))
    assert np.allclose(rest.draws.to_numpy(), whole.draws.to_numpy(), atol=1e-12)


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("name", METROPOLIS)
def test_metropolis_continuation_is_reproducible(df, name):
    """A Metropolis run draws its proposals at once (see ``continue_from``):
    the earlier draws are kept and the new ones depend on them alone."""
    fit = fits(df)[name]
    part = fit(draws=20, burnin=40, seed=3)
    assert part.draws.equals(fit(draws=20, burnin=40, seed=3).draws)
    one, two = (fit(draws=40, continue_from=part) for _ in range(2))
    assert len(one.draws) == 60 and one.draws.equals(two.draws)
    assert np.array_equal(one.draws.to_numpy()[:20], part.draws.to_numpy())


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("sampler", ["nuts", "hmc", "griddy"])
def test_custom_sampler_continuation_is_exact(sampler):
    def ll(p):
        return float(-0.5 * np.sum((p["b"] - 1) ** 2) - p["s"])

    kw = dict(priors={"b": "flat", "s": "half_cauchy(0, 1)"}, sampler=sampler)
    init = {"b": np.zeros(2), "s": 1.0}
    whole = sp.bayes_custom(ll, init, draws=30, burnin=40, seed=1, **kw)
    part = sp.bayes_custom(ll, init, draws=10, burnin=40, seed=1, **kw)
    rest = sp.bayes_custom(ll, init, draws=20, continue_from=part, **kw)
    assert np.allclose(rest.draws.to_numpy(), whole.draws.to_numpy(), atol=1e-12)
    assert (whole.draws["s"] > 0).all()


def test_constraints_hold_in_every_draw(df):
    fit = sp.bayes_regress("y ~ x + z", df, constraints=["x < 0.4", "z > x"], **SHORT)
    assert (fit.draws["x"] < 0.4).all()
    assert (fit.draws["z"] > fit.draws["x"]).all()


REFUSED = {
    "coef_prior and conjugate": (
        lambda d: sp.bayes_regress("y ~ x", d, model="conjugate", coef_prior="flat"),
        MethodIncompatibility,
    ),
    "normal spread not named": (
        lambda d: sp.bayes_regress("y ~ x", d, coef_prior="normal(0, 10)"),
        MethodIncompatibility,
    ),
    "unknown coefficient": (
        lambda d: sp.bayes_regress("y ~ x", d, coef_prior={"q": "flat"}),
        MethodIncompatibility,
    ),
    "constraint on an unknown name": (
        lambda d: sp.bayes_regress("y ~ x", d, constraints="q > 0"),
        MethodIncompatibility,
    ),
    "autocorrelation in a logit": (
        lambda d: sp.bayes_regress("b ~ x", d, model="logit", ar=1),
        MethodIncompatibility,
    ),
    "negative weights": (
        lambda d: sp.bayes_regress("y ~ x", d.assign(w=-1.0), weights="w"),
        MethodIncompatibility,
    ),
    "cut_prior without cutpoints": (
        lambda d: sp.bayes_regress("y ~ x", d, cut_prior="normal(0, sd=1)"),
        MethodIncompatibility,
    ),
    "dof of a word": (
        lambda d: sp.bayes_regress("y ~ x", d, model="t", dof="five"),
        MethodIncompatibility,
    ),
    "g_prior of the lasso": (
        lambda d: sp.bayes_shrink("y ~ x + z + t", d, prior="lasso", g_prior=3.0),
        MethodIncompatibility,
    ),
    "unknown sampler": (
        lambda d: sp.bayes_custom(lambda t: 0.0, [0.0], sampler="slice"),
        MethodIncompatibility,
    ),
    "nl without a prior": (
        lambda d: sp.bayes_nl("y ~ {a} + {b} * x", d, {"a": "normal(0, sd=1)"}),
        MethodIncompatibility,
    ),
    "cox without events": (
        lambda d: sp.bayes_cox("t + e ~ x", d.assign(e=0)),
        DataInsufficient,
    ),
    "treatment among the regressors": (
        lambda d: sp.bayes_ordered_treatment("yo ~ x + d", "d ~ z", d),
        MethodIncompatibility,
    ),
    "quadrature in four dimensions": (
        lambda d: sp.bayes_quadrature(lambda t: -t @ t, np.zeros(4)),
        MethodIncompatibility,
    ),
    "importance sampling from zero density": (
        lambda d: sp.importance_sampling(lambda t: -np.inf, [0.0]),
        MethodIncompatibility,
    ),
    "filter without look-ahead": (
        lambda d: sp.smc_filter(
            d["y"],
            lambda g, n: g.normal(size=n),
            lambda g, x, t: x,
            lambda y, x, t: -x[:, 0] ** 2,
            method="auxiliary",
        ),
        MethodIncompatibility,
    ),
    "negative counts": (
        lambda d: sp.bayes_changepoint([1, -1, 2, 3]),
        MethodIncompatibility,
    ),
    "gaps in a series": (
        lambda d: sp.bayes_changepoint([1, np.nan, 2, 3]),
        DataInsufficient,
    ),
    "a proportion above one": (
        lambda d: sp.bayes_conjugate([0, 2, 1]),
        MethodIncompatibility,
    ),
}


@pytest.mark.parametrize("case", REFUSED)
def test_refusals_say_what_to_do(df, case):
    call, error = REFUSED[case]
    with pytest.raises(error) as info:
        call(df)
    assert str(info.value)
    assert info.value.recovery_hint


def test_filter_reports_a_period_no_particle_explains():
    with pytest.raises(NumericalInstability):
        sp.smc_filter(
            np.array([0.0, 1.0]),
            lambda g, n: np.zeros(n),
            lambda g, x, t: x,
            lambda y, x, t: np.where(x[:, 0] == y, 0.0, -np.inf),
            n_particles=50,
            seed=1,
        )


def test_filter_trajectories_end_at_the_filtered_state():
    y = np.array([0.2, 0.5, 0.1, -0.3])
    fit = sp.smc_filter(
        y,
        lambda g, n: g.normal(size=n),
        lambda g, x, t: 0.5 * x + g.normal(size=x.shape),
        lambda yt, x, t: stats.norm.logpdf(yt, x[:, 0]),
        n_particles=4000,
        keep_paths=True,
        seed=2,
    )
    paths = fit.trajectories(4000, seed=1)
    last = np.asarray(paths)[:, -1].ravel()
    se = fit.filtered["sd"].iloc[-1] / np.sqrt(1000)
    assert abs(last.mean() - fit.filtered["mean"].iloc[-1]) < 4 * se


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_cox_results(df):
    fit = sp.bayes_cox("Surv(t, e) ~ x", df, draws=400, burnin=100, seed=1)
    hr = fit.hazard_ratios()
    assert hr["lower"].iloc[0] == pytest.approx(
        np.exp(fit.table["lower"].iloc[0]), rel=1e-3
    )
    base = fit.survival(pd.DataFrame({"x": [0.0, 1.0]}), [0.2, 0.5, 1.0], seed=1)
    s = base.pivot_table(index="time", columns=base.columns[0], values="mean")
    assert (s.diff().dropna() <= 1e-12).all().all()
    assert ((s >= 0) & (s <= 1)).all().all()


@pytest.mark.filterwarnings("ignore:The chain")
def test_treatment_effects_on_probabilities_sum_to_zero(df):
    fit = sp.bayes_ordered_treatment("yo ~ x", "d ~ z", df, **SHORT)
    total = fit.effects().groupby("treatment")["estimate"].sum()
    assert np.allclose(total, 0.0, atol=1e-10)
    with pytest.warns(AssumptionWarning, match="excluded|instrument"):
        sp.bayes_ordered_treatment("yo ~ z", "d ~ z", df, **SHORT)


def test_closed_form_tail_probability_and_predictive():
    fit = sp.bayes_conjugate([1, 1, 0, 1], prior=(1, 1))
    assert float(fit.prob(above=0.5)) == pytest.approx(stats.beta(4, 2).sf(0.5))


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_prior_sensitivity_of_the_new_options_is_recorded(df):
    """What the user stated is on the result, not only in the call."""
    fit = sp.bayes_regress(
        "y ~ x", df, coef_prior={"x": "laplace(0, 0.3)"}, variance="z", **SHORT
    )
    assert "laplace" in str(fit.prior)
    assert "lnsigma2:z" in fit.draws.columns


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_tidy_takes_another_level(df):
    fit = sp.bayes_regress("y ~ x", df, **SHORT)
    t = fit.tidy(conf_level=0.5)
    assert t["lower"].iloc[1] == pytest.approx(fit.draws["x"].quantile(0.25))
    assert fit.tidy().equals(fit.tidy(conf_level=fit.level))
    with pytest.raises(MethodIncompatibility, match="level"):
        sp.bayes_conjugate([1, 0, 1]).tidy(conf_level=0.5)
