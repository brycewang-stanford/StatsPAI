"""Options of the Bayesian samplers that enter the likelihood or the prior,
compared without simulation: the log likelihood and the log prior density of
the fitted model at stated parameter values.

References (``_fixtures/_generate_opt27_bayes_kernels.R``): density functions
of R (``stats``, ``survival::coxph``, ``mvtnorm``, ``extraDistr``, ``brms``).
A prior read with the wrong parametrisation, or an option that does not reach
the model, changes these numbers.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "opt27_bayes_kernels_R.json").read_text(encoding="utf-8"))
RUN = {"draws": 40, "burnin": 40, "seed": 1}  # the chain is only a vehicle
B, S2 = R["b"], R["s2"]


@pytest.fixture(scope="module")
def d():
    return pd.read_csv(FX / "opt27_bayes_kernels.csv")


def same(got, want, rtol=1e-9):
    np.testing.assert_allclose(got, np.asarray(want, dtype=float), rtol=rtol)


def parts(fit, theta, own_jacobian=True):
    """Log likelihood and log prior of the reported parameters."""
    m = fit._model
    theta = np.asarray(theta, dtype=float)
    assert len(theta) == len(fit.params)
    u = m.to_u(theta[None, :])[0] if fit.model == "custom" else m.to_u(theta)
    ll = m.log_lik(theta)
    total = m.log_kernel(u)
    return ll, total - ll - (m.log_jac(u) if own_jacobian else 0.0)


LM = {"prior_var": 10.0, "sigma2_prior": (4.0, 3.0)}
VAR = {**LM, "weights": "w", "variance": "z"}
REGRESS = {
    "coef_prior": (
        "y ~ x1 + x2",
        {
            **LM,
            "model": "t",
            "dof": 4,
            "coef_prior": {"x1": "t(3, .1, .5)", "x2": "laplace(0, .3)"},
        },
    ),
    "constraint": (
        "y ~ x1 + x2",
        {**LM, "prior_mean": [0.1, 0.2, 0.3], "constraints": "x1 > 0.2"},
    ),
    "constraint_sum": (
        "y ~ x1 + x2",
        {**LM, "prior_mean": [0.1, 0.2, 0.3], "constraints": "x1 + x2 > 0"},
    ),
    "variance_exp": ("y ~ x1 + x2", {**VAR, "variance_prior": "normal(0, sd=.5)"}),
    "variance_square": (
        "y ~ x1 + x2",
        {
            **VAR,
            "variance_prior": {"z": "normal(0, var=.25)"},
            "variance_link": "square",
        },
    ),
    "variance_flat": ("y ~ x1 + x2", {**VAR, "variance_prior": "flat"}),
    "ma": ("y ~ x1 + x2", {**LM, "ma": 1}),
    "tobit": ("y ~ x1 + x2", {**LM, "model": "tobit", "lower": -0.5, "upper": 1.0}),
    "quantile": (
        "y ~ x1 + x2",
        {"prior_var": 10.0, "model": "quantile", "quantile": 0.3, "scale": 0.7},
    ),
    "trials": (
        "s ~ x1 + x2",
        {"prior_var": 4.0, "model": "logit", "trials": "m", "tune": 0.4},
    ),
}


@pytest.mark.parametrize("name", list(REGRESS))
def test_regression_kernels(d, name):
    formula, kw = REGRESS[name]
    fit = sp.bayes_regress(formula, d, **kw, **RUN)
    given = dict(zip(["Intercept", "x1", "x2"], B))
    # the coefficient of the variance function is 0.4
    given |= {"ma1": 0.45, "sigma2": S2}
    theta = [given.get(k, 0.4) for k in fit.params.index]
    same(parts(fit, theta), [R[name]["ll"], R[name]["lp"]])


CUT = {
    "cut_prior_var": {"model": "ologit", "cut_prior_var": 0.5},
    "cut_prior_gap": {
        "model": "ologit",
        "cut_prior": {"cut1": "normal(0, sd=1)", "gap": "gamma(5, scale=0.2)"},
    },
    "cut_prior_all": {"model": "oprobit", "cut_prior": "normal(0, sd=2)"},
    "acat": {
        "model": "acat",
        "cut_prior": {
            "cut1": "normal(.5, sd=1)",
            "cut2": "t(4, 0, 2)",
            "cut3": "laplace(0, 1)",
        },
    },
}


@pytest.mark.parametrize("name", list(CUT))
def test_cutpoint_priors(d, name):
    """The sampler works with the log distances of the cutpoints: their
    Jacobian turns its prior into the density of the cutpoints."""
    fit = sp.bayes_regress("o ~ x1 + x2", d, prior_var=10.0, **CUT[name], **RUN)
    cuts = np.asarray(R["cuts"])
    ll, lp = parts(fit, [*B[1:], *cuts], own_jacobian=False)
    if name != "acat":
        lp -= np.log(np.diff(cuts)).sum()
    same([ll, lp], [R[name]["ll"], R[name]["lp"]])


COX = {
    "cox_coef_prior": (
        "Surv(entry, stop, ev) ~ x1 + x2",
        {"strata": "g", "coef_prior": {"x1": "t(5, 0, 1)", "x2": "cauchy(.1, .5)"}},
    ),
    "cox_constraint": (
        "Surv(stop, ev) ~ x1 + x2",
        {
            "ties": "breslow",
            "prior_mean": 0.2,
            "prior_var": 1.0,
            "constraints": "x1 > 0",
            "tune": 0.7,
        },
    ),
    "cox_piecewise": (
        "Surv(stop, ev) ~ x1 + x2",
        {"baseline": "piecewise", "cuts": [1.0, 2.0], "baseline_prior": (2, 3)},
    ),
}


@pytest.mark.parametrize("name", list(COX))
def test_proportional_hazards_kernels(d, name):
    formula, kw = COX[name]
    fit = sp.bayes_cox(formula, d, **kw, **RUN)
    same(parts(fit, R["bc"]), [R[name]["ll"], R[name]["lp"]])


RECUR = {
    "calendar": {"timescale": "calendar"},
    "exponential": {"baseline": "exponential"},
    "piecewise": {"baseline": "piecewise", "cuts": [0.8, 2.0]},
}


@pytest.mark.parametrize("name", list(RECUR))
def test_repeated_events_without_frailty(d, name):
    fit = sp.bayes_recurrent(
        "t1 + ev ~ x1", d, id="id", frailty=False, **RECUR[name], **RUN
    )
    assert "sd:frailty" not in fit.params
    front = [-0.5, -0.2, 0.3] if name == "piecewise" else R["br"][:1]
    fit._parts["field"][0] = [*front, R["br"][1]]
    if name == "calendar":
        fit._parts["theta"][0] = np.log(R["shape"])
    same(fit.log_lik(index=[0])[0], R["recurrent"][name])


def test_nonlinear_regression_with_t_errors(d):
    fit = sp.bayes_nl(
        "y ~ {a} * exp(-{b} * z)",
        d,
        priors={
            "a": "normal(1, sd=2)",
            "b": "gamma(2, rate=1)",
            "sigma": "half_cauchy(1)",
        },
        errors="t",
        dof=3.0,
        start={"a": 1.0, "b": 0.3},
        **RUN,
    )
    m, theta = fit._model, np.array([1.2, 0.4, 0.9])
    u = m.to_u(theta[None, :])[0]
    lp = m.log_prior(theta)
    same(
        [m.log_kernel(u) - m.log_jac(u) - lp, lp], [R["nl_t"][k] for k in ("ll", "lp")]
    )


PRIORS = {
    "normal": ("normal(1, sd=2)", None),
    "t": ("t(4, .2, 1.5)", None),
    "cauchy": ("cauchy(.2, 1.5)", None),
    "laplace": ("laplace(.2, 1.5)", None),
    "uniform": ("uniform(0, 3)", None),
    "gamma": ("gamma(2, rate=3)", None),
    "invgamma": ("invgamma(2, 3)", None),
    "exponential": ("exponential(mean=2)", None),
    "beta": ("beta(2, 3)", None),
    "lognormal": ("lognormal(.3, sd=.8)", None),
    "half_normal": ("half_normal(sd=1.5)", None),
    "half_cauchy": ("half_cauchy(1.5)", None),
    "half_t": ("half_t(4, 1.5)", None),
    "cut_normal": ("normal(1, var=4)", (0, 2)),
    "cut_gamma": ("gamma(2, scale=0.3333333333333333)", (0.5, 4)),
    "cut_t": ("t(4, .2, 1.5)", (0, 1)),
}


def test_priors_and_bounds_of_a_written_density():
    """One parameter per family; the user's density is constant, so the kernel
    is the sum of the priors and the Jacobian of the bounds."""
    fit = sp.bayes_custom(
        lambda p: 0.0,
        {k: 0.6 for k in PRIORS},
        priors={k: v[0] for k, v in PRIORS.items()},
        bounds={k: v[1] for k, v in PRIORS.items() if v[1]},
        sampler="griddy",
        proposal_cov=0.1,
        grid={"normal": (-5, 5)},
        grid_points=9,
        draws=20,
        burnin=5,
        seed=1,
    )
    m, theta = fit._model, np.full(len(PRIORS), 0.6)
    each = [p.logpdf(0.6) for _, _, p in m.priors]
    same(each, [R["priors"][k] for k in PRIORS])
    same(m.log_prior(theta), sum(R["priors"].values()))


def test_arima_with_a_written_prior(d):
    """``log_prior`` receives the reported parameters by name."""
    from scipy import stats

    seen = set()

    def log_prior(p):
        seen.update(p)
        if p["sigma2"] <= 0:
            return -np.inf
        return (
            stats.norm.logpdf(p["const"], 0, 0.5)
            + stats.norm.logpdf(p["ar.L1"], 0.2, 0.3)
            - p["sigma2"]
        )

    fit = sp.bayes_arima(
        "y", d, order=(1, 1, 1), constant=True, log_prior=log_prior, **RUN
    )
    assert seen == {"const", "ar.L1", "ma.L1", "sigma2"}
    m, theta = fit._model, np.array([0.1, 0.5, 0.3, 1.4])
    same(m.user_prior(theta), R["arima"]["lp"])
    same(m.log_likelihood(0.1, np.array([0.5]), np.array([0.3]), 1.4), R["arima"]["ll"])
    # d(phi) = (1 - phi^2) du, and the same for theta; d(s2) = s2 du
    u = m.to_u(theta)[0]
    jac = np.log((1 - 0.5**2) * (1 - 0.3**2) * 1.4)
    same(m.log_kernel(u) - jac, R["arima"]["lp"] + R["arima"]["ll"])
    fixed = sp.bayes_arima("y", d, order=(1, 1, 1), **RUN)
    assert "const" not in fixed.params


def test_additive_model_families(d):
    ref = R["gam"]
    eta = np.asarray(ref["eta"])
    nb = sp.bayes_gam(
        "count ~ x2 + s(x1, k=6)",
        d.assign(off=0.5 * d["x2"]),
        family="nbinomial",
        exposure="w",
        offset="off",
        **RUN,
    )
    A, off = nb._rows(None)
    same(off, 0.5 * d["x2"])
    same(nb._parts.lik.logp(eta + off, np.log([1.7])), ref["nbinomial"])
    lo = sp.bayes_gam("s ~ x2 + s(x1, k=6)", d, family="binomial", trials="m", **RUN)
    same(lo._parts.lik.logp(eta, np.empty(0)), ref["trials"])


@pytest.fixture
def assembled(monkeypatch):
    """The latent Gaussian models handed to the sampler."""
    from statspai.mcmc import age_period_cohort, smooths

    seen = []
    for module in (age_period_cohort, smooths):

        def run(ctl, model, *args, _run=module.run_field, **kw):
            seen.append(model)
            return _run(ctl, model, *args, **kw)

        monkeypatch.setattr(module, "run_field", run)
    return seen


def test_additive_model_priors(d, assembled):
    """``k=``, ``prior_scale=``, ``smooth_prior=`` and ``family_prior=`` with
    the basis and penalty of mgcv. The coefficients of the two programs differ
    by a rotation, so the prior covariance of the curve is compared."""
    ref = R["gam_prior"]
    sp.bayes_gam(
        "y ~ x2 + s(x1)",
        d,
        k=6,
        prior_scale=1.7,
        smooth_prior=("half_cauchy", 1.5),
        family_prior=("half_normal", 0.7),
        **RUN,
    )
    m = assembled[0]
    theta = -2 * np.log([ref["sigma"], ref["sd"]])
    logp = {h.name: h.log_prior(t) for h, t in zip(m.hypers, theta)}
    same(logp["sigma"], ref["family"])
    same(logp["sd:s(x1)"], ref["smooth"])
    same(np.diag(m.P0), [0.0, ref["coef_sd"] ** -2])
    at = m.effects[0].cols
    A = np.asarray(m.A)[:, at]
    cov = A @ np.linalg.solve(m.precision(theta)[at, at], A.T)
    np.testing.assert_allclose(cov, ref["cov"], rtol=1e-7, atol=1e-9)


APC = {
    "order1": {"order": 1},
    "cohort": {},
    "period": {"drift": "period"},
    "over_period": {"drift": "period", "overdispersion": True},
}


@pytest.mark.parametrize("name", list(APC))
def test_age_period_cohort_priors(assembled, name):
    cell = pd.read_csv(FX / "opt27_bayes_apc.csv")
    ref, top = R["apc"][name], R["apc"]
    kw = {
        "covariates": "xx",
        "trials": "pop",
        "prior_var": 0.5,
        "smooth_prior": ("pc", 0.5, 0.1),
        **APC[name],
    }
    fit = sp.bayes_apc(cell, "n", "a", "p", **kw, **RUN)
    m = assembled[0]
    over = name == "over_period"
    x = np.r_[top["x"], top["age"], ref["period"], ref["cohort"]]
    x = np.r_[x, top["over"]] if over else x
    theta = -2 * np.log(top["sds"][: 3 + over])
    # the constraints the option states hold at this point
    np.testing.assert_allclose(m.C @ x, 0, atol=1e-12)
    assert len(m.C) == (2 if name == "order1" else 3)
    # a constrained effect has the density of the walk on its own subspace
    same(m.log_prior_theta(theta), ref["hyper"])
    same(m.log_field(x, theta), ref["field"])
    same(m.lik.logp(np.asarray(m.A @ x).ravel(), theta), ref["ll"])
    again = sp.bayes_apc(cell, "n", "a", "p", cohort="c", **kw, **RUN)
    pd.testing.assert_frame_equal(again.table, fit.table)
