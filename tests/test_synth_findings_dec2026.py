"""Synthetic control: sampler, intervals and placebo rules (December 2026).

What each test holds is in its docstring. References: quadrature for the
Bayesian posterior, R CausalImpact 1.4.1, R augsynth 0.2.0 and Stata
``synth_runner`` (SSC) for the numbers written out below, run on the same data.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import ConvergenceWarning, MethodIncompatibility

J, T, T0 = 9, 18, 12
ARGS = dict(outcome="y", unit="unit", time="time", treated_unit=0, treatment_time=T0)


def _panel(seed=3):
    r = np.random.default_rng(seed)
    f = r.normal(size=(T, 2)).cumsum(0) * 0.5
    load = r.uniform(0, 1.5, (J + 1, 2))
    y = r.uniform(7, 9, J + 1) + f @ load.T + r.normal(0, 0.3, (T, J + 1))
    y[T0:, 0] += 2.0
    w = r.normal(5, 2, J + 1)
    return pd.DataFrame(
        [(j, t, y[t, j], w[j] + 0.1 * t) for j in range(J + 1) for t in range(T)],
        columns=["unit", "time", "y", "x"],
    )


PANEL = _panel()


@pytest.fixture(scope="module")
def california():
    """The simulated replica (39 units, 19 pre-periods)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.california_prop99()


CALIFORNIA = dict(
    outcome="packspercapita",
    unit="state",
    time="year",
    treated_unit="California",
    treatment_time=1989,
)


# --------------------------------------------------------------------------
# Bayesian synthetic control
# --------------------------------------------------------------------------


def _posterior_by_quadrature(y1, y0, post1, post0, alpha):
    """Mean and sd of the ATT with two donors.

    ``w = sin^2(angle)`` takes the Beta(alpha, alpha) prior to
    ``(sin cos)^(2 alpha - 1)``, which a midpoint rule integrates.
    """
    scale = y1.std()
    angle = (np.arange(2000) + 0.5) / 2000 * np.pi / 2
    w = np.sin(angle) ** 2
    log_sigma = np.linspace(-6.0, 4.0, 1500)[:, None]
    gaps = (y1[:, None] - y0[:, [0]] * w - y0[:, [1]] * (1 - w)) / scale
    ssr = (gaps**2).sum(axis=0)
    # likelihood x InverseGamma(1, 1) on sigma x d(sigma) / d(log sigma)
    logp = (
        -(len(y1) + 1) * log_sigma
        - np.exp(-log_sigma)
        - 0.5 * ssr * np.exp(-2.0 * log_sigma)
        + (2 * alpha - 1) * np.log(np.sin(angle) * np.cos(angle))
    )
    p = np.exp(logp - logp.max())
    p /= p.sum()
    att = post1.mean() - post0[:, 0].mean() * w - post0[:, 1].mean() * (1 - w)
    mean = float((p * att).sum())
    return mean, float(np.sqrt((p * (att - mean) ** 2).sum()))


@pytest.mark.parametrize("alpha", [0.5, 1.0, 3.0])
def test_bayesian_posterior_matches_quadrature(alpha):
    frame = PANEL[PANEL.unit < 3]
    wide = frame.pivot(index="time", columns="unit", values="y").to_numpy()
    mean, sd = _posterior_by_quadrature(
        wide[:T0, 0], wide[:T0, 1:], wide[T0:, 0], wide[T0:, 1:], alpha
    )
    res = sp.synth(
        frame,
        method="bayesian",
        dirichlet_alpha=alpha,
        n_iter=9000,
        n_warmup=1000,
        seed=1,
        **ARGS,
    )
    # 8,000 draws: Monte Carlo error is about 0.02 posterior sd
    assert abs(res.estimate - mean) < 0.08 * sd
    np.testing.assert_allclose(res.se, sd, rtol=0.08)


def test_bayesian_seeds_agree_with_many_donors(california):
    """38 donors. The old random walk gave -1.6, -1.1 and -3.5 here; a separate
    Gibbs sampler with another move set gives -15.4 (sd 1.8) for a slightly
    different prior (on the variance)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        fits = [
            sp.synth(california, method="bayesian", seed=s, **CALIFORNIA)
            for s in (1, 2, 3)
        ]
    est = np.array([f.estimate for f in fits])
    assert np.ptp(est) < 0.35 * fits[0].se
    assert np.all(np.abs(est + 15.7) < 0.5)
    for f in fits:
        assert f.model_info["rhat_att"] < 1.05
        assert f.model_info["diagnostics"]["mcmc_convergence"]["converged"]


def test_bayesian_warns_when_the_chains_have_not_met(california):
    with pytest.warns(ConvergenceWarning, match="R-hat"):
        res = sp.synth(
            california, method="bayesian", n_iter=12, n_warmup=2, seed=1, **CALIFORNIA
        )
    record = res.model_info["diagnostics"]["mcmc_convergence"]
    assert not record["converged"]
    assert "n_iter" in record["message"]


# --------------------------------------------------------------------------
# Structural time series
# --------------------------------------------------------------------------


def test_bsts_interval_with_more_controls_than_periods(california):
    """R ``CausalImpact`` (spike-and-slab prior, 10,000 draws) on the same data:
    -20.10, sd 2.59, interval (-25.13, -15.06). The old interval was
    (-18.276, -18.273)."""
    res = sp.synth(california, method="bsts", seed=1, n_simulations=4000, **CALIFORNIA)
    assert abs(res.estimate + 20.10) < 0.5 * 2.59
    np.testing.assert_allclose(res.se, 2.59, rtol=0.15)


@pytest.mark.parametrize("model", ["local_level", "local_linear_trend"])
def test_bsts_counterfactual_is_the_gaussian_posterior(model):
    """Given the fitted scales the counterfactual is a Gaussian prediction
    with the coefficients integrated out; computed here from the joint
    covariance of all periods."""
    from statspai.synth.bsts import _fit_model, _simulate_counterfactual

    r = np.random.default_rng(0)
    n, m, k = 25, 6, 8
    X = r.normal(size=(n + m, k))
    y = X[:, 0] + r.normal(0, 0.2, n + m).cumsum() + r.normal(0, 0.3, n + m)
    trend = model == "local_linear_trend"
    fit = _fit_model(y[:n], X[:n], use_trend=trend)

    t = np.arange(n + m)
    level = np.minimum.outer(t, t) * fit["sigma_level"] ** 2
    cov = level + fit["sigma_beta"] ** 2 * X @ X.T
    cov += fit["sigma_obs"] ** 2 * np.eye(n + m) + 1e6  # 1e6: diffuse start
    if trend:
        steps = np.maximum(t[:, None] - 1 - t[None, :], 0.0)  # slope shock to level
        cov += steps @ steps.T * fit["sigma_slope"] ** 2
        cov += 1e6 * np.outer(t, t)
    a, b = slice(0, n), slice(n, n + m)
    gain = np.linalg.solve(cov[a, a], cov[a, b]).T
    mean = y[0] + gain @ (y[a] - y[0])
    var = cov[b, b] - gain @ cov[a, b]

    draws = _simulate_counterfactual(fit, X[n:], 20000, np.random.default_rng(1))
    sd = np.sqrt(np.diag(var))
    # Monte Carlo error of a mean is sd / 141, of an sd 0.5%
    np.testing.assert_allclose(draws.mean(axis=0) / sd, mean / sd, atol=0.05)
    np.testing.assert_allclose(draws.std(axis=0), sd, rtol=0.03)


# --------------------------------------------------------------------------
# Placebo rules
# --------------------------------------------------------------------------


def test_sparse_ranks_one_statistic():
    """post/pre RMSPE for the treated unit and, refitting it as the treated
    unit among the donors, for a placebo."""
    res = sp.synth(PANEL, method="sparse", lambda_w=0.05, **ARGS)
    info = res.model_info
    np.testing.assert_allclose(
        info["treated_ratio"], info["post_rmspe"] / info["pre_rmspe"], rtol=1e-12
    )
    donors = PANEL[PANEL.unit > 0]
    for j in (1, 5):
        one = sp.synth(
            donors,
            method="sparse",
            lambda_w=0.05,
            placebo=False,
            **{**ARGS, "treated_unit": j},
        ).model_info
        np.testing.assert_allclose(
            info["placebo_ratios"][j - 1],
            one["post_rmspe"] / one["pre_rmspe"],
            rtol=1e-9,
        )
    rank = 1 + np.sum(np.array(info["placebo_ratios"]) >= info["treated_ratio"])
    np.testing.assert_allclose(res.pvalue, rank / (J + 1))


@pytest.fixture(scope="module")
def twins():
    """Donors 3 and 4 are identical before the treatment, not after."""
    frame = PANEL.copy()
    pre = frame.time < T0
    frame.loc[(frame.unit == 4) & pre, "y"] = frame.loc[
        (frame.unit == 3) & pre, "y"
    ].to_numpy()
    return frame


def test_a_placebo_with_an_exact_pre_fit_is_extreme(twins):
    """Stata ``synth_runner`` gives ``e(pval_joint_post_std)`` = 2/9 here: both
    twins rank above the treated unit. Ours counts the treated unit as well:
    (1 + 2) / 10. The classic method used to give them ratio 0, p = 0.1."""
    for method in ("classic", "demeaned"):
        p = sp.synth(twins, method=method, **ARGS).pvalue
        np.testing.assert_allclose((p * (J + 1) - 1) / J, 2 / 9, err_msg=method)
    info = sp.synth(twins, method="classic", **ARGS).model_info
    assert np.isinf(info["placebo_ratios"][2]) and np.isinf(info["placebo_ratios"][3])


def test_the_permutation_interval_agrees_with_that_p_value(twins):
    """Zero is in the 1 - alpha set exactly when p >= alpha (p = 0.3)."""
    for alpha, inside in ((0.25, True), (0.35, False)):
        lo, hi = sp.synth(twins, method="classic", alpha=alpha, **ARGS).model_info[
            "ci_permutation"
        ]
        assert (lo <= 0.0 <= hi) is inside


@pytest.mark.parametrize("method", ["kernel", "kernel_ridge"])
def test_kernel_placebos_match_on_the_covariates(method):
    """The placebo of donor 1, rebuilt from the kernel functions."""
    from statspai.synth import _core
    from statspai.synth import kernel as k

    res = sp.synth(PANEL, method=method, covariates=["x"], **ARGS)
    wide = PANEL.pivot(index="unit", columns="time", values="y").to_numpy()
    x = PANEL.groupby("unit").x.mean().to_numpy()[:, None]
    _, cov = _core.scale_covariates(x[0], x[1:], wide[0, :T0], wide[1:, :T0])
    features = np.hstack([wide[1:, :T0], cov])
    sigma = res.model_info["sigma"]
    gram = k._compute_kernel_matrix(features[1:], "rbf", sigma, 2)
    cross = k._compute_kernel_vector(features[0], features[1:], "rbf", sigma, 2)
    if method == "kernel":
        w = k._kernel_weights(gram, cross)
    else:
        lam = res.model_info["ridge_lambda"]
        w = np.linalg.solve(gram + lam * np.eye(J - 1), cross)
    att = (wide[1, T0:] - w @ wide[2:, T0:]).mean()
    np.testing.assert_allclose(
        np.asarray(res.model_info["placebo_distribution"])[0], att, rtol=1e-10
    )


# --------------------------------------------------------------------------
# Covariates, penalties
# --------------------------------------------------------------------------


def test_mc_covariate_coefficient_ignores_unit_levels():
    """``z`` moves the outcome by 0.5 and its unit means are unrelated to the
    outcome. Adding a constant per unit to ``z`` is absorbed by the unit
    effects, so the estimate stays."""
    r = np.random.default_rng(7)
    z = r.normal(size=len(PANEL))
    frame = PANEL.assign(z=z, y=PANEL.y + 0.5 * z)
    kw = dict(method="mc", covariates=["z"], lambda_reg=0.5, placebo=False, **ARGS)
    base = sp.synth(frame, **kw)
    shifted = sp.synth(frame.assign(z=frame.z + 10.0 * frame.unit), **kw)
    np.testing.assert_allclose(shifted.estimate, base.estimate, rtol=1e-8)
    # close to the fit on the outcome without the covariate's contribution
    clean = sp.synth(PANEL, method="mc", lambda_reg=0.5, placebo=False, **ARGS).estimate
    assert abs(base.estimate - clean) < 0.1


def test_mc_refuses_a_missing_covariate_of_the_treated_unit():
    frame = PANEL.copy()
    frame.loc[(frame.unit == 0) & (frame.time == 15), "x"] = np.nan
    with pytest.raises(MethodIncompatibility, match="covariate is missing"):
        sp.synth(frame, method="mc", covariates=["x"], placebo=False, **ARGS)


def test_gsynth_with_large_unit_means_of_the_covariate():
    """Unit means are absorbed, so shifting them changes nothing. The iteration
    used to stop at its cap of 5,000 steps, 0.2% away."""
    r = np.random.default_rng(1)
    z = r.normal(size=len(PANEL))
    frame = PANEL.assign(z=z, y=PANEL.y + 0.5 * z)
    frame["tr"] = ((frame.unit == 0) & (frame.time >= T0)).astype(int)

    def fit(shift):
        return sp.gsynth(
            frame.assign(z=frame.z + shift * frame.unit),
            outcome="y",
            unit="unit",
            time="time",
            treat="tr",
            covariates=["z"],
            n_factors=1,
            n_boot=20,
            seed=1,
        )

    base, shifted = fit(0.0), fit(1000.0)
    assert shifted.model_info["ife_iterations"] < 100
    # the step tolerance is 1e-9 of the outcome
    np.testing.assert_allclose(shifted.estimate, base.estimate, rtol=1e-7)


def test_conformal_ridge_uses_the_default_penalty():
    wide = PANEL.pivot(index="time", columns="unit", values="y").loc[: T0 - 1, 1:]
    penalty = 0.01 * float(((wide - wide.mean()) ** 2).to_numpy().mean())
    auto = sp.conformal_synth(PANEL, scm_method="ridge", grid_size=11, **ARGS)
    given = sp.conformal_synth(PANEL, penalization=penalty, grid_size=11, **ARGS)
    np.testing.assert_allclose(auto.model_info["penalization"], penalty, rtol=1e-12)
    np.testing.assert_allclose(auto.estimate, given.estimate, rtol=1e-12)
    ridge = sp.synth(PANEL, method="ridge", placebo=False, **ARGS)
    np.testing.assert_allclose(auto.estimate, ridge.estimate, rtol=1e-9)
    for method in ("ridge", "penalized"):
        both = sp.synth(PANEL, method=method, inference="conformal", **ARGS)
        np.testing.assert_allclose(both.estimate, ridge.estimate, rtol=1e-9)


# multisynth(y ~ tr, unit, time, d, nu =, lambda =, fixedeff = FALSE,
#            time_cohort = FALSE / TRUE, n_leads = 18), augsynth 0.2.0
MULTISYNTH = {
    (0.5, 0.0): (0.55961303, 0.55648516),
    (0.5, 0.5): (0.57246136, 0.55760072),
    (0.5, 1.0): (0.55314588, 0.54853720),
    (0.5, "auto"): (0.57022629, 0.55494373),
    (5.0, 0.0): (0.36236982, 0.36646476),
    (5.0, 0.5): (0.38461725, 0.37349865),
    (5.0, 1.0): (0.40274293, 0.38036841),
    (5.0, "auto"): (0.39485341, 0.37876811),
}


@pytest.mark.parametrize("lam, nu", list(MULTISYNTH), ids=str)
def test_staggered_penalty_is_that_of_multisynth(lam, nu):
    u, t = PANEL.unit, PANEL.time
    on = (u == 0) & (t >= 11) | u.isin([1, 2]) & (t >= 14)
    frame = PANEL.assign(tr=on.astype(int))
    got = [
        sp.staggered_synth(
            frame,
            outcome="y",
            unit="unit",
            time="time",
            treatment="tr",
            method=m,
            penalization=lam,
            nu=nu,
            placebo=False,
        ).estimate
        for m in ("separate", "pooled")
    ]
    np.testing.assert_allclose(got, MULTISYNTH[lam, nu], atol=6e-9)


# --------------------------------------------------------------------------
# Regressors in small units: forests and DiD
# --------------------------------------------------------------------------


@pytest.mark.parametrize("c", [2.0**-17, 2.0**-25], ids=["2^-17", "2^-25"])
def test_forest_treatment_in_small_units(c):
    r = np.random.default_rng(0)
    n = 300
    X = r.normal(size=(n, 2))
    z = r.normal(size=n)
    w = z + r.normal(size=n) + 0.3 * X[:, 0]
    y = X[:, 0] + w * (1 + X[:, 1]) + r.normal(size=n)
    df = pd.DataFrame(dict(y=y, w=w, z=z, a=X[:, 0], b=X[:, 1]))
    small = df.assign(w=df.w * c, z=df.z * c)
    kw = dict(n_estimators=50, random_state=1)

    def lm(d):
        return sp.lm_forest(d, "y", ["w"], ["a", "b"], **kw).predict(X)["predictions"]

    def iv(d):
        return sp.iv_forest(d, "y", "w", "z", ["a", "b"], **kw).predict(X)

    for f in (lm, iv):
        np.testing.assert_allclose(np.ravel(f(small)) * c, np.ravel(f(df)), rtol=1e-7)


def test_did_multiplegt_dyn_control_in_very_small_units():
    r = np.random.default_rng(1)
    n, periods = 60, 6
    d = pd.DataFrame(
        [(i, t) for i in range(n) for t in range(1, periods + 1)], columns=["id", "t"]
    )
    start = r.choice([99, 4, 5], n, p=[0.4, 0.3, 0.3])
    d["d"] = (d.t >= start[d.id]).astype(int)
    d["a"], d["b"] = r.normal(size=len(d)), r.normal(size=len(d))
    d["y"] = r.normal(size=n)[d.id] + d.d + 0.4 * d.a + r.normal(0, 0.5, len(d))
    kw = dict(y="y", group="id", time="t", treatment="d", controls=["a", "b"])
    base = sp.did_multiplegt_dyn(d, **kw)
    small = sp.did_multiplegt_dyn(d.assign(a=d.a * 2.0**-30), **kw)
    np.testing.assert_allclose(small.estimate, base.estimate, rtol=1e-9)
    np.testing.assert_allclose(small.se, base.se, rtol=1e-9)
