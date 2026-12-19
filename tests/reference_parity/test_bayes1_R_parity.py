"""Closed-form Bayesian tools against their R references (frozen fixtures).

Everything here is deterministic: no sampler takes part in a comparison.

* ``sp.mad_sd`` against ``stats::mad``.
* ``sp.bayes_conjugate`` against ``Bolstad::binobp`` / ``poisgamp`` /
  ``normnp``, ``binom::binom.bayes``, ``bayesrules::summarize_*``, and, under
  the Jeffreys priors, the classical intervals the posterior reproduces
  (``EnvStats::eexp``, ``stats::t.test``, ``EnvStats::varTest``,
  ``metafor::rma(method = "FE")``).
* ``sp.savage_dickey`` on the conjugate regression against
  ``bayesics::lm_b(prior = "conjugate")`` + ``bayesics::bayes_factors``.
* ``sp.bayes_factor`` against ``MCMCpack::BayesFactor`` / ``PostProbMod`` and
  ``bridgesampling::bf`` / ``post_prob``.
* ``sp.conjugate_mvreg`` against ``bayesics::lm_b`` equation by equation
  (the marginal posterior of one equation of the matrix-normal
  inverse-Wishart model is the univariate conjugate posterior), with a
  Monte Carlo screen of the cross-equation terms against
  ``bayesm::rmultireg``.
* The conjugate step of ``sp.bayes_dml`` against ``Bolstad::normnp``.
* ``sp.bayes_bootstrap`` against ``bayesboot::bayesboot`` on the Dirichlet
  weights bayesboot itself drew (``weight_draws=``).
* ``sp.bayes_r2`` against ``rstanarm::bayes_R2`` and the default method of
  ``rstantools::bayes_R2``, and ``sp.loo_r2`` against ``loo::psis`` +
  ``loo::E_loo``, on rstanarm's own posterior draws.

Data: ``_fixtures/bayes1_data.csv`` (``_generate_bayes1_data.py``).
References: ``_fixtures/bayes1_R.json`` (``_generate_bayes1_R.R``) and
``_fixtures/bayes1_r2_R.json`` (``_generate_bayes1_r2_R.R``); R 4.5.2, package
versions inside the fixtures. The R packages are GPL and were run as black
boxes.
"""

from __future__ import annotations

import json
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = pathlib.Path(__file__).parent / "_fixtures"
R = json.loads((_FIX / "bayes1_R.json").read_text(encoding="utf-8"))
R2 = json.loads((_FIX / "bayes1_r2_R.json").read_text(encoding="utf-8"))
D = pd.read_csv(_FIX / "bayes1_data.csv", float_precision="round_trip")

# Closed forms evaluated by two libraries (scipy and R's nmath): the
# quantile functions of the beta, gamma and t distributions agree to about
# 1e-13; 1e-10 leaves room for other platforms.
RTOL = 1e-10


def _row(fit, name):
    return fit.table.loc[name]


# ------------------------------------------------------------------ mad_sd
@pytest.mark.parametrize("col", ["y", "x1", "duration", "count"])
def test_mad_sd_matches_stats_mad(col):
    # a median of absolute deviations times a constant: exact arithmetic
    assert float(sp.mad_sd(D[col].to_numpy())) == pytest.approx(
        R["mad"][col], rel=1e-14
    )


def test_mad_sd_odd_sample_and_columns():
    assert float(sp.mad_sd(D["y"].to_numpy()[:7])) == pytest.approx(
        R["mad"]["first7"], rel=1e-14
    )
    by_col = sp.mad_sd(D[["y", "x1", "duration"]])
    np.testing.assert_allclose(
        by_col.to_numpy(),
        [R["mad"]["y"], R["mad"]["x1"], R["mad"]["duration"]],
        rtol=1e-14,
    )


# --------------------------------------------------------- bayes_conjugate
def test_conjugate_binomial_with_trials_matches_bolstad():
    ref = R["conjugate"]["binomial_trials"]
    fit = sp.bayes_conjugate(
        "succ", D, model="binomial", trials="trials", prior=ref["prior"]
    )
    p = _row(fit, "p")
    assert p["mean"] == pytest.approx(ref["mean"], rel=RTOL)
    assert p["sd"] == pytest.approx(ref["sd"], rel=RTOL)
    np.testing.assert_allclose(p[["lower", "median", "upper"]], ref["q"], rtol=RTOL)
    assert p["mean"] == pytest.approx(ref["bayesrules"]["mean"], rel=RTOL)
    assert p["sd"] == pytest.approx(ref["bayesrules"]["sd"], rel=RTOL)


def test_conjugate_binomial_jeffreys_matches_binom_bayes():
    ref = R["conjugate"]["binomial_jeffreys"]
    p = _row(sp.bayes_conjugate("ybin", D), "p")  # default: Jeffreys
    np.testing.assert_allclose(
        p[["mean", "lower", "upper"]],
        [ref["mean"], ref["lower"], ref["upper"]],
        rtol=RTOL,
    )
    by = sp.bayes_conjugate("ybin", D, by="group")
    for g, r in R["conjugate"]["binomial_jeffreys_by"].items():
        np.testing.assert_allclose(
            _row(by, f"p[{g}]")[["mean", "lower", "upper"]],
            [r["mean"], r["lower"], r["upper"]],
            rtol=RTOL,
        )


def test_conjugate_poisson_matches_bolstad_and_bayesrules():
    ref = R["conjugate"]["poisson"]
    fit = sp.bayes_conjugate("count", D, model="poisson", prior=ref["prior"])
    r = _row(fit, "rate")
    assert r["mean"] == pytest.approx(ref["mean"], rel=RTOL)
    assert r["sd"] == pytest.approx(ref["sd"], rel=RTOL)
    np.testing.assert_allclose(r[["lower", "median", "upper"]], ref["q"], rtol=RTOL)
    assert fit.posterior_parameters.iloc[0].tolist() == [ref["shape"], ref["rate"]]

    ref = R["conjugate"]["poisson_exposure"]
    fit = sp.bayes_conjugate(
        "count", D, model="poisson", exposure="exposure", prior=ref["prior"]
    )
    np.testing.assert_allclose(
        fit.posterior_parameters.iloc[0], [ref["shape"], ref["rate"]], rtol=1e-13
    )
    r = _row(fit, "rate")
    assert r["mean"] == pytest.approx(ref["mean"], rel=RTOL)
    assert r["sd"] == pytest.approx(ref["sd"], rel=RTOL)


def test_conjugate_exponential_jeffreys_is_the_exact_interval_of_the_rate():
    ref = R["conjugate"]["exponential_jeffreys"]
    r = _row(sp.bayes_conjugate("duration", D, model="exponential"), "rate")
    np.testing.assert_allclose(
        r[["mean", "lower", "upper"]],
        [ref["mean"], ref["lower"], ref["upper"]],
        rtol=RTOL,
    )


def test_conjugate_normal_known_sigma_matches_bolstad():
    ref = R["conjugate"]["normal_known"]
    fit = sp.bayes_conjugate(
        "y", D, model="normal", sigma=ref["sigma"], prior=ref["prior"]
    )
    m = _row(fit, "mean")
    assert m["mean"] == pytest.approx(ref["mean"], rel=RTOL)
    assert m["sd"] == pytest.approx(ref["sd"], rel=RTOL)
    np.testing.assert_allclose(m[["lower", "median", "upper"]], ref["q"], rtol=RTOL)
    assert m["sd"] == pytest.approx(ref["bayesrules"]["sd"], rel=RTOL)


def test_conjugate_normal_jeffreys_reproduces_t_and_chi_square_intervals():
    ref = R["conjugate"]["normal_jeffreys"]
    fit = sp.bayes_conjugate("y", D, model="normal")
    m, v = _row(fit, "mean"), _row(fit, "variance")
    np.testing.assert_allclose(
        m[["mean", "lower", "upper"]],
        [ref["mean"], ref["mean_lower"], ref["mean_upper"]],
        rtol=RTOL,
    )
    np.testing.assert_allclose(
        v[["lower", "upper"]], [ref["var_lower"], ref["var_upper"]], rtol=RTOL
    )


def test_conjugate_normal_with_standard_errors_is_the_fixed_effect_estimate():
    ref = R["conjugate"]["normal_se"]
    m = _row(sp.bayes_conjugate("y", D, model="normal", sigma="se"), "mean")
    np.testing.assert_allclose(
        m[["mean", "sd", "lower", "upper"]],
        [ref["mean"], ref["sd"], ref["lower"], ref["upper"]],
        rtol=RTOL,
    )


# ----------------------------------------------------------- savage_dickey
@pytest.mark.parametrize("case", ["a", "b"])
def test_savage_dickey_conjugate_regression_matches_bayesics(case):
    ref = R["savage_dickey"][case]
    fit = sp.bayes_regress(
        "y ~ x1 + x2",
        D,
        model="conjugate",
        prior_mean=np.array(ref["prior_mean"], dtype=float),
        prior_var=np.array(ref["prior_var"], dtype=float),
        sigma2_prior=(ref["shape"], ref["rate"]),
        seed=1,
    )
    # the posterior the ratio is read from (closed form on both sides)
    np.testing.assert_allclose(fit.params[ref["names"]], ref["post_mean"], rtol=1e-11)
    for name, bf10 in zip(ref["names"], ref["bf10"]):
        out = sp.savage_dickey(fit, name)
        assert out["estimator"] == "exact"
        # bayesics reports the ratio in favour of the alternative. Two
        # Student-t densities each: 1e-10 covers the two math libraries
        # (observed 2e-15 to 4e-15).
        assert 1.0 / out["bf01"] == pytest.approx(bf10, rel=RTOL)
        assert -out["log_bf01"] == pytest.approx(np.log(bf10), rel=RTOL, abs=1e-12)


# ------------------------------------------------------------ bayes_factor
def test_bayes_factor_matches_mcmcpack_and_bridgesampling():
    ref = R["bayes_factor"]
    lml = ref["log_marglik_MCMCpack"]
    out = sp.bayes_factor(*lml)
    mat = np.array(ref["log_bf_matrix"])
    # sums, differences and a softmax of three numbers
    assert out.log_bf == pytest.approx(mat[0, 1], rel=1e-12)
    assert out.log_bf == pytest.approx(ref["log_bf12_bridgesampling"], rel=1e-12)
    # table column: log Bayes factor of each model against the first
    np.testing.assert_allclose(out.table["log_bf"], mat[:, 0], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(
        out.table["post_prob"], ref["post_prob_equal"], rtol=1e-12
    )
    unequal = sp.bayes_factor(*lml, prior_probs=ref["prior_prob"])
    np.testing.assert_allclose(
        unequal.table["post_prob"], ref["post_prob_bridgesampling"], rtol=1e-12
    )


def test_bayes_factor_of_fitted_models_by_laplace_against_mcmcpack():
    """End to end: Laplace marginal likelihoods of three fitted regressions.

    The Laplace approximation is found numerically on both sides, so this
    is not a 1e-6 comparison of Bayes factors. MCMCpack stops its optimiser
    2.5e-5 short on the largest model; a tight recomputation in R (Newton
    steps to the mode, Richardson Hessian) is within 1.1e-7 of StatsPAI on
    all three. Bounds: 1e-4 against MCMCpack (four times its largest gap)
    and 1e-6 against the tight value, absolute on the log scale.
    """
    ref = R["bayes_factor"]
    fits = [
        sp.bayes_regress(
            f,
            D,
            model="normal",
            prior="vague",
            prior_mean=0.0,
            prior_var=25.0,
            sigma2_prior=(4, 3),
            draws=200,
            burnin=50,
            seed=1,
        )
        for f in ref["formulas"]
    ]
    out = sp.bayes_factor(*fits, method="laplace")
    lml = out.table["log_marglik"].to_numpy()
    np.testing.assert_allclose(lml, ref["log_marglik_MCMCpack"], rtol=0, atol=1e-4)
    np.testing.assert_allclose(lml, ref["log_marglik_tight"], rtol=0, atol=1e-6)
    mat = np.array(ref["log_bf_matrix"])
    assert out.log_bf == pytest.approx(mat[0, 1], abs=1e-4)
    np.testing.assert_allclose(
        out.table["post_prob"], ref["post_prob_equal"], rtol=0, atol=1e-4
    )


# --------------------------------------------------------- bayes_bootstrap
def test_bayes_bootstrap_regression_matches_bayesboot_on_its_own_weights():
    ref = R["bayes_bootstrap"]["ols"]
    w = np.array(ref["weights"])
    fit = sp.bayes_bootstrap("y ~ x1 + x2", D, weight_draws=w)
    # weighted least squares, draw by draw, against lm(weights = w): two
    # QR / normal-equation solves of a well-conditioned 3-column design
    np.testing.assert_allclose(fit.draws.to_numpy(), np.array(ref["draws"]), rtol=1e-9)
    np.testing.assert_allclose(fit.params, ref["mean"], rtol=1e-9)
    np.testing.assert_allclose(fit.std_errors, ref["sd"], rtol=1e-9)
    np.testing.assert_allclose(fit.table["lower"], ref["q025"], rtol=1e-9)
    np.testing.assert_allclose(fit.table["upper"], ref["q975"], rtol=1e-9)


def test_bayes_bootstrap_statistic_matches_bayesboot_on_its_own_weights():
    ref = R["bayes_bootstrap"]["wmean"]
    w = np.array(ref["weights"])
    fit = sp.bayes_bootstrap(
        data=D,
        statistic=lambda df, wt: {"m": float(np.sum(wt * df["duration"].to_numpy()))},
        weight_draws=w,
    )
    np.testing.assert_allclose(
        fit.draws["m"].to_numpy(), np.array(ref["draws"]).ravel(), rtol=1e-12
    )
    assert float(fit.params["m"]) == pytest.approx(ref["mean"], rel=1e-12)
    assert float(fit.std_errors["m"]) == pytest.approx(ref["sd"], rel=1e-12)


# ------------------------------------------------------ bayes_r2 / loo_r2
def _fit_with_r_draws(key):
    """A bayes_regress result carrying rstanarm's posterior draws.

    ``sp.bayes_r2`` and ``sp.loo_r2`` are functions of the draws and the
    data. The short StatsPAI chain only builds the model object; its draws
    are replaced by the ones rstanarm produced, so both sides summarise the
    same posterior sample.
    """
    ref = R2[key]
    draws = np.array(ref["draws"])
    formula, model = {
        "gaussian": ("y ~ x1 + x2", "normal"),
        "logit": ("ybin ~ x1", "logit"),
    }[key]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.bayes_regress(
            formula,
            D,
            model=model,
            prior="vague",
            draws=draws.shape[0] // 2,
            burnin=20,
            chains=2,
            seed=1,
        )
    new = fit.draws.copy()
    assert new.shape == draws.shape
    k = draws.shape[1] - (1 if key == "gaussian" else 0)
    new.iloc[:, :k] = draws[:, :k]
    if key == "gaussian":  # rstanarm reports sigma, StatsPAI sigma2
        assert list(new.columns)[-1] == "sigma2" and ref["names"][-1] == "sigma"
        new["sigma2"] = draws[:, -1] ** 2
    fit.draws = new
    fit.chain = np.array(ref["chain"])
    return fit, ref


@pytest.mark.parametrize("key", ["gaussian", "logit"])
def test_bayes_r2_matches_rstanarm_and_rstantools_draw_by_draw(key):
    fit, ref = _fit_with_r_draws(key)
    # one variance ratio per draw: exact arithmetic (observed 1e-15)
    model = sp.bayes_r2(fit, kind="model")
    np.testing.assert_allclose(model.draws, ref["bayes_R2_rstanarm"], rtol=1e-11)
    assert model.estimate == pytest.approx(
        float(np.median(ref["bayes_R2_rstanarm"])), rel=1e-11
    )
    resid = sp.bayes_r2(fit, kind="residual")
    np.testing.assert_allclose(resid.draws, ref["bayes_R2_rstantools"], rtol=1e-11)


@pytest.mark.parametrize("key", ["gaussian", "logit"])
def test_loo_r2_point_estimate_matches_loo_package(key):
    fit, ref = _fit_with_r_draws(key)
    y = D["y" if key == "gaussian" else "ybin"].to_numpy(dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sp.loo(fit, r_eff=1.0)
        out = sp.loo_r2(fit, res, n_boot=2000, seed=3)
    # Pareto smoothing of the same log-likelihood matrix: the generalised
    # Pareto fit and the weight normalisation agree to 1e-13 (observed);
    # 1e-9 leaves room for the tail fit on another BLAS / libm.
    assert out.estimate == pytest.approx(ref["loo_R2_plugin"], rel=1e-9)

    # The interval is a Bayesian bootstrap of the two variances with
    # Var_w(e) = sum(w e^2) - (sum(w e))^2. Identity, on the seeded weights:
    err = y - np.asarray(ref["yloo"])
    n = y.size
    w = np.random.default_rng(3).dirichlet(np.ones(n), size=2000)
    var_e = np.array([np.cov(err, aweights=wi, ddof=0) for wi in w[:50]])
    var_y = np.array([np.cov(y, aweights=wi, ddof=0) for wi in w[:50]])
    np.testing.assert_allclose(out.draws[:50], 1.0 - var_e / var_y, rtol=1e-8)


@pytest.mark.parametrize("key", ["gaussian", "logit"])
def test_loo_r2_interval_screens_against_rstanarm_with_its_convention(key):
    """Screen (tier S), with the located convention difference.

    ``rstanarm::loo_R2`` returns one Bayesian-bootstrap draw per posterior
    draw (300 here) from its own fixed seed. Run as a black box on 20,000
    draws (2026-12-20), its draws follow
    ``1 - [sum(w e^2) - sum(w^2 e^2)] / Var_w(y)``: the second term is the
    sum of squared products, not the squared weighted mean, which lowers
    the error variance by about ``1 / (n + 1)`` of itself and raises
    R-squared by about ``(1 - R2) / (n + 1)`` (0.013 at n = 60; measured
    0.2237 / 0.1898 for rstanarm against 0.2106 / 0.1766 for the weighted
    variance and 0.2232 / 0.1899 for the expression above). StatsPAI keeps
    the weighted variance, whose draws centre on the plug-in estimate.
    The bound is four Monte Carlo standard errors of rstanarm's 300 draws
    around the shifted StatsPAI mean.
    """
    fit, ref = _fit_with_r_draws(key)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = sp.loo_r2(fit, sp.loo(fit, r_eff=1.0), n_boot=100_000, seed=11)
    n = len(D)
    shift = (1.0 - out.estimate) / (n + 1.0)
    mcse = ref["loo_R2_rstanarm_sd"] / np.sqrt(ref["loo_R2_rstanarm_n"])
    assert abs(out.mean + shift - ref["loo_R2_rstanarm_mean"]) <= 4.0 * mcse
    assert out.sd == pytest.approx(ref["loo_R2_rstanarm_sd"], rel=0.25)


# --------------------------------------------------------- conjugate_mvreg
@pytest.fixture(scope="module")
def mvreg():
    ref = R["conjugate_mvreg"]
    fit = sp.conjugate_mvreg(
        "y + duration + exposure ~ x1 + trials",
        D,
        prior_mean=np.array(ref["B0"]),
        prior_var=np.array(ref["V0_diag"], dtype=float),
        prior_df=ref["nu0"],
        prior_scale=np.array(ref["Psi0"]),
    )
    return fit, ref


def test_conjugate_mvreg_equations_match_bayesics(mvreg):
    """Each equation's coefficients have the univariate conjugate posterior
    with ``sigma2 ~ IG((nu0 - m + 1) / 2, Psi0[j, j] / 2)``, which
    ``bayesics::lm_b`` reports in closed form: posterior means, 95%
    intervals (a scaled t with ``nu0 + n - m + 1`` degrees of freedom) and
    the posterior mean of the error variance."""
    fit, ref = mvreg
    for j, (out, eq) in enumerate(zip(ref["outcomes"], ref["equations"])):
        rows = [f"{out}:{r}" for r in ref["regressors"]]
        # a 3 x 3 solve and a t quantile on each side (observed 1e-13)
        np.testing.assert_allclose(
            fit.table.loc[rows, "mean"], eq["post_mean"], rtol=1e-10
        )
        np.testing.assert_allclose(fit.table.loc[rows, "lower"], eq["lower"], rtol=1e-9)
        np.testing.assert_allclose(fit.table.loc[rows, "upper"], eq["upper"], rtol=1e-9)
        assert fit.sigma.iloc[j, j] == pytest.approx(eq["sigma2_mean"], rel=1e-10)


def test_conjugate_mvreg_cross_equation_terms_screen_against_rmultireg(mvreg):
    """Screen (tier S): 20,000 direct draws of ``bayesm::rmultireg`` from the
    same posterior. Every posterior mean of B and of Sigma, off-diagonal
    elements included, within 4.5 Monte Carlo standard errors (18 numbers;
    the bound is the 99.99% two-sided point), and posterior standard
    deviations of B within 2% (the Monte Carlo error of a standard
    deviation from 20,000 draws is about 0.5%, more with the heavy tails of
    a t with few degrees of freedom)."""
    fit, ref = mvreg
    mc = ref["rmultireg"]
    z_b = (fit.params.to_numpy() - np.array(mc["B_mean"])) / np.array(mc["B_mcse"])
    z_s = (fit.sigma.to_numpy() - np.array(mc["Sigma_mean"])) / np.array(
        mc["Sigma_mcse"]
    )
    assert np.max(np.abs(z_b)) < 4.5
    assert np.max(np.abs(z_s)) < 4.5
    sd = np.array(
        [
            [fit.table.loc[f"{o}:{r}", "sd"] for o in ref["outcomes"]]
            for r in ref["regressors"]
        ]
    )
    np.testing.assert_allclose(sd, np.array(mc["B_sd"]), rtol=0.02)


# --------------------------------------------------------------- bayes_dml
@pytest.mark.parametrize("case", [0, 1])
def test_bayes_dml_conjugate_step_matches_bolstad(case):
    """The posterior is location-scale equivariant in the DML estimate, so
    the reference is stated in its units: with the prior
    ``N(estimate + a se, (b se)^2)`` the standardised posterior is the one
    ``Bolstad::normnp`` gives for one observation 0 with standard deviation
    1 and prior ``N(a, b^2)``, whatever ``sp.dml`` returns. The DML estimate
    itself is not part of this comparison."""
    from sklearn.linear_model import LinearRegression

    ref = R["bayes_dml"][case]
    kw = dict(
        y="y",
        treatment="x1",
        covariates=["x2", "se", "exposure"],
        ml_g=LinearRegression(),
        ml_m=LinearRegression(),
        random_state=3,
    )
    first = sp.bayes_dml(D, **kw)
    est, se = first.dml_point, first.dml_se
    res = sp.bayes_dml(D, prior_mean=est + ref["a"] * se, prior_sd=ref["b"] * se, **kw)
    assert (res.dml_point, res.dml_se) == (est, se)
    # (posterior - estimate) / se loses about one digit to cancellation
    assert (res.posterior_mean - est) / se == pytest.approx(ref["mean"], rel=1e-9)
    assert res.posterior_sd / se == pytest.approx(ref["sd"], rel=1e-12)
    assert (res.ci[0] - est) / se == pytest.approx(ref["lower"], rel=1e-9)
    assert (res.ci[1] - est) / se == pytest.approx(ref["upper"], rel=1e-9)
