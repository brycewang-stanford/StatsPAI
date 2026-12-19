"""Deterministic Bayesian helpers against R on the same bytes
(parity round 2026-12-20, package bayes2).

* ``sp.dirichlet_mle``: ``sirt::dirichlet.mle`` (estimates, with and without
  case weights) and ``DirichletReg::DirichReg(Y ~ 1)`` (standard errors by
  the delta method from its log-alpha coefficients, log likelihood), and
  Stata ``dirifit`` (SSC) for estimates, standard errors and log
  likelihood (``_generate_bayes2_dirichlet_Stata.do``).
* ``sp.dirichlet_multinomial``: ``stats::qbeta``, a numerical integral of
  the Beta marginal for the posterior sd, and ``extraDistr::ddirmnom`` for
  the predictive and the marginal likelihood.
* ``sp.abc``: ``abc::abc`` on one committed table of prior draws and
  simulated summaries (rejection, and the local linear adjustment with the
  Epanechnikov kernel, ``hcorr = FALSE``).
* ``sp.loo_predict``: ``loo::E_loo(type = "mean")`` on one committed matrix
  of pointwise log likelihoods and predictions.

Data: ``_fixtures/_generate_bayes2_closed_data.py``. Reference:
``_fixtures/_generate_bayes2_closed_R.R`` -> ``bayes2_closed_R.json``.
No R at test time.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
REF = json.loads((FIX / "bayes2_closed_R.json").read_text(encoding="utf-8"))


def _csv(name):
    return pd.read_csv(FIX / name, float_precision="round_trip")


# --------------------------------------------------------------------- #
#  dirichlet_mle
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("case", ["unweighted", "weighted"])
def test_dirichlet_mle_against_sirt_and_dirichletreg(case):
    comp = _csv("bayes2_dirichlet_comp.csv")
    x = comp[["s1", "s2", "s3", "s4"]]
    w = comp["w"].to_numpy() if case == "weighted" else None
    ref = REF["dirichlet_mle"][case]
    fit = sp.dirichlet_mle(x, weights=w)
    # Both are run to their rounding floor (sirt: convcrit 1e-14 on a fixed
    # point whose error is about convcrit / (1 - rate); ours: Newton, 1e-12).
    # Observed 8e-15.
    np.testing.assert_allclose(fit.alpha, ref["alpha"], rtol=1e-11)
    assert fit.precision == pytest.approx(ref["alpha0"], rel=1e-11)
    np.testing.assert_allclose(fit.mean, ref["xsi"], rtol=1e-11)
    # DirichletReg stops its quasi-Newton search earlier (its alpha agrees
    # with sirt's to 2e-8), which bounds what its Hessian can pin: observed
    # 8e-9 on the standard errors and 2e-8 on the covariances.
    np.testing.assert_allclose(fit.std_errors, ref["dirichreg_se"], rtol=2e-7)
    np.testing.assert_allclose(
        fit.vcov.to_numpy(), np.asarray(ref["dirichreg_vcov"]), rtol=5e-7
    )
    # the log likelihood is flat at the maximum: 1e-12
    assert fit.loglik == pytest.approx(ref["dirichreg_loglik"], rel=1e-12)


@pytest.mark.parametrize("case", ["unweighted", "weighted"])
def test_dirichlet_mle_against_stata_dirifit(case):
    # dirifit (SSC, 1.1.1) estimates ln(alpha) by ml; its frequency weights
    # are our case weights. Standard errors of alpha by the delta method.
    comp = _csv("bayes2_dirichlet_comp.csv")
    w = comp["w"].to_numpy() if case == "weighted" else None
    st = pd.read_csv(FIX / "bayes2_dirichlet_Stata.csv", float_precision="round_trip")
    st = st[st["case"] == case].sort_values("k")
    fit = sp.dirichlet_mle(comp[["s1", "s2", "s3", "s4"]], weights=w)
    alpha = np.exp(st["ln_alpha"].to_numpy())
    # Stata's ml stops short of the maximum even at its tightest
    # tolerances: observed 1e-7 (sirt, run to rounding, pins us at 1e-11).
    np.testing.assert_allclose(fit.alpha, alpha, rtol=5e-7)
    # observed-information standard errors (equal to the expected ones for
    # this exponential family), at Stata's slightly different point:
    # observed 9e-8
    np.testing.assert_allclose(
        fit.std_errors, alpha * st["se_ln_alpha"].to_numpy(), rtol=5e-7
    )
    assert fit.loglik == pytest.approx(st["ll"].iloc[0], rel=1e-12)


# --------------------------------------------------------------------- #
#  dirichlet_multinomial
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("case", ["jeffreys", "informative"])
def test_dirichlet_multinomial_against_r(case):
    counts = REF["dirichlet_multinomial"]["counts"]
    ref = REF["dirichlet_multinomial"][case]
    fit = sp.dirichlet_multinomial(counts, prior=ref["prior"], level=ref["level"])
    t = fit.table
    np.testing.assert_allclose(t["mean"], ref["mean"], rtol=1e-14)
    # qbeta and scipy's beta.ppf are separate inversions of the incomplete
    # beta function; the lower limit of the empty category is 8e-5.
    for col in ("lower", "median", "upper"):
        np.testing.assert_allclose(t[col], ref[col], rtol=1e-10)
    # R's sd is integrate() of the Beta density (rel.tol 1e-13), ours the
    # closed form.
    np.testing.assert_allclose(t["sd"], ref["sd"], rtol=1e-9)
    assert fit.predictive(ref["new"]) == pytest.approx(ref["predictive"], rel=1e-11)
    assert fit.log_marginal_likelihood == pytest.approx(
        ref["log_ml_sequence"], rel=1e-12
    )
    assert fit.model_info["log_ml_counts"] == pytest.approx(
        ref["log_ml_counts"], rel=1e-12
    )


# --------------------------------------------------------------------- #
#  abc
# --------------------------------------------------------------------- #


def _abc_inputs():
    sims = _csv("bayes2_abc_sims.csv")
    theta = sims[["mu", "sigma"]].to_numpy()
    stats_ = sims[["s_mean", "s_logsd", "s_median"]].to_numpy()

    # replay the committed table: the "prior draws" are its parameter
    # columns and the "simulation" returns its summary columns
    def prior(rng, size):
        return theta[:size]

    def simulate(th, rng):
        return stats_[: len(th)]

    return theta, prior, simulate


def test_abc_rejection_against_r_abc():
    ref = REF["abc"]
    theta, prior, simulate = _abc_inputs()
    fit = sp.abc(
        simulate,
        ref["target"],
        prior,
        n_sim=len(theta),
        quantile=ref["tol"],
        names=["mu", "sigma"],
        vectorized=True,
        seed=1,
    )
    # the same simulations are accepted, in the same order
    assert fit.model_info["n_accepted"] == ref["n_accepted"]
    np.testing.assert_allclose(
        fit.draws[["mu", "sigma"]].to_numpy(), np.asarray(ref["unadj"]), rtol=1e-15
    )
    np.testing.assert_allclose(fit.params, ref["unadj_mean"], rtol=1e-13)
    np.testing.assert_allclose(fit.std_errors, ref["unadj_sd"], rtol=1e-12)
    # R's mad() is 1.4826 times the median absolute deviation we report
    np.testing.assert_allclose(
        1.4826 * fit.model_info["scale"].to_numpy(), ref["mad"], rtol=1e-12
    )


def test_abc_local_linear_adjustment_against_r_abc():
    # R's kernel bandwidth is the distance of the last accepted simulation;
    # ours is the interpolated quantile, a hair larger. Passing R's scaling
    # and its bandwidth as tol= puts both on one convention; the weights
    # and adjusted values then agree to rounding. (The bandwidth is raised
    # by 1e-12 so that the boundary simulation, whose distance equals it up
    # to the last bit, stays accepted with weight zero as in R.)
    ref = REF["abc"]
    theta, prior, simulate = _abc_inputs()
    fit = sp.abc(
        simulate,
        ref["target"],
        prior,
        n_sim=len(theta),
        tol=ref["dist_max"] * (1 + 1e-12),
        scale=ref["mad"],
        adjust="linear",
        names=["mu", "sigma"],
        vectorized=True,
        seed=1,
    )
    adj = np.asarray(ref["adj"])
    w = np.asarray(ref["weights"])
    assert fit.model_info["n_accepted"] == ref["n_accepted"]
    assert fit.model_info["effective_draws"] == pytest.approx(
        w.sum() ** 2 / (w**2).sum(), rel=1e-10
    )
    # Our draws are a weighted resample of the adjusted values: every draw
    # must be one of R's adjusted pairs (1e-9 relative to the posterior sd).
    ours = fit.draws[["mu", "sigma"]].to_numpy()
    gap = np.abs(ours[:, None, :] - adj[None, :, :]).max(axis=2).min(axis=1)
    assert gap.max() <= 1e-9 * adj.std(axis=0).min()
    # The resample frequencies follow R's weights: the mean of the resample
    # is the weighted mean within 4 standard errors of a multinomial draw.
    wm = np.asarray(ref["adj_wmean"])
    p = w / w.sum()
    se = np.sqrt(((adj - wm) ** 2 * p[:, None]).sum(axis=0) / len(ours))
    assert np.all(np.abs(ours.mean(axis=0) - wm) <= 4 * se)


# --------------------------------------------------------------------- #
#  loo_predict
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("case", ["one", "varying"])
@pytest.mark.filterwarnings("ignore::statspai.exceptions.StatsPAIWarning")
def test_loo_predict_against_e_loo(case):
    ref = REF["loo_predict"][case]
    ll = _csv("bayes2_loo_loglik.csv").to_numpy()
    pred = _csv("bayes2_loo_pred.csv").to_numpy()
    res = sp.loo(ll, r_eff=np.atleast_1d(ref["r_eff"]))
    # The weights are those of loo 2.9.0 (Pareto k includes the outlier,
    # k = 0.71 and 0.89); k is a weighted mean over a profile grid:
    # observed 5e-13.
    np.testing.assert_allclose(
        res.pointwise["pareto_k"], ref["pareto_k"], rtol=1e-10, atol=1e-13
    )
    np.testing.assert_allclose(res.pointwise["elpd"], ref["elpd"], rtol=1e-10)
    out = sp.loo_predict(None, res, draws=pred)
    # a weighted mean of the committed predictions: observed 3e-15
    np.testing.assert_allclose(out, ref["value"], rtol=1e-12, atol=1e-14)


# --------------------------------------------------------------------- #
#  bayes_quadrature (and importance_sampling as a screen)
# --------------------------------------------------------------------- #


def _normal_loglik(p, d):
    y = d["x1"].to_numpy()
    z = (y - p["mu"]) / p["sigma"]
    return float(
        -y.size * np.log(p["sigma"]) - 0.5 * z @ z - 0.5 * y.size * np.log(2 * np.pi)
    )


_NORMAL_PRIORS = {"mu": "normal(0, sd=5)", "sigma": "half_cauchy(0, 2)"}


def test_bayes_quadrature_against_cubature():
    # R: cubature::hcubature of the same density over (mu, log sigma), tol
    # 1e-12, quantiles by uniroot on the marginal distribution functions.
    ref = REF["bayes_quadrature"]
    fit = sp.bayes_quadrature(
        _normal_loglik,
        {"mu": 0.0, "sigma": 1.0},
        data=_csv("bayes2_seedmc_data.csv"),
        priors=_NORMAL_PRIORS,
        tol=1e-9,
    )
    t = fit.table
    # Two unrelated quadrature rules, both converged far below 1e-9:
    # observed 1e-13 on the log integral and 2e-11 on the moments.
    assert fit.log_marginal_likelihood == pytest.approx(
        ref["log_marginal_likelihood"], abs=1e-10
    )
    scale = np.asarray(ref["sd"])
    np.testing.assert_allclose(t["mean"], ref["mean"], atol=1e-9 * scale.min())
    np.testing.assert_allclose(t["sd"], ref["sd"], rtol=1e-8)
    # Our quantiles interpolate the marginal distribution function between
    # lattice nodes; R solves for them. 1e-6 posterior sd.
    for col in ("lower", "median", "upper"):
        np.testing.assert_allclose(t[col], ref[col], atol=1e-6 * scale.min())


def test_importance_sampling_within_monte_carlo_error_of_cubature():
    # A screen, not parity: the estimator is random. Its estimates must lie
    # within four of its own standard errors of the integral R computed.
    ref = REF["bayes_quadrature"]
    fit = sp.importance_sampling(
        _normal_loglik,
        {"mu": 0.0, "sigma": 1.0},
        data=_csv("bayes2_seedmc_data.csv"),
        priors=_NORMAL_PRIORS,
        draws=20000,
        seed=11,
    )
    t = fit.table
    assert np.all(np.abs(t["mean"] - ref["mean"]) <= 4 * t["mcse"])
    # 20,000 draws at an efficiency above one half: an sd to 1.5 percent
    np.testing.assert_allclose(t["sd"], ref["sd"], rtol=0.03)
    assert abs(fit.log_marginal_likelihood - ref["log_marginal_likelihood"]) <= (
        4 * fit.log_integral_mcse
    )
