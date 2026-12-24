"""Bayesian outputs that the earlier R comparisons left out (line m2).

Every number here is a deterministic function of the data, of committed draws
or of fixed parameter values, except the replicated outcomes of ``sp.ppc``,
whose shares are compared with their exact probabilities within Monte Carlo
error.

References: ``_fixtures/parts_m2_bayes_R.json``
(``_generate_parts_m2_bayes.R``; package versions inside the fixture).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
REF = json.loads((FIX / "parts_m2_bayes_R.json").read_text(encoding="utf-8"))
D = pd.read_csv(FIX / "bayes1_data.csv")


def _close(got, want, rtol=1e-10, atol=1e-13):
    np.testing.assert_allclose(np.asarray(got, float), want, rtol=rtol, atol=atol)


# ---------------------------------------------------------- bayes_conjugate
def test_conjugate_binomial_evidence_probabilities_and_predictive():
    ref = REF["conjugate"]["binomial"]
    fit = sp.bayes_conjugate("succ", D, trials="trials", prior=(2, 3))
    # chain rule of one-step-ahead beta-binomials (extraDistr::dbbinom)
    _close(fit.log_marginal_likelihood, ref["lml"], 1e-11)
    _close(fit.prob("p", above=0.4, below=0.5), ref["prob"])
    _close(fit.prob(above=0.45), ref["prob_above"])
    pred = fit.predictive(trials=6)
    _close(pred.pmf(np.arange(7)), ref["pred_pmf"])
    _close(pred.cdf(np.arange(7)), ref["pred_cdf"])


def test_conjugate_poisson_evidence_probabilities_and_predictive():
    ref = REF["conjugate"]["poisson"]
    fit = sp.bayes_conjugate(
        "count", D, model="poisson", exposure="exposure", prior=(2, 4)
    )
    _close(fit.log_marginal_likelihood, ref["lml"], 1e-11)
    _close(fit.prob(above=1.2, below=1.5), ref["prob"])
    pred = fit.predictive(exposure=2.5)
    _close(pred.pmf(np.arange(9)), ref["pred_pmf"])
    _close(pred.cdf(np.arange(9)), ref["pred_cdf"])


def test_conjugate_exponential_evidence_probabilities_and_predictive():
    ref = REF["conjugate"]["exponential"]
    fit = sp.bayes_conjugate("duration", D, model="exponential", prior=(3, 2))
    _close(fit.log_marginal_likelihood, ref["lml"], 1e-11)
    _close(fit.prob(above=0.4, below=0.6), ref["prob"])
    x = np.array([0.3, 1.0, 2.5])
    _close(fit.predictive().pdf(x), ref["pred_pdf"])
    _close(fit.predictive().cdf(x), ref["pred_cdf"])


def test_conjugate_normal_known_sigma_evidence_and_predictive():
    ref = REF["conjugate"]["normal_known"]
    fit = sp.bayes_conjugate("y", D, model="normal", sigma=1.3, prior=(0.5, 2))
    _close(fit.log_marginal_likelihood, ref["lml"], 1e-11)
    _close(fit.prob(above=0.9, below=1.2), ref["prob"])
    _close(fit.predictive().cdf([-1, 0.7, 2]), ref["pred_cdf"])


def test_conjugate_normal_unknown_variance_with_a_proper_prior():
    ref = REF["conjugate"]["normal_unknown"]
    fit = sp.bayes_conjugate("y", D, model="normal", prior=(0.4, 2, 3, 2.5))
    _close(fit.log_marginal_likelihood, ref["lml"], 1e-11)
    _close(fit.posterior_parameters.iloc[0], ref["parameters"])
    cols = ["mean", "sd", "lower", "median", "upper"]
    _close(fit.table.loc["mean", cols], ref["mean"])
    _close(fit.table.loc["variance", cols], ref["variance"])
    _close(fit.prob("mean", above=0.9, below=1.2), ref["prob_mean"])
    _close(fit.prob("variance", above=1, below=1.5), ref["prob_variance"])
    _close(fit.predictive().pdf([-1, 0.7, 2]), ref["pred_pdf"])
    _close(fit.predictive().cdf([-1, 0.7, 2]), ref["pred_cdf"])


# -------------------------------------------------- bayes_method_comparison
def test_limits_of_agreement_of_given_draws():
    ref = REF["agreement"]
    rng = np.random.default_rng(0)
    v = np.repeat(rng.normal(size=12), 2)
    df = pd.DataFrame({"id": np.repeat(np.arange(12), 2), "ref": v})
    df["new"] = v + rng.normal(size=24)
    df["ref"] += rng.normal(size=24)
    fit = sp.bayes_method_comparison(
        df, "ref", "new", "id", draws=40, burnin=20, seed=1, level=0.9
    )
    given = pd.DataFrame(ref["draws"])
    assert set(given.columns) <= set(fit.draws.columns)
    fit.draws = given
    out = fit.agreement([-2, 0, 3.5])
    _close(
        out[["true", "bias", "lower", "upper", "limit_lower", "limit_upper"]],
        ref["table"],
        1e-12,
    )
    # level= replaces the level of the fit
    narrow = fit.agreement([0], level=0.5)
    assert out["lower"][1] < narrow["lower"][0] < narrow["upper"][0] < out["upper"][1]


# -------------------------------------------------------- bayes_quadrature
def test_quadrature_in_three_parameters_expectations_and_mode():
    # R: the coefficients integrate out analytically given sigma, so the
    # reference is a one-dimensional adaptive integral at 1e-13
    ref = REF["quadrature"]
    x, y = D["x1"].to_numpy(), D["y"].to_numpy()

    def loglik(p):
        z = (y - p["b0"] - p["b1"] * x) / p["s"]
        return float(
            -y.size * np.log(p["s"]) - 0.5 * z @ z - 0.5 * y.size * np.log(2 * np.pi)
        )

    fit = sp.bayes_quadrature(
        loglik,
        {"b0": 1.0, "b1": 0.5, "s": 1.0},
        priors={
            "b0": "normal(0, sd=5)",
            "b1": "normal(0, sd=2)",
            "s": "half_cauchy(0, 2)",
        },
        tol=1e-6,
    )
    sd = np.asarray(ref["sd"])
    _close(fit.log_marginal_likelihood, ref["lml"], atol=1e-8)
    assert np.all(np.abs(fit.table["mean"] - ref["mean"]) <= 1e-7 * sd)
    _close(fit.table["sd"], ref["sd"], 1e-7)
    q = fit.table[["lower", "median", "upper"]].to_numpy()
    # our quantiles interpolate the distribution function between nodes
    assert np.all(np.abs(q - ref["quantiles"]) <= 1e-5 * sd[:, None])
    # joint mode on the unconstrained scale: both sides stop an optimiser
    assert np.all(np.abs(fit.table["mode"] - ref["mode"]) <= 1e-6 * sd)
    _close(fit.expect(lambda p: p["b1"] / p["s"]), ref["expect"][0], 1e-7)
    _close(fit.expect(lambda p: np.exp(p["b1"])), ref["expect"][1], 1e-7)


# ------------------------------------------------- bayes_r2 of count models
def _count_fit(key):
    ref = REF["bayes_r2"][key]
    draws = np.array(ref["draws"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.bayes_regress(
            "count ~ x1", D, model=key, draws=150, burnin=20, chains=2, seed=1
        )
    new = fit.draws.copy()
    assert new.shape == draws.shape
    if key == "negbin":  # rstanarm: variance mu + mu^2 / phi; ours alpha = 1/phi
        assert list(new.columns)[-1] == "alpha"
        draws[:, -1] = 1.0 / draws[:, -1]
    new.iloc[:, :] = draws
    fit.draws = new
    return fit, ref


@pytest.mark.parametrize("key", ["poisson", "negbin"])
def test_bayes_r2_of_count_models(key):
    fit, ref = _count_fit(key)
    assert ref["refused"]  # rstanarm::bayes_R2 is for gaussian and binomial only
    _close(sp.bayes_r2(fit, kind="model").draws, ref["bayes_R2"], 1e-9)
    _close(sp.bayes_r2(fit, kind="residual").draws, ref["residual"], 1e-11)


# ------------------------------------- loo_predict through a fitted model
@pytest.mark.parametrize("what", ["linear", "mean"])
@pytest.mark.filterwarnings("ignore::statspai.exceptions.StatsPAIWarning")
def test_loo_predict_through_the_fitted_model(what):
    # two of the 300 Stan draws repeat their predecessor, and for three
    # observations such a pair straddles the tail cutoff of the smoothing
    fit, _ = _count_fit("poisson")
    res = sp.loo(fit, r_eff=1.0)
    _close(sp.loo_predict(fit, res, what=what), REF["loo"][what], 1e-11)


# --------------------------------------------------------------------- ppc
@pytest.mark.parametrize("model", list(REF["ppc"]))
def test_ppc_replicates_have_the_probabilities_of_the_likelihood(model):
    """Share of a replicated sample above c, with the parameters held fixed.

    Stochastic: 20,000 replicated samples per parameter value. The mean share
    must lie within 4.5 standard errors of the exact probability (R's
    distribution functions) and its variance within 6 percent of the
    binomial one (its own standard error is 1 percent).
    """
    ref = REF["ppc"][model]
    d = D.copy()
    d["ord"] = pd.cut(d["y"], [-9, 0, 1.5, 99], labels=False)
    d["cens"] = d["y"].clip(lower=0)
    y = {
        "logit": "ybin",
        "probit": "ybin",
        "poisson": "count",
        "negbin": "count",
        "tobit": "cens",
        "oprobit": "ord",
        "ologit": "ord",
        "acat": "ord",
    }.get(model, "y")
    extra = {"tobit": {"lower": 0.0}}.get(model, {})
    for key, name in (("nu", "dof"), ("tau", "quantile")):
        if key in ref:
            extra[name] = ref[key]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.bayes_regress(
            f"{y} ~ x1", d, model=model, draws=20, burnin=20, seed=1, **extra
        )
    reps = 20_000
    for row, (p, v) in zip(ref["draws"], ref["share"]):
        assert len(row) == fit.draws.shape[1]
        fit.draws = pd.DataFrame(np.tile(row, (reps, 1)), columns=fit.draws.columns)
        fit.chain = np.zeros(reps, dtype=int)

        def share(z):
            return np.mean(np.asarray(z) > ref["c"])

        got = sp.ppc(fit, stat=share, draws=reps, seed=3)
        assert abs(got.replicated.mean() - p) <= 4.5 * np.sqrt(v / reps)
        assert got.replicated.var() == pytest.approx(v, rel=0.06)
        # the p-value is the share of replicates at or above the observed one
        assert got.p_value == np.mean(got.replicated >= got.observed)


# ----------------------------------------------------------- savage_dickey
@pytest.mark.parametrize("case", ["a", "b"])
def test_savage_dickey_at_a_value_other_than_zero(case):
    # R: the restriction beta_j = v read at zero by bayesics after shifting
    # the response by v x_j and the prior mean by v
    ref = REF["savage_dickey"][case]
    fit = sp.bayes_regress(
        "y ~ x1 + x2",
        D,
        model="conjugate",
        prior_mean=np.array(ref["prior_mean"], float),
        prior_var=np.array(ref["prior_var"], float),
        sigma2_prior=(ref["shape"], ref["rate"]),
        seed=1,
    )
    for name, v, bf10 in zip(ref["names"], ref["value"], ref["bf10"]):
        out = sp.savage_dickey(fit, name, value=v)
        assert out["estimator"] == "exact"
        _close(-out["log_bf01"], np.log(bf10))


# --------------------------------------------------------------------- abc
def test_abc_rejection_with_standard_deviation_scaling():
    ref = REF["abc_sd"]
    sims = pd.read_csv(FIX / "bayes2_abc_sims.csv", float_precision="round_trip")
    theta = sims[["mu", "sigma"]].to_numpy()
    stats_ = sims[["s_mean", "s_logsd", "s_median"]].to_numpy()
    fit = sp.abc(
        lambda th, rng: stats_[: len(th)],
        ref["target"],
        lambda rng, size: theta[:size],
        n_sim=len(theta),
        quantile=0.05,
        scale="sd",
        names=["mu", "sigma"],
        vectorized=True,
        seed=1,
    )
    rows = np.asarray(ref["rows"]) - 1
    # the two scalings accept different simulations here
    assert set(ref["rows"]) != set(ref["mad_rows"])
    got = fit.draws[["mu", "sigma"]].to_numpy()
    np.testing.assert_allclose(got, theta[rows], rtol=1e-15)
    _close(fit.params, ref["mean"], 1e-12)
    _close(fit.std_errors, ref["sd_post"], 1e-12)
    # the denominator of the sd is n: compare up to that factor
    ratio = fit.model_info["scale"].to_numpy() / np.asarray(ref["sd"])
    np.testing.assert_allclose(ratio, ratio[0], rtol=1e-12)
