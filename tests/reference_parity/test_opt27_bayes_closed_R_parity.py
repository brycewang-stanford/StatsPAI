"""Options of the closed-form and diagnostic Bayesian functions, against R.

Intervals of draws (``coda``), Pareto smoothing (``loo``), densities
(``mvtnorm``) and base R. Nothing here is a comparison of two random runs:
where draws are involved, both sides work on the same draws.

Fixtures: ``_fixtures/_generate_opt27_bayes_closed.R`` and
``_fixtures/_generate_opt27_bayes_closed_draws.py``.
"""

import importlib.util
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import ConvergenceFailure

HERE = Path(__file__).parent / "_fixtures"
REF = json.loads((HERE / "opt27_bayes_closed_R.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(HERE / "opt27_bayes_closed.csv")


@pytest.fixture(scope="module")
def chain():
    return pd.read_csv(HERE / "opt27_bayes_closed_chain.csv")


def test_highest_density_columns_of_the_summary(chain):
    out = sp.mcmc_summary(chain, hpd=0.9)
    np.testing.assert_allclose(out["hpd_lower"], REF["hpd"]["lower"], rtol=1e-12)
    np.testing.assert_allclose(out["hpd_upper"], REF["hpd"]["upper"], rtol=1e-12)


def test_median_absolute_deviation_along_each_axis(data):
    frame = data[["x", "z", "y"]]
    ref = REF["mad"]
    for x in (frame, frame.to_numpy()):
        np.testing.assert_allclose(sp.mad_sd(x, axis=0), ref["columns"], rtol=1e-12)
        np.testing.assert_allclose(sp.mad_sd(x, axis=1), ref["rows"], rtol=1e-12)
        assert sp.mad_sd(x, axis=None) == pytest.approx(ref["all"], rel=1e-12)
    # a frame keeps its labels
    assert list(sp.mad_sd(frame).index) == ["x", "z", "y"]
    assert sp.mad_sd(frame, axis=1).index.equals(frame.index)


@pytest.mark.parametrize("stat", ["max", "median", "min", "skew", "var"])
def test_predictive_check_statistics(data, chain, stat):
    rows = chain["g"].to_numpy()[:2400].reshape(50, 48)

    # the draws of the replicated outcome are the committed ones
    fit = sp.bayes_regress("y ~ x", data, draws=60, burnin=20, seed=1)
    fit.posterior_predict = lambda draws=None, seed=None: rows
    out = sp.ppc(fit, stat=stat)
    ref = REF["ppc"][stat]
    assert out.observed == pytest.approx(ref["observed"], rel=1e-12)
    np.testing.assert_allclose(out.replicated, ref["rows"], rtol=1e-12)
    assert out.p_value == np.mean(np.asarray(ref["rows"]) >= ref["observed"])


def test_bayes_factor_of_exact_marginal_likelihoods(data):
    # R: mvtnorm::dmvt of the outcome, whose marginal law is multivariate t
    kw = dict(
        model="conjugate", prior_var=4.0, sigma2_prior=(5.0, 3.0), draws=50, seed=1
    )
    full = sp.bayes_regress("y ~ x + z", data, **kw)
    small = sp.bayes_regress("y ~ x", data, **kw)
    out = sp.bayes_factor(full, small, names=["full", "small"], method="exact")
    ref = REF["conjugate"]
    assert list(out.table.index) == ["full", "small"]
    np.testing.assert_allclose(
        out.table["log_marglik"], [ref["full"], ref["small"]], rtol=1e-12
    )
    assert out.log_bf == pytest.approx(ref["full"] - ref["small"], rel=1e-11)
    assert set(out.methods.values()) == {"exact"}


def test_bayes_factor_by_gelfand_dey_reads_that_estimator(data):
    # The estimator itself is compared with quadrature in
    # test_bayes_regress_exact_posterior.py; the option selects it.
    fits = [
        sp.bayes_regress(f, data, model="normal", draws=2000, burnin=200, seed=1)
        for f in ("y ~ x + z", "y ~ x")
    ]
    out = sp.bayes_factor(*fits, method="gelfand-dey")
    want = [f.log_marginal_likelihood("gelfand-dey") for f in fits]
    np.testing.assert_array_equal(out.table["log_marglik"], want)


def test_one_length_scale_for_all_regressors(data):
    # R: mvtnorm::dmvnorm, maximised by optim and Newton steps
    kw = dict(ard=False, mean=0.0, likelihood="ml")
    fixed = sp.gp_regress(
        "y ~ x + z",
        data,
        length_scale=0.9,
        signal_var=1.3,
        noise_var=0.5,
        optimize_hyper=False,
        **kw,
    )
    assert fixed.loglik == pytest.approx(REF["gp_fixed"], rel=1e-12)
    fit = sp.gp_regress("y ~ x + z", data, seed=0, **kw)
    ref = REF["gp"]
    assert ref["grad"] < 1e-6
    assert fit.loglik == pytest.approx(ref["loglik"], rel=1e-10)
    np.testing.assert_allclose(
        fit.params.to_numpy()[:3],
        [ref["length"], ref["signal"], ref["noise"]],
        rtol=1e-6,
    )


def test_kfold_with_stated_folds(data):
    # A least-squares fit is one "draw", so the score has no simulation error.
    class Fit:
        def __init__(self, train):
            X = np.column_stack([np.ones(len(train)), train["x"], train["z"]])
            self.b, rss, *_ = np.linalg.lstsq(X, train["y"].to_numpy(), rcond=None)
            self.s = np.sqrt(float(rss[0]) / (len(train) - 3))

        def log_lik(self, new=None):
            new = data if new is None else new
            mean = self.b[0] + self.b[1] * new["x"] + self.b[2] * new["z"]
            return stats.norm.logpdf(new["y"], mean, self.s)[None, :]

    out = sp.kfold(Fit(data), folds=data["fold"], refit=Fit, data=data)
    ref = REF["kfold"]
    e = out.pointwise
    assert e["elpd"].sum() == pytest.approx(ref["elpd"], rel=1e-10)
    assert np.sqrt(len(e)) * e["elpd"].std(ddof=1) == pytest.approx(
        ref["se"], rel=1e-10
    )
    assert e["p"].sum() == pytest.approx(ref["p"], rel=1e-9)


def test_loo_without_the_weights_is_the_same_loo(data):
    fit = sp.bayes_regress("y ~ x", data, draws=500, burnin=100, seed=1)
    a, b = sp.loo(fit, save_weights=True), sp.loo(fit, save_weights=False)
    pd.testing.assert_frame_equal(a.pointwise, b.pointwise)


def test_anova_scale_of_the_random_effects(data):
    # R: a double sum over the two log variances of the marginal density
    ref = REF["anova"]
    for name, scale in (("wide", 1.0), ("narrow", 0.3)):
        out = sp.bf_anova("y ~ a", data, random="id", scale_random=scale)
        assert out.models["log_bf"].iloc[0] == pytest.approx(ref[name], rel=1e-6)


def test_quadrature_with_a_bounded_parameter():
    # 7 successes in 20 trials under Beta(2, 3), unnormalised
    def logpost(p):
        return 8.0 * np.log(p[0]) + 15.0 * np.log1p(-p[0])

    kw = dict(tol=1e-9)
    fit = sp.bayes_quadrature(
        lambda t: logpost([t["p"]]), {"p": 0.4}, bounds={"p": (0.0, 1.0)}, **kw
    )
    ref = REF["beta"]
    row = fit.table.loc["p"]
    assert fit.log_integral == pytest.approx(ref["log_integral"], rel=1e-10)
    for name in ("mean", "sd"):
        assert row[name] == pytest.approx(ref[name], rel=1e-9)
    for name in ("lower", "median", "upper"):
        assert row[name] == pytest.approx(ref[name], rel=1e-6)
    # names are labels, and the evaluation budget stops instead of truncating
    named = sp.bayes_quadrature(
        lambda t: float(stats.norm.logpdf(t[0], 1.0, 2.0)), [0.5], param_names=["mu"]
    )
    assert list(named.table.index) == ["mu"]
    assert named.table.loc["mu", "sd"] == pytest.approx(2.0, rel=1e-6)
    with pytest.raises(ConvergenceFailure, match="evaluations"):
        sp.bayes_quadrature(
            lambda t: float(stats.norm.logpdf(t[0], 1.0, 2.0)), [0.5], max_eval=5
        )


@pytest.mark.parametrize("model", ["normal", "binomial"])
def test_change_point_of_normal_and_grouped_binomial_series(model):
    # R: one marginal density per position (mvtnorm::dmvt; beta-binomial)
    ref, series = REF["change"][model], REF["change"]["series"]
    if model == "normal":
        kw = dict(y=series["normal"], prior=(0.2, 0.5, 2.0, 1.5))
    else:
        kw = dict(y=series["successes"], trials=series["trials"], prior=(2.0, 3.0))
    fit = sp.bayes_changepoint(model=model, **kw)
    assert fit.log_marginal_likelihood == pytest.approx(ref["lml"], rel=1e-10)
    prob = np.asarray(fit.probabilities(), dtype=float).ravel()
    np.testing.assert_allclose(prob[1:], ref["prob"], rtol=1e-8)
    names = ["mean1", "mean2"] if model == "normal" else ["p1", "p2"]
    np.testing.assert_allclose(fit.params[names], ref["params"], rtol=1e-9)


def _draws_module():
    path = HERE / "_generate_opt27_bayes_closed_draws.py"
    spec = importlib.util.spec_from_file_location("opt27_draws", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("case", ["plain", "smooth", "adapted"])
def test_importance_sampling_on_given_draws(data, case):
    # R: mvtnorm::dmvt for the proposal, loo::psis for the smoothing
    draws = json.loads(
        (HERE / "opt27_bayes_closed_is.json").read_text(encoding="utf-8")
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Pareto k of the narrow proposal
        fit = _draws_module().run(data, case)
    np.testing.assert_allclose(fit.draws, draws[case]["draws"], rtol=1e-9)
    ref = REF["is"][case]
    for name in ("mean", "sd", "mcse"):
        np.testing.assert_allclose(fit.table[name], ref[name], rtol=1e-8)
    assert fit.ess == pytest.approx(ref["ess"], rel=1e-8)
    assert fit.pareto_k == pytest.approx(ref["k"], rel=1e-8)
    assert fit.log_integral == pytest.approx(ref["log_integral"], rel=1e-9)
    assert list(fit.table.index) == ["a", "b", "s"]
    if case == "adapted":
        # the second proposal is the moments of the first round, whose draws
        # are those of the run without adaptation
        first = REF["is"]["plain"]
        np.testing.assert_allclose(fit.proposal["mean"], first["next_mean"], rtol=1e-8)
        np.testing.assert_allclose(fit.proposal["cov"], first["next_cov"], rtol=1e-7)


def test_parameter_names_of_importance_sampling_are_labels():
    def logpost(t):
        return float(stats.norm.logpdf(t, [1.0, -1.0], 1.0).sum())

    a = sp.importance_sampling(logpost, [0.0, 0.0], draws=200, seed=1)
    b = sp.importance_sampling(
        logpost, [0.0, 0.0], draws=200, seed=1, param_names=["mu", "nu"]
    )
    assert list(b.table.index) == ["mu", "nu"]
    np.testing.assert_array_equal(a.table.to_numpy(), b.table.to_numpy())


@pytest.mark.parametrize("model", ["irm", "pliv"])
def test_bayes_dml_updates_the_estimate_of_that_model(model):
    rng = np.random.default_rng(3)
    n = 400
    df = pd.DataFrame(rng.normal(size=(n, 2)), columns=["x1", "x2"])
    df["z"] = rng.normal(size=n)
    df["d"] = (df["x1"] + rng.normal(size=n) > 0) * 1
    df["y"] = 0.5 * df["d"] + df["x1"] + rng.normal(size=n)
    kw = dict(covariates=["x1", "x2"], model=model, random_state=7, n_folds=3)
    if model == "pliv":
        with pytest.raises(sp.exceptions.MethodIncompatibility, match="instrument"):
            sp.bayes_dml(df, y="y", treatment="d", **kw)
        return
    base = sp.dml(df, y="y", treat="d", **kw)
    out = sp.bayes_dml(df, y="y", treatment="d", prior_mean=0.2, prior_sd=0.1, **kw)
    assert out.dml_point == base.estimate and out.dml_se == base.se
    w = base.se**-2 / (base.se**-2 + 0.1**-2)
    assert out.posterior_mean == pytest.approx(
        w * base.estimate + (1 - w) * 0.2, rel=1e-12
    )
    # the number of draws touches the draws alone
    more = sp.bayes_dml(
        df, y="y", treatment="d", prior_mean=0.2, prior_sd=0.1, n_samples=50, **kw
    )
    assert len(more.draws) == 50 and more.posterior_mean == out.posterior_mean


def test_concentration_of_the_bayesian_bootstrap(data):
    # Dirichlet weights with parameter c: the mean of y has variance
    # s^2 / (n c + 1), s^2 with divisor n (c = 1 is Rubin's bootstrap)
    y = data["y"].to_numpy()
    for c in (1.0, 0.25, 4.0):
        fit = sp.bayes_bootstrap("y ~ 1", data, draws=20000, seed=5, concentration=c)
        sd = np.sqrt(y.var() / (y.size * c + 1.0))
        # 20,000 independent draws: the sd has a relative error of 0.5 percent
        assert fit.draws.iloc[:, 0].std() == pytest.approx(sd, rel=0.02)


def test_anova_scale_of_the_random_effects_against_bayesfactor(data):
    # R BayesFactor averages the likelihood over random variances and prints
    # the relative error of that average (0.4 percent and less); the exact integral
    # above lies within four of them.
    ref = json.loads((HERE / "opt27_bf_random_R.json").read_text(encoding="utf-8"))
    for name, scale in (("wide", 1.0), ("narrow", 0.3)):
        out = sp.bf_anova("y ~ a", data, random="id", scale_random=scale)
        assert ref[name]["error"] < 0.004
        gap = out.models["log_bf"].iloc[0] - ref[name]["log_bf"]
        assert abs(gap) < 4 * ref[name]["error"]
