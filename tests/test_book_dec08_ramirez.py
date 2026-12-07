"""Ramirez-Hassan, *Introduction to Bayesian Econometrics* problem report
(2026-12-08): items B1, B2, C2, C3, C5, C6, C10.

Reference numbers come from Stata 18 MP, R 4.5.2 (stochvol 3.2.9,
bvartools, sirt) or closed forms; each test names its source.
"""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.special import logsumexp

import statspai as sp
from statspai.exceptions import MethodIncompatibility

# --------------------------------------------------------------------------
# B1  sp.bma(method='gprior'): variance of the intercept / always terms
# --------------------------------------------------------------------------


def _bma_data() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 60
    X = rng.normal(size=(n, 4)) + np.array([2.0, -1.0, 0.5, 3.0])
    y = 1 + 0.8 * X[:, 0] + 0.3 * X[:, 2] + rng.normal(size=n)
    d = pd.DataFrame(X, columns=["x1", "x2", "x3", "x4"])
    d["y"] = y
    # the CSV Stata read held these values to 6 decimals
    return d.round(6)


def test_bma_gprior_intercept_sd_matches_stata():
    # Stata 18: bmaregress y x1-x4, gprior(fixed 10) mprior(uniform)
    #   e(b_bma), sqrt(diag(e(V_bma)))
    d = _bma_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.bma("y ~ x1 + x2 + x3 + x4", d, method="gprior", g=10)
    tab = fit.table
    stata_mean = {
        "x1": 0.75180176692108,
        "x2": -0.044414298713328,
        "x3": 0.42508084496202,
        "x4": 0.032829679746308,
        "Intercept": 0.82082058941239,
    }
    stata_var = {
        "x1": 0.026010464354509,
        "x2": 0.014029461902253,
        "x3": 0.019428971534077,
        "x4": 0.0076219528256731,
        "Intercept": 0.18069700600953,
    }
    for name in stata_mean:
        # enumeration is exact on both sides: agreement to rounding
        assert tab.loc[name, "post_mean"] == pytest.approx(stata_mean[name], rel=1e-9)
        assert tab.loc[name, "post_sd"] ** 2 == pytest.approx(stata_var[name], rel=1e-9)


def test_bma_gprior_always_terms_closed_form_and_order():
    # Flat prior on the intercept and the always terms, g-prior on the
    # residualised free slopes: within a model the posterior covariance is
    # E(sigma2 | y) * (X'X + blockdiag(0, Xc'Xc / g))^-1, an independent
    # route to the variances the code builds from (X0'X0)^-1 plus the
    # shrunk slope variance.
    d = _bma_data()
    g, n = 10.0, len(d)
    s = g / (1 + g)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = sp.bma(
            "y ~ x1 + x2 + x3 + x4", d, method="gprior", g=g, always=["x4", "x2"]
        )
        b = sp.bma(
            "y ~ x1 + x2 + x3 + x4", d, method="gprior", g=g, always=["x2", "x4"]
        )
    # the order of always= does not matter (it swapped the means before)
    pd.testing.assert_frame_equal(a.table, b.table, rtol=1e-12, atol=0)

    y = d["y"].to_numpy()
    cols = {"Intercept": None, "x1": 0, "x2": 1, "x3": 2, "x4": 3}
    Xall = d[["x1", "x2", "x3", "x4"]].to_numpy()
    X0 = np.column_stack([np.ones(n), Xall[:, [1, 3]]])
    q, _ = np.linalg.qr(X0)
    yc = y - q @ (q.T @ y)
    rss0 = yc @ yc
    logml, means, varis = [], [], []
    for k in range(3):
        for free in itertools.combinations([0, 2], k):
            free = list(free)
            Xf = Xall[:, free]
            Xc = Xf - q @ (q.T @ Xf)
            X = np.column_stack([X0, Xf])
            if free:
                bc = np.linalg.lstsq(Xc, yc, rcond=None)[0]
                r2 = 1 - np.sum((yc - Xc @ bc) ** 2) / rss0
            else:
                r2 = 0.0
            S = rss0 * (1 - s * r2)
            vs = S / (n - X0.shape[1] - 2)
            P = np.zeros((X.shape[1], X.shape[1]))
            if free:
                P[3:, 3:] = Xc.T @ Xc / g
            A = X.T @ X + P
            mean = np.linalg.solve(A, X.T @ y)
            cov = vs * np.linalg.inv(A)
            logml.append(-0.5 * k * np.log1p(g) - 0.5 * (n - 3) * np.log1p(-s * r2))
            full_m, full_v = np.zeros(5), np.zeros(5)
            order = [None, 1, 3] + free  # positions in (Intercept, x1..x4)
            for j, c in enumerate(order):
                pos = 0 if c is None else c + 1
                full_m[pos], full_v[pos] = mean[j], cov[j, j]
            means.append(full_m)
            varis.append(full_v)
    p = np.exp(np.array(logml) - logsumexp(logml))
    M, V = np.array(means), np.array(varis)
    pm = p @ M
    psd = np.sqrt(p @ (V + M**2) - pm**2)
    for name, c in cols.items():
        pos = 0 if c is None else c + 1
        assert a.table.loc[name, "post_mean"] == pytest.approx(pm[pos], rel=1e-9)
        assert a.table.loc[name, "post_sd"] == pytest.approx(psd[pos], rel=1e-9)


# --------------------------------------------------------------------------
# B2  sp.nbreg: /lnalpha and alpha with SE and CI; LR test of alpha = 0
# --------------------------------------------------------------------------


def _nb_data() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    n = 80
    x1 = rng.normal(size=n).round(4)
    x2 = rng.binomial(1, 0.4, n)
    mu = np.exp(0.5 + 0.4 * x1 - 0.3 * x2)
    y = rng.negative_binomial(2, 2 / (2 + mu))
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


def test_nbreg_ancillary_matches_stata_nb2():
    # Stata 18: nbreg y x1 x2
    #   _b[/lnalpha] -.45875538117879, _se[/lnalpha] .34669335314248,
    #   e(alpha) .63206984216974; table: alpha SE .2191344,
    #   CI [.3203754, 1.247013]; e(chi2_c) 24.697284901279
    fit = sp.nbreg("y ~ x1 + x2", _nb_data())
    anc = fit.model_info["ancillary"]
    assert list(anc.index) == ["/lnalpha", "alpha"]
    # ML convergence on both sides: 1e-6
    assert anc.loc["/lnalpha", "coef"] == pytest.approx(-0.45875538117879, rel=1e-6)
    assert anc.loc["/lnalpha", "std_err"] == pytest.approx(0.34669335314248, rel=1e-6)
    assert anc.loc["alpha", "coef"] == pytest.approx(0.63206984216974, rel=1e-6)
    # Stata's display has 7 significant digits
    assert anc.loc["alpha", "std_err"] == pytest.approx(0.2191344, abs=1e-7)
    assert anc.loc["alpha", "ci_lower"] == pytest.approx(0.3203754, abs=1e-7)
    assert anc.loc["alpha", "ci_upper"] == pytest.approx(1.247013, abs=1e-6)
    # identities: alpha = exp(lnalpha), CI = exp(CI of lnalpha)
    assert anc.loc["alpha", "coef"] == pytest.approx(
        np.exp(anc.loc["/lnalpha", "coef"])
    )
    assert anc.loc["alpha", "ci_upper"] == pytest.approx(
        np.exp(anc.loc["/lnalpha", "ci_upper"])
    )
    # params unchanged: still only the coefficients
    assert list(fit.params.index) == ["Intercept", "x1", "x2"]
    assert fit.diagnostics["alpha SE"] == pytest.approx(anc.loc["alpha", "std_err"])
    assert fit.diagnostics["LR test vs Poisson (chi2)"] == pytest.approx(
        24.697284901279, rel=1e-7
    )


def test_nbreg_ancillary_matches_stata_nb1_robust():
    # Stata 18: nbreg y x1 x2, dispersion(constant) vce(robust)
    #   _b[/lndelta] .20534979992839, _se[/lndelta] .30508281369219,
    #   e(delta) 1.2279545282517; delta SE .3746278, CI [.6752978, 2.2329]
    fit = sp.nbreg("y ~ x1 + x2", _nb_data(), dispersion="constant", robust="robust")
    anc = fit.model_info["ancillary"]
    assert list(anc.index) == ["/lndelta", "delta"]
    assert anc.loc["/lndelta", "coef"] == pytest.approx(0.20534979992839, rel=1e-6)
    assert anc.loc["/lndelta", "std_err"] == pytest.approx(0.30508281369219, rel=1e-6)
    assert anc.loc["delta", "coef"] == pytest.approx(1.2279545282517, rel=1e-6)
    assert anc.loc["delta", "std_err"] == pytest.approx(0.3746278, abs=1e-7)
    assert anc.loc["delta", "ci_lower"] == pytest.approx(0.6752978, abs=1e-7)
    assert anc.loc["delta", "ci_upper"] == pytest.approx(2.2329, abs=1e-4)


def test_nbreg_lr_test_nb1_matches_stata():
    # Stata 18: nbreg y x1 x2, dispersion(constant); e(chi2_c) 25.267518806991
    fit = sp.nbreg("y ~ x1 + x2", _nb_data(), dispersion="constant")
    assert fit.diagnostics["LR test vs Poisson (chi2)"] == pytest.approx(
        25.267518806991, rel=1e-7
    )


# --------------------------------------------------------------------------
# C10  sp.bayes_bootstrap(weight_draws=)
# --------------------------------------------------------------------------


def _boot_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=50)})
    df["y"] = 1 + df["x"] + rng.normal(size=50)
    return df


def test_bayes_bootstrap_external_weights_reproduce_wls():
    df = _boot_df()
    W = np.random.default_rng(2).dirichlet(np.ones(50), size=40)
    # rows rescaled: weighted least squares is scale invariant
    fit = sp.bayes_bootstrap("y ~ x", df, weight_draws=3.0 * W)
    X = np.column_stack([np.ones(50), df["x"]])
    ref = np.array(
        [
            np.linalg.lstsq(X * np.sqrt(w)[:, None], df["y"] * np.sqrt(w), rcond=None)[
                0
            ]
            for w in W
        ]
    )
    np.testing.assert_allclose(fit.draws.to_numpy(), ref, rtol=1e-10, atol=1e-12)
    assert fit.n_draws == 40
    stat = sp.bayes_bootstrap(
        data=df,
        statistic=lambda d, w: np.average(d["y"], weights=w),
        weight_draws=W,
    )
    np.testing.assert_allclose(
        stat.draws["statistic"], W @ df["y"].to_numpy(), rtol=1e-12
    )


def test_bayes_bootstrap_external_weights_refusals():
    df = _boot_df()
    W = np.random.default_rng(2).dirichlet(np.ones(50), size=40)
    with pytest.raises(MethodIncompatibility, match="columns"):
        sp.bayes_bootstrap("y ~ x", df, weight_draws=W[:, :10])
    with pytest.raises(MethodIncompatibility, match="non-negative"):
        sp.bayes_bootstrap("y ~ x", df, weight_draws=-W)
    with pytest.raises(MethodIncompatibility, match="draws="):
        sp.bayes_bootstrap("y ~ x", df, weight_draws=W, draws=10)
    with pytest.raises(MethodIncompatibility, match="2-D"):
        sp.bayes_bootstrap("y ~ x", df, weight_draws=W[0])


# --------------------------------------------------------------------------
# C3  sp.stochvol(covariates=)
# --------------------------------------------------------------------------


def _sv_regression_data() -> pd.DataFrame:
    # Ramirez-Hassan section 8.3 design: T = 1250, mu = -10, phi = 0.95,
    # sigma = 0.3, beta = (0.5, 0.3)
    rng = np.random.default_rng(10101)
    t_len, mu, phi, sig = 1250, -10.0, 0.95, 0.3
    x = rng.normal(size=(t_len, 2))
    h = np.empty(t_len)
    h[0] = rng.normal(mu, sig / np.sqrt(1 - phi**2))
    for t in range(1, t_len):
        h[t] = mu + phi * (h[t - 1] - mu) + rng.normal(0, sig)
    y = x @ np.array([0.5, 0.3]) + rng.normal(size=t_len) * np.exp(h / 2)
    return pd.DataFrame({"y": y, "x1": x[:, 0], "x2": x[:, 1]})


def test_stochvol_covariates_against_r_stochvol():
    # R 4.5.2, stochvol 3.2.9 on the same data:
    #   svsample(y, designmatrix = cbind(x1, x2), draws = 50000,
    #            burnin = 5000, priormu = c(0, 10), priorsigma = 1,
    #            priorphi = c(5, 1.5), priorbeta = c(0, 10000))
    #   posterior means / sds below. stochvol linearises log y^2 with the
    #   10-component mixture of Omori et al.; sp.stochvol uses the
    #   7-component one of Kim, Shephard and Chib, so the two posteriors
    #   differ slightly: we allow 15% of a posterior sd (observed <= 6%).
    r_mean = {
        "mu": -10.0787434397,
        "phi": 0.9634473402,
        "sigma": 0.2188030275,
        "x1": 0.5000120480,
        "x2": 0.2999613997,
    }
    r_sd = {
        "mu": 0.1948190269,
        "phi": 0.0128974793,
        "sigma": 0.0349213313,
        "x1": 0.0001749843,
        "x2": 0.0001641210,
    }
    d = _sv_regression_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.stochvol(
            "y",
            data=d,
            covariates=["x1", "x2"],
            demean=False,
            draws=10000,
            burnin=2000,
            seed=1,
        )
    assert list(fit.params.index) == ["mu", "phi", "sigma", "x1", "x2"]
    for k in r_mean:
        assert abs(fit.params[k] - r_mean[k]) < 0.15 * r_sd[k], k
        assert fit.table.loc[k, "sd"] == pytest.approx(r_sd[k], rel=0.15)
    assert fit.model_info["volatility"].shape == (1250, 3)


def test_stochvol_beta_step_joint_distribution():
    # Successive-conditional simulator for the beta step with the log
    # variances held fixed: alternate y ~ N(X beta, diag(exp(h))) and
    # beta ~ p(beta | y, h). The stationary marginal of beta is its prior
    # N(b0, B0 I) exactly when the full conditional is right.
    from statspai.mcmc._sv_regression import _draw_beta

    rng = np.random.default_rng(4)
    n = 12
    X = np.column_stack([np.ones(n), rng.normal(size=n)])
    h = rng.normal(-1.0, 0.7, size=n)
    b0, B0 = 0.5, 2.0
    beta = rng.normal(b0, np.sqrt(B0), size=2)
    out = np.empty((40000, 2))
    for s in range(out.shape[0]):
        y = X @ beta + np.exp(h / 2) * rng.normal(size=n)
        beta = _draw_beta(rng, y, X, h, b0, B0)
        out[s] = beta
    # the simulator mixes slowly (the data are informative): tolerances
    # from batch means of 40 batches
    batches = out.reshape(40, -1, 2).mean(axis=1)
    se = batches.std(axis=0, ddof=1) / np.sqrt(40)
    assert np.all(np.abs(out.mean(axis=0) - b0) < 4 * se)
    assert out.var(axis=0) == pytest.approx([B0, B0], rel=0.1)


def test_stochvol_covariates_intercept_and_refusals():
    d = _sv_regression_data().iloc[:200]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.stochvol("y", data=d, covariates=["x1"], draws=200, burnin=100, seed=2)
    assert list(fit.params.index) == ["mu", "phi", "sigma", "Intercept", "x1"]
    with pytest.raises(MethodIncompatibility, match="rows"):
        sp.stochvol(d["y"].to_numpy(), covariates=np.ones((10, 1)), draws=10, burnin=10)
    with pytest.raises(MethodIncompatibility, match="collinear"):
        sp.stochvol(
            d["y"].to_numpy(), covariates=np.ones((200, 1)), draws=10, burnin=10
        )


# --------------------------------------------------------------------------
# C5  sp.conjugate_mvreg
# --------------------------------------------------------------------------


def _mv_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 40
    df = pd.DataFrame({"x": rng.normal(size=n)})
    df["y1"] = 1 + df["x"] + rng.normal(size=n)
    df["y2"] = -df["x"] + 0.5 * df["y1"] + rng.normal(size=n)
    return df


def test_conjugate_mvreg_marginal_likelihood_chib_identity():
    # log p(Y) = log p(Y | B, S) + log p(B, S) - log p(B, S | Y) at any
    # (B, S), with scipy's matrix-normal and inverse-Wishart densities
    df = _mv_df()
    fit = sp.conjugate_mvreg(
        "y1 + y2 ~ x",
        df,
        prior_var=[10, 5],
        prior_df=5,
        prior_scale=[[2, 0.3], [0.3, 1]],
    )
    n = len(df)
    X = np.column_stack([np.ones(n), df["x"]])
    Y = df[["y1", "y2"]].to_numpy()
    p, q = fit.prior, fit.posterior
    for B, S in (
        (np.array([[0.5, 0.1], [0.8, -0.4]]), np.array([[1.2, 0.2], [0.2, 0.9]])),
        (np.zeros((2, 2)), np.eye(2)),
    ):
        ll = stats.matrix_normal(mean=X @ B, rowcov=np.eye(n), colcov=S).logpdf(Y)
        lp = stats.matrix_normal(mean=p["B0"], rowcov=p["V0"], colcov=S).logpdf(B)
        lp += stats.invwishart(df=p["nu0"], scale=p["Psi0"]).logpdf(S)
        lq = stats.matrix_normal(mean=q["Bn"], rowcov=q["Vn"], colcov=S).logpdf(B)
        lq += stats.invwishart(df=q["nun"], scale=q["Psin"]).logpdf(S)
        assert ll + lp - lq == pytest.approx(fit.log_marginal_likelihood, abs=1e-9)


def test_conjugate_mvreg_moments_match_posterior_draws():
    df = _mv_df()
    fit = sp.conjugate_mvreg(
        "y1 + y2 ~ x", df, prior_var=10, prior_df=5, prior_scale=1.0
    )
    d = fit.sample(40000, seed=3)
    coef = d[fit.table.index]
    # Monte Carlo: means within 4 MC standard errors, sds within 3%
    assert np.all(
        np.abs(coef.mean() - fit.table["mean"]) < 4 * fit.table["sd"] / np.sqrt(len(d))
    )
    np.testing.assert_allclose(coef.std(), fit.table["sd"], rtol=0.03)
    np.testing.assert_allclose(
        d["Sigma[y1,y1]"].mean(), fit.sigma.loc["y1", "y1"], rtol=0.02
    )
    np.testing.assert_allclose(
        d["Sigma[y2,y1]"].std(), fit.sigma_sd.loc["y2", "y1"], rtol=0.05
    )
    # interval = matrix-t marginal quantiles
    lo = np.quantile(coef, 0.025, axis=0)
    np.testing.assert_allclose(lo, fit.table["lower"], atol=0.02)


def test_conjugate_mvreg_refusals():
    df = _mv_df()
    with pytest.raises(MethodIncompatibility, match="two outcomes"):
        sp.conjugate_mvreg("y1 ~ x", df)
    with pytest.raises(MethodIncompatibility, match="positive definite"):
        sp.conjugate_mvreg("y1 + y2 ~ x", df, prior_var=-1.0)


# --------------------------------------------------------------------------
# C6  sp.dirichlet_multinomial / sp.dirichlet_mle
# --------------------------------------------------------------------------


def _compositions() -> np.ndarray:
    x = np.random.default_rng(3).dirichlet([2.0, 3.0, 5.0], size=40).round(6)
    return x / x.sum(axis=1, keepdims=True)


def test_dirichlet_mle_matches_sirt():
    # R sirt::dirichlet.mle(x, eps = 0, convcrit = 1e-14, maxit = 10000)
    x = _compositions()
    fit = sp.dirichlet_mle(x)
    np.testing.assert_allclose(
        fit.alpha, [1.87032691262430, 2.92132114779613, 4.53725329403303], rtol=1e-9
    )
    assert fit.precision == pytest.approx(9.32890135445345, rel=1e-9)
    # loglik is the sum of Dirichlet log densities
    assert fit.loglik == pytest.approx(
        stats.dirichlet(fit.alpha.to_numpy()).logpdf(x.T).sum(), rel=1e-12
    )
    # same call with weights = (1:40) %% 3 + 1
    w = np.arange(1, 41) % 3 + 1.0
    fw = sp.dirichlet_mle(x, weights=w)
    np.testing.assert_allclose(
        fw.alpha, [1.9505244508876, 2.8753582712941, 4.4234524838394], rtol=1e-9
    )


def test_dirichlet_mle_refuses_zero_share():
    x = _compositions()
    x[0, 0] = 0.0
    with pytest.raises(MethodIncompatibility, match="positive"):
        sp.dirichlet_mle(x)


def test_dirichlet_multinomial_closed_form():
    fit = sp.dirichlet_multinomial([2, 2, 1], prior=[1.5, 1.0, 2.5])
    post = np.array([3.5, 3.0, 3.5])
    np.testing.assert_allclose(fit.alpha_post, post)
    beta = stats.beta(post, post.sum() - post)
    np.testing.assert_allclose(fit.table["mean"], beta.mean(), rtol=1e-12)
    np.testing.assert_allclose(fit.table["sd"], beta.std(), rtol=1e-12)
    np.testing.assert_allclose(fit.table["upper"], beta.ppf(0.975), rtol=1e-12)
    # predictive = Dirichlet-multinomial pmf (scipy >= 1.11)
    ref = stats.dirichlet_multinomial(post, 5).pmf([2, 0, 3])
    assert fit.predictive([2, 0, 3]) == pytest.approx(ref, rel=1e-12)
    # log marginal likelihood of the sequence: the predictive of the data
    # under the prior, less the multinomial coefficient log(5! / (2! 2! 1!))
    prior_fit = sp.dirichlet_multinomial([0, 0, 0], prior=[1.5, 1.0, 2.5])
    lp = prior_fit.predictive([2, 2, 1], log=True) - np.log(30.0)
    assert fit.log_marginal_likelihood == pytest.approx(lp, rel=1e-12)


def test_dirichlet_multinomial_refusals():
    with pytest.raises(MethodIncompatibility, match="whole numbers"):
        sp.dirichlet_multinomial([1.5, 2])
    with pytest.raises(MethodIncompatibility, match="positive"):
        sp.dirichlet_multinomial([1, 2], prior=0.0)


# --------------------------------------------------------------------------
# C2  sp.bvar(prior='conjugate' | 'normal-wishart')
# --------------------------------------------------------------------------


def _var_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    T = 120
    y1 = np.zeros(T)
    y2 = np.zeros(T)
    for t in range(1, T):
        y1[t] = 0.5 * y1[t - 1] + 0.2 * y2[t - 1] + rng.normal()
        y2[t] = 0.3 * y2[t - 1] + 0.1 * y1[t - 1] + rng.normal()
    return pd.DataFrame({"gdp": y1, "inflation": y2})


def test_bvar_conjugate_is_the_mniw_posterior():
    df = _var_df()
    fit = sp.bvar(
        df,
        lags=1,
        prior="conjugate",
        prior_mean=0.0,
        coef_prior_var=[10.0, 10.0, 100.0],
        sigma_df=5,
        sigma_scale=0.5,
    )
    lagged = pd.DataFrame(
        {
            "y1": df["gdp"].iloc[1:].to_numpy(),
            "y2": df["inflation"].iloc[1:].to_numpy(),
            "l_gdp": df["gdp"].iloc[:-1].to_numpy(),
            "l_inf": df["inflation"].iloc[:-1].to_numpy(),
        }
    )
    # conjugate_mvreg puts the intercept first, bvar last
    ref = sp.conjugate_mvreg(
        "y1 + y2 ~ l_gdp + l_inf",
        lagged,
        prior_var=[100.0, 10.0, 10.0],
        prior_df=5,
        prior_scale=0.5,
    )
    order = [1, 2, 0]
    np.testing.assert_allclose(fit.coef, ref.params.to_numpy()[order], rtol=1e-10)
    sd = ref.table["sd"].to_numpy().reshape(2, 3).T[order]
    np.testing.assert_allclose(fit.coef_sd, sd, rtol=1e-10)
    np.testing.assert_allclose(fit.sigma, ref.sigma.to_numpy(), rtol=1e-10)
    assert fit.log_marginal_likelihood == pytest.approx(
        ref.log_marginal_likelihood, rel=1e-12
    )
    lo, hi = fit.credible_interval(0.95)
    np.testing.assert_allclose(
        lo[:, 0], ref.table["lower"].to_numpy()[order], rtol=1e-10
    )


def test_bvar_normal_wishart_against_bvartools():
    # R bvartools on the same data:
    #   gen_var(ts(d), p = 1, deterministic = "const", iterations = 1e5,
    #           burnin = 5000)
    #   add_priors(coef = list(v_i = 1/100, v_i_det = 1/100, const = 0),
    #              sigma = list(df = 2, scale = 0.1), coint_var = FALSE)
    #   posterior means (mcse): A = [0.56215634621 (2.4e-4), 0.17108683694
    #   (2.7e-4); 0.07445593777 (2.6e-4), 0.27954199855 (2.9e-4)],
    #   C = (-0.10293100350 (2.8e-4), 0.10552774267 (3.1e-4)),
    #   Sigma = [0.92486556131 (4.0e-4), 0.12368468138 (3.0e-4);
    #            ., 1.07624072142 (4.6e-4)]
    df = _var_df()
    fit = sp.bvar(
        df,
        lags=1,
        prior="normal-wishart",
        prior_mean=0.0,
        coef_prior_var=100.0,
        sigma_df=2,
        sigma_scale=0.1,
        draws=40000,
        burnin=1000,
        seed=3,
    )
    r_coef = np.array(
        [
            [0.56215634621, 0.07445593777],
            [0.17108683694, 0.27954199855],
            [-0.10293100350, 0.10552774267],
        ]
    )
    r_mcse = np.array([[2.4e-4, 2.6e-4], [2.7e-4, 2.9e-4], [2.8e-4, 3.1e-4]])
    ours_mcse = fit.coef_sd / np.sqrt(40000)  # independent draws (ess ~ n)
    tol = 4 * np.sqrt(r_mcse**2 + ours_mcse**2)
    assert np.all(np.abs(fit.coef - r_coef) < tol)
    r_sig = np.array([[0.92486556131, 0.12368468138], [0.12368468138, 1.07624072142]])
    assert np.all(np.abs(fit.sigma - r_sig) < 4 * np.sqrt(2) * 4.6e-4)
    lo, hi = fit.credible_interval(0.9)
    assert np.all(lo < fit.coef) and np.all(fit.coef < hi)


def test_bvar_normal_wishart_joint_distribution():
    # Successive-conditional simulator (Geweke 2004) with the design held
    # fixed: draw Y given (B, Sigma), then one Gibbs sweep given Y. The
    # stationary marginal of (B, Sigma) is the prior.
    from statspai.timeseries._bvar_priors import independent_nw_gibbs

    rng = np.random.default_rng(8)
    n, K = 8, 2
    X = np.column_stack([rng.normal(size=n), np.ones(n)])
    b0 = np.array([[0.3, 0.0], [0.0, -0.2]])
    v0 = np.full((2, K), 0.5)
    nu0, S0 = 7.0, np.array([[1.0, 0.3], [0.3, 2.0]])
    B = b0 + np.sqrt(v0) * rng.normal(size=(2, K))
    Sigma = stats.invwishart(df=nu0, scale=S0).rvs(random_state=1)
    it = 30000
    Bs = np.empty((it, 2, K))
    Ss = np.empty((it, K, K))
    for s in range(it):
        Y = X @ B + rng.normal(size=(n, K)) @ np.linalg.cholesky(Sigma).T
        out = independent_nw_gibbs(Y, X, b0, v0, nu0, S0, 1, 0, rng, start_sigma=Sigma)
        B, Sigma = out["coef"][0], out["sigma"][0]
        Bs[s], Ss[s] = B, Sigma
    batches = Bs.reshape(30, -1, 2, K).mean(axis=1)
    se = batches.std(axis=0, ddof=1) / np.sqrt(30)
    assert np.all(np.abs(Bs.mean(axis=0) - b0) < 4.5 * se)
    np.testing.assert_allclose(Bs.var(axis=0), v0, rtol=0.12)
    # E(Sigma) = S0 / (nu0 - K - 1)
    np.testing.assert_allclose(Ss.mean(axis=0), S0 / (nu0 - K - 1), rtol=0.1, atol=0.03)


def test_bvar_prior_option_refusals_and_minnesota_unchanged():
    df = _var_df()
    with pytest.raises(MethodIncompatibility, match="normal-Wishart"):
        sp.bvar(df, lags=1, coef_prior_var=10.0)
    with pytest.raises(MethodIncompatibility, match="prior must be"):
        sp.bvar(df, lags=1, prior="flat")
    with pytest.raises(MethodIncompatibility, match="shared by every equation"):
        sp.bvar(df, lags=1, prior="conjugate", coef_prior_var=np.ones((3, 2)))
    # the default path still reports Minnesota results
    fit = sp.bvar(df, lags=1)
    assert fit.prior == "minnesota" and fit.coef_draws is None


def test_stochvol_covariates_continuation_is_exact():
    # a fit of m draws continued by m' equals one fit of m + m' draws
    rng = np.random.default_rng(1)
    n = 150
    x = rng.normal(size=n)
    d = pd.DataFrame({"y": 0.5 * x + 0.3 * rng.normal(size=n), "x": x})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = sp.stochvol("y", data=d, covariates=["x"], draws=60, burnin=50, seed=4)
        b = sp.stochvol("y", data=d, covariates=["x"], draws=60, continue_from=a)
        c = sp.stochvol("y", data=d, covariates=["x"], draws=120, burnin=50, seed=4)
    np.testing.assert_array_equal(b.draws.to_numpy(), c.draws.to_numpy())
