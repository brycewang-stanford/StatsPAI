"""Closed-form Bayesian functions against Stata (their other reference is R).

Generators: ``_fixtures/_generate_side_s2_bayesclosed_Stata.do`` (exact numbers
from Stata's densities and inverse distribution functions, and Bayes factors)
and ``_generate_side_s2_bayesclosedmc_Stata.do`` (bayesmh with the same prior
and likelihood, twenty seeds).

An exact posterior is held in two ways. Bayes' rule: prior times likelihood,
by Stata's densities, over our posterior density has to be the same number,
our marginal likelihood, at every parameter value. And the sampler: the
twenty bayesmh runs have to place the posterior mean within 0.1 posterior
standard deviations of ours and the sd within 5 percent, by a one-sided 95
percent bound (protocol of ``test_bayescomp_seed_equivalence.py``; our side
has no Monte Carlo error).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"


def read(name):
    return pd.read_csv(
        FIX / name, index_col="key", skipinitialspace=True, na_values=["."]
    )["value"].astype(float)


S = read("side_s2_bayesclosed_Stata.csv")
MC = read("side_s2_bayesclosedmc_Stata.csv")
D = pd.read_csv(FIX / "bayes1_data.csv")
Q = (0.025, 0.5, 0.975)


def quantiles(key):
    return [S[f"{key}q{q}".replace("0.", ".")] for q in Q]


def close(a, b, rtol=1e-10):
    np.testing.assert_allclose(np.asarray(a, float), np.asarray(b, float), rtol=rtol)


def sampler_agrees(case, mean, sd):
    k = len(mean)
    runs = np.array(
        [
            [[MC[f"mh_{case}_{r}[{i};{j}]"] for j in (1, 2)] for i in range(1, k + 1)]
            for r in range(1, 21)
        ]
    )
    t = stats.t.ppf(0.95, 19) / np.sqrt(20)
    m, s = runs[:, :, 0], np.log(runs[:, :, 1])
    mean, sd = np.asarray(mean, float), np.asarray(sd, float)
    gap = (np.abs(m.mean(0) - mean) + t * m.std(0, ddof=1)) / sd
    assert gap.max() < 0.1, gap.round(3)
    gap = np.abs(s.mean(0) - np.log(sd)) + t * s.std(0, ddof=1)
    assert gap.max() < 0.05, gap.round(3)


# ------------------------------------------------------------ bayes_conjugate
ONE = {
    "binomial": dict(y="succ", trials="trials", prior=(2, 3)),
    "poisson": dict(y="count", exposure="exposure", prior=(2, 0.7)),
    "exponential": dict(y="duration", prior=(3, 2)),
}


@pytest.mark.parametrize("model", ONE)
def test_bayes_conjugate_one_parameter(model):
    fit = sp.bayes_conjugate(data=D, model=model, **ONE[model])
    a, b = fit.posterior_parameters.iloc[0]
    post = stats.beta(a, b) if model == "binomial" else stats.gamma(a, scale=1 / b)
    joint = S[S.index.str.startswith(f"{model}.lnjoint_")]
    assert len(joint) == 3
    for k, v in joint.items():
        lml = v - post.logpdf(float(k.split("_")[1]))
        close(fit.log_marginal_likelihood, lml)
    close(fit.table[["lower", "median", "upper"]].iloc[0], quantiles(f"{model}."))
    sampler_agrees(model, fit.table["mean"], fit.table["sd"])


def test_bayes_conjugate_normal():
    fit = sp.bayes_conjugate("y", D, model="normal", prior=(0.5, 4, 3, 2))
    m, n0, a, b = fit.posterior_parameters.iloc[0]
    for k, v in S[S.index.str.startswith("normal.lnjoint_")].items():
        mu, var = map(float, k.split("_")[1:])
        post = stats.invgamma(a, scale=b).logpdf(var)
        post += stats.norm(m, np.sqrt(var / n0)).logpdf(mu)
        close(fit.log_marginal_likelihood, v - post)
    t = fit.table[["lower", "median", "upper"]]
    close(t.iloc[0], quantiles("normal.mean_"))
    close(t.iloc[1], quantiles("normal.var_"))
    sampler_agrees("normal", fit.table["mean"], fit.table["sd"])


# ------------------------------------------------------ dirichlet_multinomial
def test_dirichlet_multinomial():
    """Beta limits and the marginal likelihood from Stata's invibeta() and
    lngamma(). bayesmh has no multinomial likelihood to sample."""
    fit = sp.dirichlet_multinomial([12, 5, 20, 3], prior=[1, 2, 0.5, 1.5])
    ref = [
        [S[f"dirichlet.q{q}_{k}".replace("0.", ".")] for q in Q] for k in range(1, 5)
    ]
    close(fit.table[["lower", "median", "upper"]], ref)
    close(fit.log_marginal_likelihood, S["dirichlet.lnml"])


# ------------------------------------------------------------ conjugate_mvreg
def test_conjugate_mvreg():
    fit = sp.conjugate_mvreg(
        "y + x1 ~ x2", D, prior_var=4.0, prior_df=5, prior_scale=2.0
    )
    post = fit.posterior
    at = [
        ([1, -0.1, 0.1, 0.5], [[1.2, 0.1], [0.1, 0.6]]),
        ([1.3, 0.2, 0, 0.4], [[0.9, -0.2], [-0.2, 0.8]]),
    ]
    Bn, Vn, Pn, nu = (np.asarray(post[k]) for k in ("Bn", "Vn", "Psin", "nun"))
    for g, (b, sig) in enumerate(at, 1):
        dens = stats.invwishart(float(nu), Pn).logpdf(sig)
        dens += stats.multivariate_normal(Bn.T.ravel(), np.kron(sig, Vn)).logpdf(b)
        close(fit.log_marginal_likelihood, S[f"mvreg.lnjoint_{g}"] - dens)
    upper = [(0, 0), (0, 1), (1, 1)]  # bayesmh lists S_1_1, S_2_1, S_2_2
    mean = [*fit.table["mean"], *(np.asarray(fit.sigma)[i] for i in upper)]
    sd = [*fit.table["sd"], *(np.asarray(fit.sigma_sd)[i] for i in upper)]
    sampler_agrees("mvreg", mean, sd)


# ---------------------------------------------------------- bayes_changepoint
@pytest.mark.parametrize("model", ["poisson", "binomial"])
def test_bayes_changepoint(model):
    """bayesmh with the break as a parameter: a uniform on (1, 60) whose
    ceiling is the first period of the new regime."""
    d = pd.read_csv(FIX / "side_s2_changepoint.csv")
    y, prior = ("events", (2, 1)) if model == "poisson" else ("hit", (1, 1))
    fit = sp.bayes_changepoint(y, d, model=model, prior=prior, time="t")
    p = np.asarray(fit.probabilities(), float).ravel()
    t = d["t"].to_numpy()
    assert p.sum() == pytest.approx(1.0) and len(p) == len(t)
    m = p @ t
    mean = [*fit.params, m]
    sd = [*fit.std_errors, np.sqrt(p @ (t - m) ** 2)]
    sampler_agrees(f"cp_{model}", mean, sd)


# --------------------------------------------------------------- bayes_factor
def test_bayes_factor():
    """Stata's three log marginal likelihoods handed to bayes_factor: its Bayes
    factors and model probabilities; and the end-to-end values."""
    lml = [S[f"bf.lml_{j}"] for j in (1, 2, 3)]
    out = sp.bayes_factor(*lml)
    close(out.table["log_bf"][1:], [S["bf.logbf[2;3]"], S["bf.logbf[3;3]"]])
    close(
        np.exp(out.table["log_bf"][1:]),
        [S["bf.bayesfactor[2;3]"], S["bf.bayesfactor[3;3]"]],
    )
    close(out.table["post_prob"], [S[f"bf.equal[{j};3]"] for j in (1, 2, 3)])
    out = sp.bayes_factor(*lml, prior_probs=[0.2, 0.5, 0.3])
    close(out.table["post_prob"], [S[f"bf.unequal[{j};3]"] for j in (1, 2, 3)])
    fits = [
        sp.bayes_regress(
            f"y ~ {x}",
            D,
            model="normal",
            prior="vague",
            prior_mean=0.0,
            prior_var=25.0,
            sigma2_prior=(8, 6),  # IG(4, 3)
            draws=200,
            burnin=50,
            seed=1,
        )
        for x in ("x1", "x1 + x2", "x2")
    ]
    ours = sp.bayes_factor(*fits, method="chib").table["log_marglik"]
    # Stata's is the Laplace-Metropolis approximation with sigma2 itself as a
    # parameter: its skewness leaves 0.14 to 0.19 to the exact value
    gap = np.array(lml) - ours.to_numpy()
    assert (0.10 < gap).all() and (gap < 0.25).all(), gap
