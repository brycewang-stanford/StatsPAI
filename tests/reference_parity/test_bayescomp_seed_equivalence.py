"""Seed-replicated equivalence of Bayesian models that no package ships with
the same posterior written once more (parity round 2 of 2026-12-20, line
seed3). Evidence grade T3: equivalence, not parity, no digit is pinned.

* ``sp.bayes_iv``, ``sp.bayes_hte_iv``, ``sp.bayes_did``,
  ``sp.bayes_fuzzy_rd``, ``sp.bayes_mte``, ``sp.bayes_arima`` and
  ``sp.bayes_nhlogit``: the documented likelihood and priors in Stan. The
  reference is the general-purpose sampler: the study checks that our sampler
  draws from the posterior our documentation states, not that a published
  package fits the same model.
* ``sp.ppc`` and ``sp.kfold``: the packaged ``rstanarm::posterior_predict``
  and ``rstanarm::kfold`` under their default priors, which are ours too.

Protocol (``_fixtures/_generate_bayescomp_py.py``, written before either side
was run): 20 runs per side, seeds 1000 + 100000 k; posterior means within 0.1
posterior standard deviations and posterior standard deviations within 5
percent, every parameter, by two one-sided tests at 5 percent with Welch
degrees of freedom; predictive p-values within 0.01; log predictive densities
of held-out folds within 0.05 nats and their standard error within 1 percent.

``bayes_nhlogit`` is NOT established by this protocol. It failed the first
study, its sampler was repaired, and the one repetition allowed, on new seeds,
failed as well: the bound on the log sd of ``alpha:c`` is 0.058. Its fixtures
hold the repetition, ``test_nhlogit_study_fails_on_one_sd`` records the
outcome, and the function keeps its entry in the parity ledger.
"""

from __future__ import annotations

import importlib.util
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
DELTA_MEAN = 0.1  # posterior standard deviations
DELTA_LOG_SD = 0.05
DELTA_P = 0.01
DELTA_ELPD = 0.05  # nats
DELTA_LOG_SE = 0.01
K = 20
# case: (StatsPAI runs, reference runs)
RUNS = {
    "iv": ("bayescomp_iv_py.json", "bayescomp_iv_R.json"),
    "iv_prior": ("bayescomp_iv_prior_py.json", "bayescomp_iv_prior_R.json"),
    "hte": ("bayescomp_hte_py.json", "bayescomp_hte_R.json"),
    "did": ("bayescomp_did_py.json", "bayescomp_did_R.json"),
    "did_panel": ("bayescomp_did_panel_py.json", "bayescomp_did_panel_R.json"),
    "fuzzy": ("bayescomp_fuzzy_py.json", "bayescomp_fuzzy_R.json"),
    "fuzzy_prior": ("bayescomp_fuzzy_prior_py.json", "bayescomp_fuzzy_prior_R.json"),
    "mte": ("bayescomp_mte_py.json", "bayescomp_mte_R.json"),
    "mte_joint": ("bayescomp_mte_joint_py.json", "bayescomp_mte_joint_R.json"),
    "mte_latent": ("bayescomp_mte_latent_py.json", "bayescomp_mte_latent_R.json"),
    "mte_normal": ("bayescomp_mte_normal_py.json", "bayescomp_mte_normal_R.json"),
    "arma": ("bayescomp_arma_py.json", "bayescomp_arma_R.json"),
    "arima": ("bayescomp_arima_py.json", "bayescomp_arima_R.json"),
    "ppc": ("bayescomp_ppc_py.json", "bayescomp_ppc_R.json"),
    "kfold": ("bayescomp_kfold_py.json", "bayescomp_kfold_R.json"),
    "nhlogit": ("bayescomp_nhlogit_py.json", "bayescomp_nhlogit_R.json"),
}
#: the reported estimand of every case is among the compared parameters
HEADLINE = {
    "iv": ["late"],
    "iv_prior": ["late"],
    "hte": ["late", "slope_m"],
    "did": ["att"],
    "did_panel": ["att", "tau[4]", "tau[6]", "tau[-1]"],
    "fuzzy": ["late", "itt_D"],
    "fuzzy_prior": ["late", "itt_D"],
    "mte": ["ate", "att", "atu", "mte(0.1)", "mte(0.9)"],
    "mte_joint": ["ate", "att", "atu", "mte(0.1)", "mte(0.9)"],
    "mte_latent": ["ate", "att", "atu", "mte(0.1)", "mte(0.9)"],
    "mte_normal": ["ate", "att", "atu", "mte(0.1)", "mte(0.9)"],
    "arma": ["ar.L1", "ma.L1", "forecast[3]"],
    "arima": ["ar.L1", "ar.L2", "forecast[3]"],
    "ppc": ["p(count:prop_zero)", "p(cont:skew)"],
    "kfold": ["bin:elpd", "cont:elpd"],
    "nhlogit": ["kappa:a", "tau"],
}


def _load_generator():
    path = FIX / "_generate_bayescomp_py.py"
    spec = importlib.util.spec_from_file_location("_bayescomp", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GEN = _load_generator()


def _side(case, which):
    """Run-by-parameter frames of posterior means and sds."""
    name = RUNS[case][0 if which == "py" else 1]
    d = json.loads((FIX / name).read_text(encoding="utf-8"))
    return tuple(
        pd.DataFrame(np.array(d[c], dtype=float), columns=d["names"])
        for c in ("mean", "sd")
    )


def _upper(a, b):
    """Upper 95 percent bound of ``|mean(a) - mean(b)|`` (Welch)."""
    va, vb = a.var(axis=0, ddof=1) / len(a), b.var(axis=0, ddof=1) / len(b)
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    gap = np.abs(a.mean(axis=0) - b.mean(axis=0))
    return gap + stats.t.ppf(0.95, df) * np.sqrt(va + vb)


def _both(case):
    ref_mean, ref_sd = _side(case, "ref")
    our_mean, our_sd = _side(case, "py")
    names = list(ref_mean.columns)
    assert set(names) == set(our_mean.columns) and set(HEADLINE[case]) <= set(names)
    assert len(ref_mean) == len(our_mean) == K
    return our_mean[names], our_sd[names], ref_mean, ref_sd


@pytest.mark.parametrize(
    "case", [c for c in RUNS if c not in ("ppc", "kfold", "nhlogit")]
)
def test_posterior_means_and_sds_are_equivalent(case):
    our_mean, our_sd, ref_mean, ref_sd = _both(case)
    upper = _upper(our_mean, ref_mean) / ref_sd.mean()
    assert upper.max() < DELTA_MEAN, upper.round(4).to_dict()
    upper_sd = _upper(np.log(our_sd), np.log(ref_sd))
    assert upper_sd.max() < DELTA_LOG_SD, upper_sd.round(4).to_dict()


def test_nhlogit_study_fails_on_one_sd():
    """A failed study, kept as it came out: the means of all seven parameters
    and the sds of six are inside the margins, the sd of ``alpha:c`` is not
    (gap 0.029 with a standard error of 0.017). No equivalence is claimed."""
    our_mean, our_sd, ref_mean, ref_sd = _both("nhlogit")
    upper = _upper(our_mean, ref_mean) / ref_sd.mean()
    assert len(upper) == 7 and upper.max() < DELTA_MEAN, upper.round(4).to_dict()
    upper_sd = _upper(np.log(our_sd), np.log(ref_sd))
    assert list(upper_sd.index[upper_sd >= DELTA_LOG_SD]) == ["alpha:c"]


def test_predictive_p_values_are_equivalent_to_rstanarm():
    our_mean, our_sd, ref_mean, ref_sd = _both("ppc")
    p = [c for c in ref_mean if c.startswith("p(")]
    rep = [c for c in ref_mean if c not in p]
    assert len(p) == len(rep) == 7
    upper = _upper(our_mean[p], ref_mean[p])
    assert upper.max() < DELTA_P, upper.round(4).to_dict()
    upper = _upper(our_mean[rep], ref_mean[rep]) / ref_sd[rep].mean()
    assert upper.max() < DELTA_MEAN, upper.round(4).to_dict()
    upper = _upper(np.log(our_sd[rep]), np.log(ref_sd[rep]))
    assert upper.max() < DELTA_LOG_SD, upper.round(4).to_dict()


def test_kfold_log_predictive_density_is_equivalent_to_rstanarm():
    our, _, ref, _ = _both("kfold")
    se = ["bin:se", "cont:se"]
    upper = _upper(our.drop(columns=se), ref.drop(columns=se))
    assert len(upper) == 12 and upper.max() < DELTA_ELPD, upper.round(4).to_dict()
    upper = _upper(np.log(our[se]), np.log(ref[se]))
    assert upper.max() < DELTA_LOG_SE, upper.round(4).to_dict()


# --------------------------------------------------------------------- #
#  Exact values, no sampler on the other side
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("side", ["py", "ref"])
def test_never_treated_cohort_keeps_its_prior(side):
    """``treat * post`` is zero for that cohort, so its effect has the prior
    N(0.2, 0.6^2)."""
    mean, sd = _side("did_panel", side)
    a = mean["tau[-1]"]
    half = stats.t.ppf(0.95, K - 1) * a.std(ddof=1) / np.sqrt(K)
    assert abs(a.mean() - 0.2) + half < DELTA_MEAN * 0.6
    b = np.log(sd["tau[-1]"] / 0.6)
    half = stats.t.ppf(0.95, K - 1) * b.std(ddof=1) / np.sqrt(K)
    assert abs(b.mean()) + half < DELTA_LOG_SD


def _exact_logit_elpd():
    """Held-out log predictive density of the logit folds by quadrature, with
    rstanarm's default priors: N(0, 2.5^2) on the intercept at the training
    means, N(0, (2.5 / sd(x))^2) on the slopes."""
    d = GEN.load("outcomes")
    X, y = d[["x", "g"]].to_numpy(float), d["bin"].to_numpy(float)
    fold = d["fold"].to_numpy()
    out = {}
    for f in range(1, 6):
        tr = fold != f
        centre, scale = X[tr].mean(axis=0), X[tr].std(axis=0, ddof=1)
        W = (X - centre) / scale
        a, b1, b2 = np.meshgrid(
            np.linspace(-2.2, 1.6, 61),
            np.linspace(-0.6, 4.2, 71),
            np.linspace(-1.9, 1.9, 61),
            indexing="ij",
        )
        eta = np.stack([a.ravel(), b1.ravel(), b2.ravel()], axis=1) @ np.vstack(
            [np.ones(len(d)), W.T]
        )
        ll = y * eta - np.logaddexp(0.0, eta)
        prior = -0.5 * (a**2 + b1**2 + b2**2).ravel() / 2.5**2
        logp = ll[:, tr].sum(axis=1) + prior
        w = np.exp(logp - logp.max())
        edge = np.zeros(a.shape, dtype=bool)
        for ax in range(3):
            for end in (0, -1):
                edge[(slice(None),) * ax + (end,)] = True
        assert w[edge.ravel()].max() < 1e-5  # the grid holds the posterior
        out[f"bin:fold{f}"] = np.log(w @ np.exp(ll[:, ~tr]) / w.sum()).sum()
    out["bin:elpd"] = sum(out.values())
    return pd.Series(out)


@pytest.mark.parametrize("side", ["py", "ref"])
def test_kfold_of_the_logit_is_equivalent_to_the_exact_density(side):
    exact = _exact_logit_elpd()
    got = _side("kfold", side)[0][list(exact.index)]
    half = stats.t.ppf(0.95, K - 1) * got.std(ddof=1) / np.sqrt(K)
    upper = (got.mean() - exact).abs() + half
    assert upper.max() < DELTA_ELPD, upper.round(4).to_dict()


# --------------------------------------------------------------------- #
#  One live run per case against the frozen reference
# --------------------------------------------------------------------- #

#: a shorter run than in the study, and the smallest effective sample size
#: that its Monte Carlo bound assumes
LIVE = {
    "arma": (dict(draws=6000, burnin=1000), 150),
    "arima": (dict(draws=6000, burnin=1000), 150),
    "nhlogit": (dict(draws=1500, burnin=500), 150),
    "ppc": (dict(draws=2000, burnin=300), 400),
}


@pytest.mark.parametrize("case", list(RUNS))
def test_live_run_against_the_frozen_reference(case):
    """Any platform: the bound is 4.5 Monte Carlo standard errors of one
    run."""
    if case == "kfold":
        _live_kfold()
        return
    if case in GEN.NEEDS_PYMC:
        pytest.importorskip("pymc")
        pytest.importorskip("arviz")
        short, ess = dict(draws=1000, tune=1000), 80
    else:
        short, ess = LIVE[case]
    fit, summary = GEN.CASES[case]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # short chains
        got = summary(fit(77, **short))
    ref_mean, ref_sd = _side(case, "ref")
    for name in ref_mean:
        p = ref_mean[name].mean()
        sd = np.sqrt(p * (1 - p)) if name.startswith("p(") else ref_sd[name].mean()
        gap = abs(got[name][0] - p)
        assert gap < 4.5 * sd / np.sqrt(ess) + 1e-3, (name, gap / sd)


def _live_kfold():
    d = GEN.load("outcomes")
    fit = sp.bayes_regress(
        "bin ~ x + g", d, model="logit", draws=4000, burnin=300, seed=77
    )
    res = sp.kfold(fit, folds=d["fold"].to_numpy())
    ref = _side("kfold", "ref")[0]
    got = res.pointwise.groupby("fold")["elpd"].sum()
    # runs of 16,000 draws have an sd of at most 0.023 in the study, so one
    # run of 4,000 has 0.046: 4.5 of them
    for f in range(5):
        assert abs(got[f] - ref[f"bin:fold{f + 1}"].mean()) < 0.21
