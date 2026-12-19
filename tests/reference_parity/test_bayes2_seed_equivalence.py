"""Seed-replicated equivalence of six samplers and a particle filter with
``bayesm``, Stata ``bayesmh`` and ``pomp`` (parity round 2026-12-20, package
bayes2). Evidence grade T3.

A Markov chain sampler is random, so two implementations cannot agree
digit for digit. What can be tested is that both sample the same
posterior: on fixed, committed data each side runs K = 20 chains from
seeds 1e5 apart, and the chain-level posterior means (and posterior
standard deviations) of every parameter are compared across the two sets
of seeds.

* ``sp.bayes_sur``: ``bayesm::rsurGibbs`` (bayes_choice_iv.csv)
* ``sp.bayes_ivreg``: ``bayesm::rivGibbs`` (bayes_choice_iv.csv)
* ``sp.bayes_mixed``: ``bayesm::rhierLinearModel`` (bayes_choice_groups.csv)
* ``sp.bayes_mvprobit``: ``bayesm::rmvpGibbs`` (bayes2_seedmc2_data.csv)
* ``sp.bayes_custom``: Stata ``bayesmh, likelihood(logit)``
  (bayes2_seedmc_data.csv)
* ``sp.bayes_nl``: Stata ``bayesmh y = (...)`` with normal errors
  (bayes2_seedmc_data.csv)

Every pair has the same model and the same priors.

Equivalence margins, fixed before any seed fixture was generated (one
exploratory chain per bayesm model had been run for timing):

* posterior means: ``|mean_sp - mean_ref| < 0.1`` posterior standard
  deviations;
* posterior standard deviations: ``|log(sd_sp / sd_ref)| < 0.1``.

The particle filter (``sp.smc_filter`` against ``pomp::pfilter``, both
bootstrap filters with 200 particles resampled systematically every
period, 600 runs each) is compared on its log-likelihood estimates, with
margins fixed before either side was run: means within 0.25 of the
run-to-run standard deviation, log ratio of the two standard deviations
below 0.2.

Each is established by two one-sided tests at 5 percent with Welch
degrees of freedom (the chains of one side are independent replicates).
This is equivalence, not parity: the engines are independent
implementations and no digit is pinned.

Fixtures: ``_fixtures/_generate_bayes2_seedmc_{py.py,R.R,Stata.do}`` and
``_generate_bayes2_seedmc_data.py``. The live part of each test runs one
shorter chain of the function and requires its posterior means to lie
within four of its own Monte Carlo standard errors plus the margin of the
reference's seed average.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
PY = json.loads((FIX / "bayes2_seedmc_py.json").read_text(encoding="utf-8"))
R = json.loads((FIX / "bayes2_seedmc_R.json").read_text(encoding="utf-8"))
PY2 = json.loads((FIX / "bayes2_seedmc2_py.json").read_text(encoding="utf-8"))
R2 = json.loads((FIX / "bayes2_seedmc2_R.json").read_text(encoding="utf-8"))
PY["mvp"], R["mvp"] = PY2["mvp"], R2["mvp"]
STATA = pd.read_csv(FIX / "bayes2_seedmc_Stata.csv")
DELTA_MEAN = 0.1  # posterior standard deviations
DELTA_LOG_SD = 0.1
K = 20

pytestmark = pytest.mark.filterwarnings(
    "ignore::statspai.exceptions.AssumptionWarning",
    "ignore::statspai.exceptions.ConvergenceWarning",
)

# Stata's names for the parameters of each model, in our order
STATA_NAMES = {
    "custom": {"_cons": "_cons", "x1": "x1", "x2": "x2"},
    "nl": {"a": "a", "b": "b", "g": "g", "sigma2": "sigma2"},
}


def _reference(case):
    """Seed-by-parameter matrices of posterior means and sds, and names."""
    if case in STATA_NAMES:
        s = STATA[STATA["case"] == case]
        names = list(STATA_NAMES[case])
        wide = {
            c: s.pivot(index="seed", columns="name", values=c)[
                [STATA_NAMES[case][n] for n in names]
            ].to_numpy()
            for c in ("mean", "sd")
        }
        return names, wide["mean"], wide["sd"]
    ref = R[case]
    return ref["names"], np.asarray(ref["mean"]), np.asarray(ref["sd"])


def _ours(case, names):
    cols = [PY[case]["names"].index(n) for n in names]
    return (
        np.asarray(PY[case]["mean"])[:, cols],
        np.asarray(PY[case]["sd"])[:, cols],
    )


def _tost_upper(a, b):
    """Upper 95 percent bound of ``|mean(a) - mean(b)|`` (Welch)."""
    va, vb = a.var(axis=0, ddof=1) / len(a), b.var(axis=0, ddof=1) / len(b)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    return np.abs(a.mean(axis=0) - b.mean(axis=0)) + stats.t.ppf(0.95, df) * se


@pytest.mark.parametrize("case", ["sur", "iv", "hlm", "mvp", "custom", "nl"])
def test_posterior_means_and_sds_are_equivalent(case):
    names, ref_mean, ref_sd = _reference(case)
    our_mean, our_sd = _ours(case, names)
    assert ref_mean.shape == our_mean.shape == (K, len(names))
    post_sd = ref_sd.mean(axis=0)
    upper = _tost_upper(our_mean, ref_mean) / post_sd
    assert upper.max() < DELTA_MEAN, dict(zip(names, upper.round(4)))
    upper_sd = _tost_upper(np.log(our_sd), np.log(ref_sd))
    assert upper_sd.max() < DELTA_LOG_SD, dict(zip(names, upper_sd.round(4)))


def _live(case, fit):
    names, ref_mean, ref_sd = _reference(case)
    t = fit.table.loc[names]
    bound = 4 * t["mcse"].to_numpy() + DELTA_MEAN * ref_sd.mean(axis=0)
    gap = np.abs(t["mean"].to_numpy() - ref_mean.mean(axis=0))
    assert np.all(gap < bound), dict(zip(names, (gap / bound).round(3)))


def _read(name):
    return pd.read_csv(FIX / name)


def test_bayes_sur_live_chain_against_rsurgibbs():
    # bayesm's default prior of the covariance: InvWishart(m + 3, (m + 3) I)
    fit = sp.bayes_sur(
        ["y ~ w + z1", "d ~ w + z2"],
        _read("bayes_choice_iv.csv"),
        prior_var=100.0,
        sigma_prior=(5, 5.0 * np.eye(2)),
        draws=4000,
        burnin=500,
        seed=3,
    )
    _live("sur", fit)


def test_bayes_ivreg_live_chain_against_rivgibbs():
    fit = sp.bayes_ivreg(
        "y ~ w + (d ~ z1 + z2)",
        _read("bayes_choice_iv.csv"),
        prior_var=100.0,
        first_stage_prior_var=100.0,
        sigma_prior=(3, 1.0),
        draws=4000,
        burnin=500,
        seed=3,
    )
    _live("iv", fit)


def test_bayes_mixed_live_chain_against_rhierlinearmodel():
    fit = sp.bayes_mixed(
        "y ~ x",
        _read("bayes_choice_groups.csv"),
        group="g",
        random=["x"],
        unit_regressors=["z"],
        error_variance="group",
        re_prior=(5, 1.0),
        delta_prior=(0, 0.01),
        draws=3000,
        burnin=500,
        seed=3,
    )
    _live("hlm", fit)


def _logit_logpost(theta, d):
    eta = theta[0] + theta[1] * d["x1"].to_numpy() + theta[2] * d["x2"].to_numpy()
    b = d["b"].to_numpy()
    return float(np.sum(b * eta - np.logaddexp(0.0, eta)) - 0.5 * theta @ theta / 100.0)


def test_bayes_custom_live_chain_against_bayesmh():
    fit = sp.bayes_custom(
        _logit_logpost,
        {"_cons": 0.0, "x1": 0.0, "x2": 0.0},
        data=_read("bayes2_seedmc_data.csv"),
        draws=8000,
        burnin=1500,
        seed=3,
    )
    _live("custom", fit)


def test_bayes_nl_live_chain_against_bayesmh():
    fit = sp.bayes_nl(
        "size ~ {a} - {b} * {g}^age",
        _read("bayes2_seedmc_data.csv"),
        priors={
            "a": "normal(0, var=100)",
            "b": "normal(0, var=100)",
            "g": "uniform(0.5, 1)",
            "sigma2": "invgamma(2, 0.05)",
        },
        draws=8000,
        burnin=1500,
        seed=3,
    )
    _live("nl", fit)


def test_bayes_mvprobit_live_chain_against_rmvpgibbs():
    # the default prior is bayesm's: N(0, 100 I), InvWishart(M + 3, (M + 3) I)
    fit = sp.bayes_mvprobit(
        ["y1 ~ x", "y2 ~ x"],
        _read("bayes2_seedmc2_data.csv"),
        draws=4000,
        burnin=500,
        seed=3,
    )
    _live("mvp", fit)


# --------------------------------------------------------------------- #
#  smc_filter against pomp::pfilter
# --------------------------------------------------------------------- #

PF_DELTA_MEAN = 0.25  # run-to-run standard deviations
PF_DELTA_LOG_SD = 0.2
_PHI, _SQ, _SR = 0.8, 0.5, 1.0


def _pf_series():
    return _read("bayes2_seedmc2_data.csv")["obs"].to_numpy()[:100]


def _kalman_loglik(y):
    """Exact log likelihood of the AR(1)-plus-noise model."""
    m, p, ll = 0.0, _SQ**2 / (1 - _PHI**2), 0.0
    for obs in y:
        f = p + _SR**2
        ll += stats.norm.logpdf(obs, m, np.sqrt(f))
        m, p = m + p / f * (obs - m), p - p**2 / f
        m, p = _PHI * m, _PHI**2 * p + _SQ**2
    return ll


def test_smc_filter_likelihood_estimates_equivalent_to_pomp():
    ours = np.asarray(PY2["pf"]["loglik"])
    ref = np.asarray(R2["pf"]["loglik"])
    assert len(ours) == len(ref) == 600
    assert PY2["pf"]["n_particles"] == R2["pf"]["n_particles"] == 200
    sd = ref.std(ddof=1)
    upper = _tost_upper(ours[:, None], ref[:, None])[0] / sd
    assert upper < PF_DELTA_MEAN, upper
    # log of a standard deviation of K normal draws: se 1 / sqrt(2 (K - 1))
    se = np.sqrt(1 / (2 * (len(ours) - 1)) + 1 / (2 * (len(ref) - 1)))
    gap = abs(np.log(ours.std(ddof=1) / sd)) + stats.norm.ppf(0.95) * se
    assert gap < PF_DELTA_LOG_SD, gap
    # Known truth for both: the likelihood estimate is unbiased, so the mean
    # of exp(estimate - exact) is one (four standard errors).
    exact = _kalman_loglik(_pf_series())
    for est in (ours, ref):
        ratio = np.exp(est - exact)
        assert abs(ratio.mean() - 1) < 4 * ratio.std(ddof=1) / np.sqrt(len(est))


def test_smc_filter_live_run_against_pomp():
    y = _pf_series()
    out = sp.smc_filter(
        y,
        init=lambda rng, n: rng.normal(0, _SQ / np.sqrt(1 - _PHI**2), n),
        transition=lambda rng, x, t: _PHI * x + _SQ * rng.normal(size=x.shape),
        log_obs=lambda y_t, x, t: stats.norm.logpdf(y_t, x[:, 0], _SR),
        n_particles=200,
        resampling="systematic",
        ess_threshold=1.0,
        seed=5,
    )
    ref = np.asarray(R2["pf"]["loglik"])
    # one run lies within four run-to-run standard deviations of pomp's mean
    assert abs(out.log_likelihood - ref.mean()) < 4 * ref.std(ddof=1)
