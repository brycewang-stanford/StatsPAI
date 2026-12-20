"""``sp.importance_sampling`` against the integrals it estimates, computed by
R ``cubature::hcubature`` 2.1.4.1 (evidence grade T3).

Importance sampling is a Monte Carlo estimate of posterior integrals. In two
dimensions R computes those integrals to ten digits, so the reference has no
simulation error and seeds are replicated on the StatsPAI side only.

* ``normal``: mean and standard deviation of 60 normal observations, normal
  and half-Cauchy priors (``bayes_quadrature`` in ``bayes2_closed_R.json``,
  the reference of ``sp.bayes_quadrature``). The proposal works on the log
  scale of the standard deviation.
* ``logit``: logistic regression on 25 observations with Cauchy priors, a
  skewed posterior (``importance_seed_R.json``).

**Plan, written before the seeds were run.**

* 40 seeds ``1000 + 100000 k``, all options at their defaults (10,000 draws
  per round, two adaptive rounds).
* Margins: 0.1 posterior standard deviations for the posterior means, the
  medians and both ends of the 95% interval, 5% for the standard deviations,
  0.05 for the log marginal likelihood (5% on a Bayes factor), and 0.1
  posterior standard deviations of the function for one nonlinear
  expectation (``.expect()``), taken conservatively as 0.1 times its
  smallest scale below.
* Two one-sided tests at 5% with ``t(39)``; every quantity has to pass.

The reference is an integral, not a second implementation of importance
sampling. ``test_the_reported_simulation_error_is_the_seed_spread`` checks
the Monte Carlo standard errors the function reports.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

_FIX = Path(__file__).parent / "_fixtures"
FILES = {
    "py": "importance_seed_py.json",
    "normal": "bayes2_closed_R.json",
    "logit": "importance_seed_R.json",
    "data": "bayes2_seedmc_data.csv",
}
RUNS = json.loads((_FIX / FILES["py"]).read_text(encoding="utf-8"))
REF = {
    "normal": json.loads((_FIX / FILES["normal"]).read_text(encoding="utf-8"))[
        "bayes_quadrature"
    ],
    "logit": json.loads((_FIX / FILES["logit"]).read_text(encoding="utf-8")),
}
# the nonlinear expectation, and 0.1 of a scale below its posterior SD
# (mu * sigma has SD 0.14; the success probability at x2 = 1 has SD 0.13)
EXPECT = {"normal": ("e_mu_sigma", 0.01), "logit": ("prob", 0.01)}
K = 40


def _column(case, name):
    return np.array([run[name] for run in RUNS[case]], dtype=float)


def _upper(draws, truth):
    half = stats.t.ppf(0.95, K - 1) * draws.std(axis=0, ddof=1) / np.sqrt(K)
    return np.abs(draws.mean(axis=0) - np.asarray(truth, dtype=float)) + half


@pytest.mark.parametrize("case", ["normal", "logit"])
def test_seed_means_are_equivalent_to_the_integrals(case):
    ref = REF[case]
    sd = np.asarray(ref["sd"])
    assert len(RUNS[case]) == K
    for name in ("mean", "lower", "median", "upper"):
        upper = _upper(_column(case, name), ref[name]) / sd
        assert upper.max() < 0.1, (name, upper)
    upper = _upper(np.log(_column(case, "sd")), np.log(sd))
    assert upper.max() < np.log(1.05), upper
    log_ml = _upper(
        _column(case, "log_marginal_likelihood"), ref["log_marginal_likelihood"]
    )
    assert log_ml < 0.05, log_ml
    key, margin = EXPECT[case]
    assert _upper(_column(case, "expect"), ref[key]) < margin


@pytest.mark.parametrize("case", ["normal", "logit"])
def test_the_reported_simulation_error_is_the_seed_spread(case):
    """The SD of 40 runs is known to 11%; 1.5 is 3.6 of those."""
    for value, error in (
        ("mean", "mcse"),
        ("log_marginal_likelihood", "log_integral_mcse"),
    ):
        spread = _column(case, value).std(axis=0, ddof=1)
        ratio = _column(case, error).mean(axis=0) / spread
        assert np.all((ratio > 1 / 1.5) & (ratio < 1.5)), (value, ratio)


def test_a_live_run_lies_within_its_own_simulation_error():
    data = pd.read_csv(_FIX / FILES["data"]).iloc[:25]
    x, b = data["x2"].to_numpy(), data["b"].to_numpy()

    def loglik(p):
        eta = p["a"] + p["g"] * x
        return float(b @ eta - np.logaddexp(0.0, eta).sum())

    fit = sp.importance_sampling(
        loglik,
        {"a": 0.0, "g": 0.0},
        priors={"a": "cauchy(0, 2.5)", "g": "cauchy(0, 2.5)"},
        seed=12,
    )
    ref = REF["logit"]
    gap = np.abs(fit.table["mean"].to_numpy() - np.asarray(ref["mean"]))
    assert np.all(gap < 4.5 * fit.table["mcse"].to_numpy())
    assert (
        abs(fit.log_marginal_likelihood - ref["log_marginal_likelihood"])
        < 4.5 * fit.log_integral_mcse
    )
