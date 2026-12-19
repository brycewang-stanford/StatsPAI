"""Seed-replicated equivalence: ``sp.bayes_rd`` and ``sp.bayes_its`` against
Stata ``bayesmh`` (tier T3, not parity).

Both functions fit a Gaussian linear model with independent normal priors on
the coefficients and a half-normal prior on the residual standard deviation,
by NUTS. Stata's ``bayesmh`` samples the same posterior when the model is
written out (``sigma ~ HalfNormal(s)`` is ``sigma^2 ~ Gamma(1/2, scale 2
s^2)``; coefficients by Gibbs, the variance by adaptive Metropolis-Hastings).
Neither sampler can reproduce the other's draws, so the comparison is of seed
distributions on fixed data (``_fixtures/bayes1_data.csv``):

* twenty seeds ``1000 + 100000 k`` per side;
* StatsPAI: 2 chains x 1000 draws after 1000 tuning steps
  (``_fixtures/_generate_bayes1_seed_py.py`` -> ``bayes1_seed_py.json``);
* Stata 18: 20,000 draws after 5,000 burn-in
  (``_fixtures/_generate_bayes1_seed_Stata.do`` -> ``bayes1_seed_Stata.csv``).

Equivalence bounds, fixed before either study was run: the seed means of the
posterior mean differ by less than 0.1 posterior standard deviations, and the
seed means of the posterior standard deviation by less than 5% of it. Each is
a two one-sided test at 5% with the standard error of the difference of two
20-seed means and Welch-Satterthwaite degrees of freedom.

Configurations: sharp RD of ``y`` on ``x1`` (cutoff 0, bandwidth 1.5, local
linear, default priors) and an interrupted series of ``y`` with the
intervention at row 35 (default priors). The estimands are the jump and the
level change.
"""

from __future__ import annotations

import json
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

_FIX = pathlib.Path(__file__).parent / "_fixtures"
PY = json.loads((_FIX / "bayes1_seed_py.json").read_text(encoding="utf-8"))
ST = pd.read_csv(_FIX / "bayes1_seed_Stata.csv", float_precision="round_trip")
SEEDS = [1000 + 100000 * k for k in range(20)]
DELTA_MEAN = 0.10  # posterior standard deviations
DELTA_SD = 0.05  # share of the posterior standard deviation
CONFIGS = ["rd", "its"]


def _sides(config, stat):
    py = np.array([r[stat] for r in PY[config]])
    st = ST.loc[ST["config"] == config, stat].to_numpy()
    return py, st


def _tost_upper(py, st):
    """|difference| plus the one-sided 5% Welch margin."""
    v1, v2 = py.var(ddof=1) / py.size, st.var(ddof=1) / st.size
    se = np.sqrt(v1 + v2)
    df = (v1 + v2) ** 2 / (v1**2 / (py.size - 1) + v2**2 / (st.size - 1))
    return abs(py.mean() - st.mean()) + stats.t.ppf(0.95, df) * se


@pytest.mark.parametrize("config", CONFIGS)
def test_fixtures_use_the_same_spaced_seeds(config):
    assert [r["seed"] for r in PY[config]] == SEEDS
    assert ST.loc[ST["config"] == config, "seed"].tolist() == SEEDS


@pytest.mark.parametrize("config", CONFIGS)
def test_posterior_mean_is_equivalent_within_a_tenth_of_a_posterior_sd(config):
    py, st = _sides(config, "mean")
    post_sd = _sides(config, "sd")[1].mean()
    assert _tost_upper(py, st) < DELTA_MEAN * post_sd


@pytest.mark.parametrize("config", CONFIGS)
def test_posterior_sd_is_equivalent_within_five_percent(config):
    py, st = _sides(config, "sd")
    assert _tost_upper(py, st) < DELTA_SD * st.mean()


@pytest.mark.parametrize("config", CONFIGS)
def test_a_fresh_fit_lands_in_the_stata_seed_distribution(config):
    """The frozen StatsPAI numbers are current: one fresh, shorter fit is
    within the equivalence bound of Stata's seed mean plus four of its own
    Monte Carlo standard errors (a posterior mean from about 1,000 draws)."""
    pytest.importorskip("pymc")
    pytest.importorskip("arviz")
    d = pd.read_csv(_FIX / "bayes1_data.csv", float_precision="round_trip")
    d["t"] = np.arange(len(d), dtype=float)
    kw = dict(draws=500, tune=500, chains=2, random_state=7, progressbar=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if config == "rd":
            res = sp.bayes_rd(
                d, y="y", running="x1", cutoff=0.0, bandwidth=1.5, poly=1, **kw
            )
        else:
            res = sp.bayes_its(d, y="y", time="t", intervention=35, **kw)
    st_mean = _sides(config, "mean")[1].mean()
    st_sd = _sides(config, "sd")[1].mean()
    mcse = st_sd / np.sqrt(1000 / 4)  # allow an effective sample of a quarter
    assert abs(res.posterior_mean - st_mean) < DELTA_MEAN * st_sd + 4 * mcse
    assert res.posterior_sd == pytest.approx(st_sd, rel=0.15)
