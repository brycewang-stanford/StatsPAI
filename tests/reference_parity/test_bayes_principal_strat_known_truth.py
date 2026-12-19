"""``sp.bayes_principal_strat``: known-truth recovery (no cross-language grade).

The sampler is MCMC and its priors live on a standardised scale, so there
is no deterministic number to share with another package (R ``PStrata``
fits a related model by Stan with its own priors). What can be asserted
exactly is the design: ``_fixtures/bayes_principal_strat_data.csv`` is a
randomised experiment with two-sided non-compliance, 1200 units, a complier
effect of 2 and strata shares 0.47 / 0.28 / 0.25
(``_generate_bayes_principal_strat_data.py``).

* The posterior mean of the complier effect is within three posterior
  standard deviations of the truth (observed 2.1: this sample's own
  complier contrast, computable from the unobserved strata, is 2.12) and
  sits at the Wald estimate (ITT on the outcome over ITT on the treatment) to within
  two of its standard errors: with strata that differ only in level, the
  likelihood adds little to the moment estimator in a sample this large.
* The posterior shares of the three strata are the moment estimates
  (difference of treatment rates by arm, share untreated when assigned,
  share treated when not assigned) to 0.03, about two binomial standard
  errors at n = 600 per arm.
* The stratum table is a probability table and respects the design: a
  unit assigned to control and treated is an always-taker with certainty.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

DATA = pd.read_csv(
    Path(__file__).parent / "_fixtures" / "bayes_principal_strat_data.csv"
)
TRUE_CACE = 2.0


@pytest.fixture(scope="module")
def fit():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.bayes_principal_strat(
            DATA, "y", "w", "z", draws=600, burnin=200, seed=1
        )


def test_complier_effect_recovers_the_truth_and_sits_at_the_wald_estimate(fit):
    row = fit.table.loc["cace_super"]
    assert abs(row["mean"] - TRUE_CACE) < 3 * row["sd"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wald = sp.iv("y ~ (w ~ z)", data=DATA)
    assert abs(row["mean"] - wald.params["w"]) < 2 * wald.std_errors["w"]


def test_strata_shares_are_the_moment_estimates(fit):
    rate = DATA.groupby("z")["w"].mean()
    assert fit.params["share_complier"] == pytest.approx(rate[1] - rate[0], abs=0.03)
    assert fit.params["share_never"] == pytest.approx(1 - rate[1], abs=0.03)
    assert fit.params["share_always"] == pytest.approx(rate[0], abs=0.03)


def test_stratum_table_is_a_probability_table_that_respects_the_design(fit):
    s = fit.strata
    np.testing.assert_allclose(s.sum(axis=1).to_numpy(), 1.0, atol=1e-12)
    z, w = DATA["z"].to_numpy(), DATA["w"].to_numpy()
    assert (s.loc[(z == 0) & (w == 1), "always"] == 1.0).all()
    assert (s.loc[(z == 1) & (w == 0), "never"] == 1.0).all()
