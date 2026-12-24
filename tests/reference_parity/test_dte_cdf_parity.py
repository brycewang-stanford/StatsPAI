"""``sp.distributional_te`` (reweighting and doubly robust) against R.

``_fixtures/_generate_dte_cdf_R.R`` computes, on ``dq_iv.csv`` (1,000 rows,
treatment ``d``, covariates ``x1``, ``x2``): the treated distribution function
(``stats::ecdf``), the counterfactual one from the controls reweighted by the
odds of a logit propensity score (``stats::glm``, ``spatstat.univar::ewcdf``),
and the doubly robust one with a logit distribution regression per grid point.
Nothing here calls R.

Convention pinned below: the function reads its quantile effects off the
distribution functions tabulated on ``n_grid`` points (linear interpolation),
so they sit within one grid step of the difference of the exact (weighted)
quantiles, not on it. Not compared: ``method="cic"`` and the bootstrap standard
errors and p-values (random by construction).
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "dte_cdf_R.json").read_text(encoding="utf-8"))
DATA = pd.read_csv(FIX / "dq_iv.csv")
GRID = np.asarray(R["grid"])
TREATED = np.asarray(R["cdf_treated"])
CASES = {
    "ipw_nocov": dict(method="ipw"),
    "ipw": dict(method="ipw", x=["x1", "x2"]),
    "dr": dict(method="dr", x=["x1", "x2"]),
}


def fit(name, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.distributional_te(
            DATA,
            y="y",
            treatment="d",
            quantiles=R["taus"],
            n_boot=2,
            seed=0,
            **CASES[name],
            **kw,
        )


@pytest.mark.parametrize("name", list(CASES))
def test_distribution_functions_match_r(name):
    res = fit(name)
    counterfactual = np.asarray(R[name]["cdf"])
    np.testing.assert_allclose(res.grid, GRID, rtol=1e-13)
    # sums of indicator-weighted odds from logit fits converged to 1e-14:
    # rounding only (observed 8e-16)
    np.testing.assert_allclose(res.cdf_treated, TREATED, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        res.cdf_counterfactual, counterfactual, rtol=0, atol=1e-9
    )
    np.testing.assert_allclose(res.dte, TREATED - counterfactual, rtol=0, atol=1e-9)
    np.testing.assert_allclose(
        res.ks_stat, np.abs(TREATED - counterfactual).max(), rtol=0, atol=1e-9
    )
    # the quantile effects are the two tabulated functions inverted by
    # linear interpolation
    read_off = np.interp(R["taus"], TREATED, GRID) - np.interp(
        R["taus"], counterfactual, GRID
    )
    np.testing.assert_allclose(res.qte_effects, read_off, rtol=0, atol=1e-8)


@pytest.mark.parametrize("name", ["ipw_nocov", "ipw"])
def test_quantile_effects_within_a_grid_step_of_exact_quantiles(name):
    exact = np.asarray(R["q_treated"]) - np.asarray(R[name]["q"])
    step = GRID[1] - GRID[0]
    # each tabulated quantile is within one step of the exact one
    assert np.abs(fit(name).qte_effects - exact).max() < step
    # which quantile_rule="order_statistic" gives
    got = fit(name, quantile_rule="order_statistic").qte_effects
    np.testing.assert_allclose(got, exact, rtol=1e-10)


def test_order_statistic_rule_is_for_the_reweighted_sample_only():
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="quantile_rule"):
        fit("dr", quantile_rule="order_statistic")
