"""``sp.qte_hd_panel`` against glmnet, fixest and quantreg.

``_fixtures/_generate_qte_panel_hd_R.R`` runs the three steps of the estimator
on ``qte_panel_hd.csv`` (70 units, 8 periods, eight candidate controls,
written once by ``_generate_qte_panel_hd_data.py``): the two lasso selections
in glmnet, the fixed-effects step of Canay (2011) in fixest and the quantile
regressions in ``quantreg::rq`` (exact simplex). No R package wraps the
pipeline, so the reference chains them. Nothing here calls R.

Not compared: the unit bootstrap standard errors (random by construction).
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "qte_panel_hd_R.json").read_text(encoding="utf-8"))
DATA = pd.read_csv(FIX / "qte_panel_hd.csv")  # 6 decimals
COV = [f"x{j}" for j in range(1, 9)]
PENALTY = {"plug_in": None, "loose": 0.02, "tight": 0.5}


def fit(method, lasso_alpha):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the short-panel note of Canay's method
        return sp.qte_hd_panel(
            DATA,
            y="y",
            treat="d",
            unit="unit",
            time="time",
            covariates=COV,
            quantiles=np.asarray(R["taus"]),
            method=method,
            lasso_alpha=lasso_alpha,
            se="none",
        )


@pytest.mark.parametrize("name", list(PENALTY))
def test_double_selection_matches_glmnet(name):
    ref = R["selection"][name]
    assert fit("pooled", PENALTY[name]).selected_controls == ref["selected"]


def test_plug_in_penalty_is_the_documented_rule():
    n, p = len(DATA), len(COV)
    from scipy import stats

    gamma = 0.1 / np.log(n)
    lam = 1.1 * stats.norm.ppf(1 - gamma / (2 * p)) / np.sqrt(n) * DATA["y"].std(ddof=0)
    np.testing.assert_allclose(R["selection"]["plug_in"]["lambda"], lam, rtol=1e-12)


@pytest.mark.parametrize("name", ["plug_in", "loose"])
@pytest.mark.parametrize("method", ["canay", "dummy_fe", "pooled"])
def test_quantile_effects_match_quantreg(name, method):
    res = fit(method, PENALTY[name])
    # the check function has one minimiser here and both sides return that
    # vertex of the linear programme: rounding only (observed 2e-14)
    np.testing.assert_allclose(res.qte, R[name][method], rtol=1e-9)
    assert np.isnan(res.se).all()  # se="none" reports no standard error
