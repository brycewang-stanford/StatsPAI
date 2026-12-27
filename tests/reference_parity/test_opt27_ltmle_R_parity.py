"""Options of ``sp.ltmle``, ``sp.ltmle_msm`` and ``sp.ltmle_survival`` against
R ``ltmle`` 1.3.0 (GPL-2, black box, glm fits).

``_fixtures/_generate_opt27_ltmle.R``: ``gbounds`` that bind on a fifth or more
of the cumulative probabilities, one-period regimes, and static mixed and
dynamic regimes of a survival outcome under dependent censoring.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "opt27_ltmle_R.json").read_text(encoding="utf-8"))
WIDE = pd.read_csv(FX / "teffects_wide.csv")
SURV = pd.read_csv(FX / "ltmle_survival.csv")
TWO = dict(treatments=["A0", "A1"], covariates_time=[["L0"], ["L1"]], baseline=["v"])
# ltmle leaves its logits at glm's default tolerance
TOL = 1e-7


def _numbers(fit):
    return [fit.psi_treated, fit.psi_control, fit.ate, fit.se]


@pytest.mark.parametrize("y", ["Yb", "Y"])
@pytest.mark.parametrize("bounds", [(0.01, 1), (0.35, 1), (0.35, 0.55)])
def test_ltmle_bounds(y, bounds):
    fit = sp.ltmle(WIDE, y, propensity_bounds=bounds, **TWO)
    key = f"{y}_{bounds[0]:g}_{bounds[1]:g}"
    assert (R[f"{key}_moved"] > 0.4 * len(WIDE)) == (bounds[0] > 0.01)
    np.testing.assert_allclose(_numbers(fit), R[key], rtol=TOL)


def _positive(k, history):
    return (history[f"L{k}"] > 0).astype(float)


@pytest.mark.parametrize("y", ["Yb", "Y"])
def test_ltmle_bounds_with_a_rule(y):
    fit = sp.ltmle(
        WIDE,
        y,
        regime_treated=_positive,
        regime_control=[1, 1],
        propensity_bounds=(0.35, 1),
        **TWO,
    )
    np.testing.assert_allclose(_numbers(fit), R[f"{y}_rule"], rtol=TOL)


@pytest.mark.parametrize("y", ["Yb", "Y"])
@pytest.mark.parametrize("one, two", [(0, 1), (1, 0)])
def test_ltmle_one_period(y, one, two):
    fit = sp.ltmle(
        WIDE,
        y,
        ["A0"],
        [["L0"]],
        baseline=["v"],
        regime_treated=[one],
        regime_control=[two],
    )
    np.testing.assert_allclose(_numbers(fit), R[f"{y}_{one}{two}"], rtol=TOL)


@pytest.mark.parametrize("y", ["Yb", "Y"])
@pytest.mark.parametrize("bounds", [(0.35, 1), (0.35, 0.55)])
def test_msm_bounds(y, bounds):
    fit = sp.ltmle_msm(
        WIDE,
        y,
        regimes=[(0, 0), (1, 0), (0, 1), (1, 1)],
        summary_measures={"cumA": [0, 1, 1, 2]},
        propensity_bounds=bounds,
        **TWO,
    )
    ref, table = R[f"msm_{y}_{bounds[0]:g}_{bounds[1]:g}"], fit.coefficients
    np.testing.assert_allclose(table["estimate"], ref["beta"], rtol=TOL)
    np.testing.assert_allclose(table["se"], ref["se"], rtol=TOL)
    np.testing.assert_allclose(table["iptw"], ref["iptw"], rtol=TOL)


def _up(k, history):
    return (history[f"L{k + 1}"] > 0).astype(int)


def _down(k, history):
    return 1 - _up(k, history)


@pytest.mark.parametrize(
    "case, one, two",
    [("static", [1, 0, 1], [0, 1, 1]), ("dynamic", _up, _down)],
)
def test_survival_regimes(case, one, two):
    ks = (1, 2, 3)
    fit = sp.ltmle_survival(
        SURV,
        event_indicators=[f"Y{k}" for k in ks],
        treatments=[f"A{k}" for k in ks],
        covariates_time=[[f"L{k}"] for k in ks],
        baseline=["W"],
        censoring=[f"C{k}" for k in ks],
        regime_treated=one,
        regime_control=two,
    )
    ref = np.array(R[f"surv_{case}"])
    got = [
        1 - fit.survival_treated,
        fit.detail["survival_se_treated"],
        1 - fit.survival_control,
        fit.detail["survival_se_control"],
    ]
    np.testing.assert_allclose(np.column_stack(got), ref[:, :4], rtol=TOL)
    last = [fit.risk_difference_final, fit.risk_difference_final_se]
    np.testing.assert_allclose(last, ref[2, 4:], rtol=TOL)
