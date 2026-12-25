"""``sp.ltmle(regime_treated=, regime_control=)`` for regimes other than always
against never, against R ltmle 1.3-0 (black box, glm learners); and the
explicit ``outcome_type`` of the longitudinal estimators, which must be what
``'auto'`` finds.

Fixture: ``_fixtures/_generate_option_values_ltmle_R.R`` on
``teffects_wide.csv``. R's glms stop at their default deviance tolerance, so
the binary outcome is held to 1e-7.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "option_values_ltmle_R.json").read_text(encoding="utf-8"))
WHERE = dict(treatments=["A0", "A1"], covariates_time=[["L0"], ["L1"]], baseline=["v"])


def _rule(k, history):
    return (history[f"L{k}"] > 0).astype(float)


REGIMES = {
    "10_01": ([1, 0], [0, 1]),
    "01_11": ([0, 1], [1, 1]),
    "10_00": ([1, 0], [0, 0]),
    "rule": (_rule, None),
}


@pytest.fixture(scope="module")
def d():
    return pd.read_csv(FX / "teffects_wide.csv")


@pytest.mark.parametrize("regimes", REGIMES)
@pytest.mark.parametrize("y,kind", [("Yb", "binary"), ("Y", "continuous")])
@pytest.mark.parametrize("explicit", [False, True])
def test_ltmle_regimes(d, regimes, y, kind, explicit):
    one, two = REGIMES[regimes]
    fit = sp.ltmle(
        d,
        y,
        regime_treated=one,
        regime_control=two,
        outcome_type=kind if explicit else "auto",
        **WHERE,
    )
    got = [fit.psi_treated, fit.psi_control, fit.ate, fit.se]
    np.testing.assert_allclose(got, R[f"{y}_{regimes}"], rtol=1e-7)


@pytest.mark.parametrize("y,kind", [("Yb", "binary"), ("Y", "continuous")])
def test_explicit_outcome_type_is_what_auto_finds(d, y, kind):
    regimes = [(0, 0), (1, 1), (1, 0)]
    options = dict(regimes=regimes, summary_measures={"n": [0, 2, 1]}, **WHERE)
    a = sp.ltmle_msm(d, y, **options).coefficients
    b = sp.ltmle_msm(d, y, outcome_type=kind, **options).coefficients
    pd.testing.assert_frame_equal(a, b)
    p = pd.read_csv(FX / "lmtp_point.csv")
    options = dict(shift=0.5, baseline=["W"])
    a = sp.lmtp(p, y, ["A"], **options)
    b = sp.lmtp(p, y, ["A"], outcome_type=kind, **options)
    assert (a.estimate, a.se) == (b.estimate, b.se)


@pytest.mark.parametrize("penalty", ["variance+bias", "variance", "search", "none"])
def test_ctmle_is_tmle_with_the_selected_propensity_model(d, penalty):
    """The penalty and ``propensity_covariates`` only choose the propensity
    model; given that choice the estimate is the targeted one."""
    from sklearn.linear_model import LinearRegression

    Q = np.zeros((len(d), 2))
    fit = LinearRegression().fit(d[["A0", "v"]], d.Y)
    for a in (0, 1):
        Q[:, a] = fit.predict(d[["A0", "v"]].assign(A0=a))
    out = sp.ctmle(
        d,
        "Y",
        "A0",
        ["v", "L0"],
        Q=Q,
        penalty=penalty,
        propensity_covariates=["L0"],
        order=None if penalty == "search" else ["L0"],
        cv_folds=4,
    )
    assert out.model_info["selected_covariates"] == ["L0"]
    g = sp.logit("A0 ~ L0", d).predict(d)
    ref = sp.tmle(d, "Y", "A0", ["v", "L0"], Q=Q, g1W=np.asarray(g), q_bound=5e-4)
    np.testing.assert_allclose([out.estimate, out.se], [ref.estimate, ref.se], 1e-7)
