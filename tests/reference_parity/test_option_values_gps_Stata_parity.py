"""``sp.dose_response(method='hirano_imbens')`` and ``sp.gpscore`` options
against Stata 18: a cubic in the generalized propensity score, a Poisson
outcome model, and the normality tests.

``_fixtures/_generate_option_values_gps_Stata.do`` runs Bia and Mattei's
``doseresponse`` for the cubics. It has no Poisson outcome model, so that
curve is Stata's ``poisson`` on the same terms, averaged by hand.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"
X = ["x1", "x2", "x3"]
REF = pd.read_csv(FX / "option_values_gps_Stata.csv", skipinitialspace=True)


@pytest.fixture(scope="module")
def d():
    out = pd.read_csv(FX / "gps_hirano_imbens_data.csv")
    out["count"] = np.round(3 * out.yb + out.x1**2)
    return out


def _curve(d, y, **options):
    return sp.dose_response(
        d,
        y,
        "t",
        X,
        method="hirano_imbens",
        doses=[0.5, 1, 2, 3, 5, 8],
        transform="log",
        n_bootstrap=0,
        **options,
    ).detail["response"]


@pytest.mark.parametrize(
    "case,y,options,tol",
    [
        # the ado keeps the curve in single precision; its logit also stops at
        # Stata's default tolerance
        ("cubic_y", "y", dict(gps_degree=3), 2e-7),
        ("cubic_yb", "yb", dict(gps_degree=3, outcome_type="logit"), 1e-6),
        ("poisson", "count", dict(outcome_type="poisson"), 1e-7),
    ],
)
def test_curves(d, case, y, options, tol):
    ref = REF[REF.case == case]["value"].to_numpy()
    assert len(ref) == 6
    np.testing.assert_allclose(_curve(d, y, **options), ref, rtol=tol)


@pytest.mark.parametrize("test", ["ksmirnov", "swilk", "sktest"])
def test_normality_of_the_residuals(d, test):
    got = sp.gpscore(
        d, "t", X, transform="log", cutpoints=[1, 2, 3], normal_test=test
    ).normality
    ref = REF[REF.case == test].set_index("item")["value"]
    assert got["statistic"] == pytest.approx(ref["stat"], rel=1e-6)
    if "p" in ref:
        assert got["pvalue"] == pytest.approx(ref["p"], rel=1e-6)


def test_balance_covariates_picks_the_rows(d):
    where = dict(transform="log", cutpoints=[1, 2, 3], gps_blocks=4)
    full = sp.gpscore(d, "t", X, **where).balance
    part = sp.gpscore(d, "t", X, balance_covariates=["x2"], **where).balance
    rows = full[full.index.get_level_values("variable") == "x2"]
    pd.testing.assert_frame_equal(rows, part)
    assert len(part) == len(full) // 3
