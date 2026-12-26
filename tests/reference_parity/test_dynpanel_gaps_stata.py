"""Dynamic panel GMM when some unit-periods have no row, against Stata 18.

``xtabond``, ``xtdpdsys`` and ``xtabond2`` give one answer on the raw data and
another after ``tsfill``, which only adds empty rows: an instrument written with
a lag operator is missing when the row that carries it is absent, although the
value it refers to is observed. StatsPAI finds lags by period, so its answer is
the one after ``tsfill`` whether or not the empty rows are there.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIXTURES = Path(__file__).parent / "_fixtures"
RTOL = 1e-10

SPECS = {
    "ab": ("xtabond", {"constant": True, "robust": False}),
    "ab_robust": ("xtabond", {"constant": True, "robust": True}),
    "ab_twostep": ("xtabond", {"constant": True, "robust": False, "twostep": True}),
    "ab_nocons": ("xtabond", {"robust": False}),
    "sys": ("xtdpdsys", {"robust": False}),
    "ab2": ("xtabond", {"robust": False, "sigma2_divisor": "n"}),
    "sys2": (
        "xtabond",
        {"robust": False, "method": "system", "h": 2, "sigma2_divisor": "n"},
    ),
}


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    return pd.read_csv(FIXTURES / "dynpanel_gaps.csv")


@pytest.fixture(scope="module")
def stata() -> pd.DataFrame:
    return pd.read_csv(FIXTURES / "dynpanel_gaps_stata.csv")


def _fill(data: pd.DataFrame) -> pd.DataFrame:
    grid = pd.MultiIndex.from_product(
        [data["id"].unique(), np.arange(data["t"].min(), data["t"].max() + 1)],
        names=["id", "t"],
    )
    return data.set_index(["id", "t"]).reindex(grid).reset_index()


@pytest.mark.parametrize("filled", [False, True])
@pytest.mark.parametrize("spec", list(SPECS))
def test_absent_rows_match_stata_after_tsfill(spec, filled, data, stata):
    fn, kwargs = SPECS[spec]
    df = _fill(data) if filled else data
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = getattr(sp, fn)(df, y="y", x=["x1"], id="id", time="t", lags=1, **kwargs)
    ref = stata[(stata["spec"] == spec) & (stata["filled"] == 1)]
    np.testing.assert_allclose(fit.detail["coefficient"], ref["b"], rtol=RTOL)
    np.testing.assert_allclose(fit.detail["se"], ref["se"], rtol=RTOL)
    assert fit.model_info["n_obs"] == ref["n"].iloc[0]


def test_the_note_on_gaps_names_tsfill(data):
    with pytest.warns(UserWarning, match="tsfill"):
        sp.xtabond(data, y="y", x=["x1"], id="id", time="t")


@pytest.mark.parametrize(
    "command, spec",
    [
        ("xtabond y x1, lags(1)", "ab"),
        ("xtabond y x1, lags(1) vce(robust)", "ab_robust"),
        ("xtabond y x1, lags(1) twostep", "ab_twostep"),
        ("xtabond y x1, lags(1) nocons", "ab_nocons"),
        ("xtdpdsys y x1, lags(1)", "sys"),
    ],
)
def test_translated_commands_have_stata_s_constant(command, spec, data, stata):
    """``xtabond`` includes ``_cons`` unless told not to; the translation left it
    out, which also moved the one-step standard errors by one degree of freedom."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.stata(f"xtset id t\n{command}", data=_fill(data))
    ref = stata[(stata["spec"] == spec) & (stata["filled"] == 1)]
    np.testing.assert_allclose(fit.detail["coefficient"], ref["b"], rtol=RTOL)
    np.testing.assert_allclose(fit.detail["se"], ref["se"], rtol=RTOL)
