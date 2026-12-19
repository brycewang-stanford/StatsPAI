"""``sp.did_had`` and its two specification tests against the authors' code.

Three functions, each called directly and compared with a frozen reference:

* ``sp.did_had`` against R ``DIDHAD::did_had`` 2.0.0. The Stata side is in
  ``test_did_had_parity.py``; this module adds the authors' R implementation
  on the same committed panel, so the estimator has two references.
* ``sp.quasi_untreated_test`` against the QUG statistic and p-value that
  Stata ``did_had`` and R ``DIDHAD`` report for that panel.
* ``sp.yatchew_linearity_test`` against Stata ``yatchew_test`` and R
  ``YatchewTest::yatchew_test`` 1.1.1 (the same authors' stand-alone test),
  for three outcomes, polynomial orders 0, 1 and 2, with and without the
  heteroskedasticity-robust statistic.

Fixtures
--------
``_fixtures/did_had_R.json`` from ``_generate_did_had_R.R`` (reads
``tests/stata_parity/option_parity/data_87_did_had.csv``);
``tests/stata_parity/option_parity/results/87_did_had_Stata.json`` from
``87_did_had.do``; ``_fixtures/yatchew_Stata.json`` and ``yatchew_R.json``
from ``_generate_yatchew_Stata.do`` / ``_generate_yatchew_R.R`` on
``_fixtures/yatchew_data.csv`` (written by ``_generate_yatchew_data.py``).
The running variable in ``yatchew_data.csv`` has 30 exact zeros and is
rounded to two decimals, so the order inside a tie group (by the outcome, as
the references sort) changes every number compared here.

Conventions the numbers depend on
---------------------------------
* The QUG statistic uses the two smallest *positive* doses; exact zeros are
  stayers and are left out. Both references do the same (25 zero-dose groups
  on the panel).
* The references compute the p-value as ``1 - normal(T)``, which returns 0
  for ``T`` above about 8.3 and loses digits before that. StatsPAI uses the
  survival function. The p-values are therefore compared with an absolute
  floor of 1e-15 next to the relative tolerance, and the two cells where the
  reference has lost accuracy are checked against the statistic instead.
"""

from __future__ import annotations

import csv
import json
import pathlib

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

_HERE = pathlib.Path(__file__).resolve().parent
_FIX = _HERE / "_fixtures"
_OPT = _HERE.parent / "stata_parity" / "option_parity"


def _load(path: pathlib.Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_exact(path: pathlib.Path) -> pd.DataFrame:
    """Parse every field with ``float``: correctly rounded on every platform."""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    return pd.DataFrame(
        {name: [float(r[j]) for r in rows[1:]] for j, name in enumerate(rows[0])}
    )


HAD_R = _load(_FIX / "did_had_R.json")
HAD_STATA = _load(_OPT / "results" / "87_did_had_Stata.json")
YAT = {
    "Stata": _load(_FIX / "yatchew_Stata.json"),
    "R": _load(_FIX / "yatchew_R.json"),
}

ROWS = {"Placebo_2": -2, "Placebo_1": -1, "Effect_1": 1, "Effect_2": 2, "Effect_3": 3}

# Local-linear fits and a bandwidth selector on both sides, all in double
# precision. Observed worst relative gap to DIDHAD: 3e-13 (a bias-corrected
# interval end), 1e-13 on the selected bandwidths. 1e-9 leaves room for
# another BLAS in the selector's pilot regressions without admitting a real
# difference.
HAD_RTOL = 1e-9
# Closed forms (sorted spacings, residual variances, a ratio): the observed
# gap is 4e-14. 1e-10 covers summation order on other platforms.
EXACT_RTOL = 1e-10


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return _read_exact(_OPT / "data_87_did_had.csv")


@pytest.fixture(scope="module")
def fitted(panel):
    return sp.did_had(panel, "y", "g", "t", "d", effects=3, placebo=2, yatchew=True)


def test_reference_versions_are_recorded():
    assert HAD_R["_meta"]["DIDHAD"] == "2.0.0"
    assert YAT["R"]["_meta"]["YatchewTest"] == "1.1.1"
    assert YAT["Stata"]["_meta"]["stata"].startswith("18")


# --------------------------------------------------------------------------- #
#  sp.did_had vs R DIDHAD
# --------------------------------------------------------------------------- #

_HAD_FIELDS = [
    ("estimate", "estimate"),
    ("se", "se"),
    ("ci_lower", "ci_lo"),
    ("ci_upper", "ci_hi"),
    ("bandwidth", "bw"),
    ("n_in_bw", "n_in_bw"),
    ("n_groups", "n_groups"),
    ("yatchew_statistic", "yatchew_t"),
    ("yatchew_pvalue", "yatchew_p"),
]


@pytest.mark.parametrize("row", sorted(ROWS))
@pytest.mark.parametrize("ours, theirs", _HAD_FIELDS)
def test_did_had_matches_r_didhad(fitted, row, ours, theirs):
    got = fitted.detail.loc[fitted.detail["relative_time"] == ROWS[row], ours].iloc[0]
    assert float(got) == pytest.approx(HAD_R[row][theirs], rel=HAD_RTOL)


def test_did_had_headline_is_effect_one_of_r(fitted):
    assert fitted.estimate == pytest.approx(HAD_R["Effect_1"]["estimate"], rel=HAD_RTOL)
    assert fitted.se == pytest.approx(HAD_R["Effect_1"]["se"], rel=HAD_RTOL)


def test_r_and_stata_references_agree_with_each_other():
    """The two references are one estimator: a gap here would be theirs."""
    for row in ROWS:
        for key in ("estimate", "se", "ci_lo", "ci_hi", "bw"):
            assert HAD_R[row][key] == pytest.approx(HAD_STATA[row][key], rel=HAD_RTOL)


# --------------------------------------------------------------------------- #
#  sp.quasi_untreated_test vs Stata did_had and R DIDHAD
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def dose(panel) -> np.ndarray:
    """Dose at the adoption period (t = 4); every group has dose 0 before."""
    wide = panel.pivot(index="g", columns="t", values="d")
    assert float(wide[3.0].abs().max()) == 0.0
    return wide[4.0].to_numpy()


@pytest.mark.parametrize("side", ["Stata", "R"])
def test_quasi_untreated_test_matches_reference(dose, side):
    ref = (HAD_STATA if side == "Stata" else HAD_R)["Effect_1"]
    got = sp.quasi_untreated_test(dose)
    assert got["statistic"] == pytest.approx(ref["qug_t"], rel=EXACT_RTOL)
    assert got["pvalue"] == pytest.approx(ref["qug_p"], rel=EXACT_RTOL)


def test_quasi_untreated_test_leaves_out_exact_zeros_like_the_references(dose):
    """25 zero-dose groups: with them the statistic would be 0 and p = 1."""
    assert int((dose == 0).sum()) == 25
    positive = np.sort(dose[dose > 0])
    stat = positive[0] / (positive[1] - positive[0])
    assert stat == pytest.approx(HAD_STATA["Effect_1"]["qug_t"], rel=EXACT_RTOL)
    got = sp.quasi_untreated_test(dose)
    assert got["d_min"] == positive[0] and got["d_second"] == positive[1]


def test_did_had_reports_the_same_quasi_untreated_test(fitted, dose):
    direct = sp.quasi_untreated_test(dose)
    row = fitted.detail[fitted.detail["relative_time"] == 1].iloc[0]
    assert row["qug_statistic"] == direct["statistic"]
    assert row["qug_pvalue"] == direct["pvalue"]


# --------------------------------------------------------------------------- #
#  sp.yatchew_linearity_test vs Stata yatchew_test and R YatchewTest
# --------------------------------------------------------------------------- #

_YAT_CASES = sorted(k for k in YAT["Stata"] if not k.startswith("_"))


@pytest.fixture(scope="module")
def yat_data() -> pd.DataFrame:
    return _read_exact(_FIX / "yatchew_data.csv")


def _yatchew(data: pd.DataFrame, case: str) -> dict:
    outcome, order, robust = case.split("|")
    return sp.yatchew_linearity_test(
        data["x"],
        data[outcome],
        order=int(order[-1]),
        het_robust=bool(int(robust[-1])),
    )


def test_both_references_cover_the_same_cases():
    assert _YAT_CASES == sorted(k for k in YAT["R"] if not k.startswith("_"))
    assert len(_YAT_CASES) == 18


@pytest.mark.parametrize("side", ["Stata", "R"])
@pytest.mark.parametrize("case", _YAT_CASES)
def test_yatchew_statistic_matches_reference(yat_data, side, case):
    ref = YAT[side][case]
    got = _yatchew(yat_data, case)
    assert got["n"] == ref["n"] == 360
    assert got["s2_lin"] == pytest.approx(ref["s2_lin"], rel=EXACT_RTOL)
    assert got["s2_diff"] == pytest.approx(ref["s2_diff"], rel=EXACT_RTOL)
    assert got["statistic"] == pytest.approx(ref["statistic"], rel=EXACT_RTOL)


@pytest.mark.parametrize("side", ["Stata", "R"])
@pytest.mark.parametrize("case", _YAT_CASES)
def test_yatchew_pvalue_matches_reference(yat_data, side, case):
    ref = YAT[side][case]
    got = _yatchew(yat_data, case)
    # 1 - normal(T) in the references is only accurate to about 1e-16 in
    # absolute terms; above that floor the two agree to 1e-9 relative.
    assert got["pvalue"] == pytest.approx(ref["pvalue"], rel=1e-9, abs=1e-15)
    # The p-value is the upper normal tail of the statistic that was matched
    # above, which also covers the cells where the reference prints 0.
    assert got["pvalue"] == stats.norm.sf(got["statistic"])


def test_reference_pvalue_is_zero_where_ours_keeps_the_tail(yat_data):
    case = "y_lin|order0|hr0"  # T = 70.4
    assert YAT["Stata"][case]["pvalue"] == 0.0 and YAT["R"][case]["pvalue"] == 0.0
    got = _yatchew(yat_data, case)
    assert got["pvalue"] == stats.norm.sf(YAT["Stata"][case]["statistic"])


def test_tie_order_is_by_outcome_as_in_the_references(yat_data):
    """Reversing the rows must not move the numbers: ties are sorted by y."""
    case = "y_quad|order1|hr1"
    forward = _yatchew(yat_data, case)
    backward = _yatchew(yat_data.iloc[::-1].reset_index(drop=True), case)
    assert backward["s2_diff"] == pytest.approx(forward["s2_diff"], rel=1e-13)
    assert forward["statistic"] == pytest.approx(
        YAT["Stata"][case]["statistic"], rel=EXACT_RTOL
    )


@pytest.mark.parametrize("row", sorted(ROWS))
def test_yatchew_on_the_did_had_panel_matches_didhad(panel, row):
    """The call ``did_had(yatchew=)`` makes: order 1 for effects, 0 for placebos."""
    wide_y = panel.pivot(index="g", columns="t", values="y")
    wide_d = panel.pivot(index="g", columns="t", values="d")
    h = ROWS[row]
    # Outcome evolution from the last untreated period (t = 3) to horizon h,
    # against the dose at that horizon (effects) or at adoption (placebos).
    dy = wide_y[3.0 + h] - wide_y[3.0]
    dose_h = wide_d[3.0 + h] if h > 0 else wide_d[4.0]
    got = sp.yatchew_linearity_test(
        dose_h.to_numpy(), dy.to_numpy(), order=1 if h > 0 else 0
    )
    ref = HAD_R[row]
    assert got["s2_lin"] == pytest.approx(ref["yatchew_s2_lin"], rel=EXACT_RTOL)
    assert got["s2_diff"] == pytest.approx(ref["yatchew_s2_diff"], rel=EXACT_RTOL)
    assert got["statistic"] == pytest.approx(ref["yatchew_t"], rel=EXACT_RTOL)
    assert got["pvalue"] == pytest.approx(ref["yatchew_p"], rel=1e-9)
