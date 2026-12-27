"""``rdrobust_version="4.1.4"`` against R 4.1.4 and Stata 11.1.3 (Senate data).

Fixtures: ``_generate_rd_release_414_R.R`` and
``_fixtures/_generate_rd_release_414_Stata.do``. The release of 21 December 2026
counts the observations within ``h`` in the hc1 / CR1 factor of the
conventional variance; the releases before it counted those within the
larger of ``h`` and ``b``.
"""

from __future__ import annotations

import pathlib
import warnings

import pandas as pd
import pytest

import statspai as sp

_FIX = pathlib.Path(__file__).parent / "_fixtures"
_REF = pd.read_csv(_FIX / "rd_release_414_R.csv").set_index("id")
_STATA = pd.read_csv(_FIX / "rd_release_414_Stata.csv").set_index("id")
_UNITS = pd.read_csv(_FIX / "rd_release_414_R_cr2_units.csv")
# CR2 with h > b: the two programs disagree there, see the last test.
_CR2_WIDE = "cr2_h50b20"
_COVS = ["class", "termshouse", "termssenate"]
_CASE = {
    "auto": {},
    "h5b50": {"h": 5, "b": 50},
    "h50b20": {"h": 50, "b": 20},
    "covs": {"covs": _COVS},
    "p2uni": {"p": 2, "kernel": "uniform"},
}


@pytest.fixture(scope="module")
def senate():
    return pd.read_csv(_FIX / "rd_senate_covs.csv")


def _options(name):
    vce, case = name.split("_")
    kw = {"vce": vce, **_CASE[case]}
    if vce.startswith("cr"):
        kw["cluster"] = "state_id"
    return kw


def _fit(data, name, release):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.rdrobust(
            data, y="y", x="x", rdrobust_version=release, **_options(name)
        )
    return fit.model_info["conventional"], fit.model_info["robust"]


def _compare(senate, name, ref):
    conventional, robust = _fit(senate, name, "4.1.4")
    assert conventional["estimate"] == pytest.approx(ref["coef_cl"], rel=1e-10)
    assert conventional["se"] == pytest.approx(ref["se_cl"], rel=1e-10)
    assert robust["estimate"] == pytest.approx(ref["coef_bc"], rel=1e-10)
    if name != _CR2_WIDE:
        assert robust["se"] == pytest.approx(ref["se_rb"], rel=1e-10)


@pytest.mark.parametrize("name", list(_REF.index))
def test_matches_r(senate, name):
    _compare(senate, name, _REF.loc[name])


@pytest.mark.parametrize("name", list(_STATA.index))
def test_matches_stata(senate, name):
    _compare(senate, name, _STATA.loc[name])


@pytest.mark.parametrize("ref", [_REF, _STATA], ids=["R", "Stata"])
@pytest.mark.parametrize("name", ["nn_auto", "hc1_auto", "hc2_auto", "nn_covs"])
def test_bandwidths(senate, name, ref):
    kw = _options(name)
    row = sp.rdbwselect(senate, y="y", x="x", rdrobust_version="4.1.4", **kw).iloc[0]
    assert row["h_left"] == pytest.approx(ref.loc[name, "h"], rel=1e-10)
    assert row["b_left"] == pytest.approx(ref.loc[name, "b"], rel=1e-10)


@pytest.mark.parametrize("vce", ["hc1", "cr1"])
def test_only_the_conventional_factor_changed(senate, vce):
    old, old_robust = _fit(senate, f"{vce}_h5b50", "4.1.1")
    new, new_robust = _fit(senate, f"{vce}_h5b50", "4.1.4")
    # R rdrobust 4.0.0 on the same file at h = 5, b = 50
    assert old["se"] == pytest.approx(
        {"hc1": 2.4990066935791, "cr1": 2.624334933097}[vce], rel=1e-10
    )
    assert new["se"] > old["se"] * 1.003
    assert new_robust["se"] == old_robust["se"]
    # with h >= b both releases count the same rows
    assert _fit(senate, f"{vce}_h50b20", "4.1.1") == _fit(
        senate, f"{vce}_h50b20", "4.1.4"
    )


def test_python_release_numbers_are_accepted(senate):
    a = _fit(senate, "hc1_h5b50", "2.1.4")
    assert a == _fit(senate, "hc1_h5b50", "4.1.4")


def test_cr2_with_h_above_b_is_free_of_the_units_and_the_references_are_not(senate):
    """The robust CR2 standard error is in units of y, whatever the unit of x."""
    r = _UNITS.set_index("scale")["se_rb"]
    ours = {}
    for scale in r.index:
        data = senate.assign(x=senate["x"] * scale)
        fit = sp.rdrobust(
            data,
            y="y",
            x="x",
            h=50 * scale,
            b=20 * scale,
            vce="cr2",
            cluster="state_id",
            rdrobust_version="4.1.4",
        )
        ours[scale] = fit.model_info["robust"]["se"]
    # ours does not move; R's does, by up to 2.6e-4 (relative), and Stata's
    # differs from R's by 3.5e-4
    assert list(ours.values()) == pytest.approx([ours[1.0]] * len(ours), rel=1e-10)
    assert (r / r[1.0] - 1).abs().max() > 2e-4
    gap = _STATA.loc[_CR2_WIDE, "se_rb"] / _REF.loc[_CR2_WIDE, "se_rb"] - 1
    assert abs(gap) > 3e-4
    # and ours lies between the two programs
    lo, hi = sorted([_STATA.loc[_CR2_WIDE, "se_rb"], _REF.loc[_CR2_WIDE, "se_rb"]])
    assert lo < ours[1.0] < hi
