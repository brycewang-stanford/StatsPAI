"""Errors found by running Stata / R commands on fresh random data (2026-12-27).

References: Stata 18 ``heckman, twostep`` and ``nbreg, dispersion(constant)``;
R ``sampleSelection::heckit`` and ``did`` 2.5.1. The generators are
``_fixtures/_generate_small_random_regressions_Stata.do`` and
``_fixtures/_generate_tiny_cells_panel_R.R``.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient

FIXTURES = Path(__file__).parent / "_fixtures"


@pytest.fixture(scope="module")
def reg() -> pd.DataFrame:
    return pd.read_csv(FIXTURES / "small_random_regressions.csv")


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return pd.read_csv(FIXTURES / "tiny_cells_panel.csv")


def _twostep(d: pd.DataFrame, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.heckman(d, y="y", x=["x1", "x2"], select="sel", z=["x1", "z1"], **kw)


# --- heckman(method="twostep"): one sample for both equations -------------

# Stata order: y (x1, x2, _cons), sel (x1, z1, _cons), lambda
STATA_B = [
    0.60170690085,
    0.520635414073,
    1.0691468721,
    -0.314931537847,
    0.514041872304,
    0.300012370001,
    0.536487747859,
]
STATA_SE = [
    0.0905611142568,
    0.0811388326872,
    0.208789274675,
    0.0956181476843,
    0.0985289654276,
    0.0922301161542,
    0.315712854179,
]


def test_twostep_with_missing_outcome_regressors_matches_stata(reg):
    """21 selected rows lack y or x2; Stata and R drop them from the probit."""
    r = _twostep(reg)
    s = r.model_info["selection_equation"].set_index("variable")
    names = ["x1", "x2", "Intercept"]
    b = [*r.params[names], *s.loc[["x1", "z1", "Intercept"], "coefficient"]]
    se = [*r.std_errors[names], *s.loc[["x1", "z1", "Intercept"], "se"]]
    b.append(r.params["mills:lambda"])
    se.append(r.std_errors["mills:lambda"])
    np.testing.assert_allclose(b, STATA_B, rtol=1e-6)
    np.testing.assert_allclose(se, STATA_SE, rtol=1e-6)
    info = r.model_info
    assert (info["n_total"], info["n_selected"], info["n_censored"]) == (219, 129, 90)
    assert info["sigma"] == pytest.approx(1.01557763009, rel=1e-6)


def test_twostep_equals_the_fit_on_the_rows_it_uses(reg):
    """Deleting the unusable selected rows by hand changes nothing."""
    bad = reg["sel"].eq(1) & reg[["y", "x2"]].isna().any(axis=1)
    assert bad.sum() == 21
    a, b = _twostep(reg), _twostep(reg[~bad])
    np.testing.assert_allclose(a.params, b.params, rtol=1e-10)
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-10)


def test_twostep_keeps_unselected_rows_without_the_outcome_regressor(reg):
    """x2 is not in the probit, so its value on an unselected row is unused."""
    other = reg.copy()
    other.loc[other["sel"].eq(0), "x2"] = np.nan
    a, b = _twostep(reg), _twostep(other)
    np.testing.assert_allclose(a.params, b.params, rtol=1e-12)
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-12)
    assert b.model_info["n_censored"] == 90


# --- nbreg(dispersion="constant"): standard errors free of units ----------


def test_nb1_matches_stata_with_a_regressor_in_hundreds(reg):
    r = sp.nbreg(data=reg, y="c", x=["z1", "big"], dispersion="constant")
    names = ["z1", "big", "Intercept"]
    np.testing.assert_allclose(
        r.params[names],
        [-0.0295903865905, 0.00259077528179, 0.144551089148],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        r.std_errors[names],
        [0.0572992341096, 0.000581428394345, 0.195540249032],
        rtol=1e-6,
    )


@pytest.mark.parametrize("scale", [1e-3, 1e4])
def test_nb1_standard_errors_scale_with_the_regressor(reg, scale):
    """se(b / s) = se(b) / s; the numerical Hessian was off by 5e-5."""
    d = reg.assign(big2=reg["big"] / 100 * scale, big1=reg["big"] / 100)
    kw = dict(data=d, y="c", dispersion="constant")
    a = sp.nbreg(x=["z1", "big1"], **kw).std_errors
    b = sp.nbreg(x=["z1", "big2"], **kw).std_errors
    assert b["big2"] * scale == pytest.approx(a["big1"], rel=1e-7)
    assert b["z1"] == pytest.approx(a["z1"], rel=1e-7)


def test_nb1_hessian_is_the_derivative_of_the_scores():
    from statspai.regression._negbin import _nb1_scores_hessian

    rng = np.random.default_rng(3)
    X = np.column_stack([np.ones(40), rng.normal(size=40)])
    y = rng.poisson(3, 40) * rng.integers(1, 4, 40).astype(float)
    w, off = rng.uniform(0.5, 2, 40), np.zeros(40)
    for t in (0.3, -3.0):
        theta = np.array([1.2, 0.2, t])
        _, H = _nb1_scores_hessian(theta, y, X, off, w)
        for j in range(3):
            e = np.zeros(3)
            e[j] = 1e-3

            def total(step):
                return _nb1_scores_hessian(theta + step * e, y, X, off, w)[0].sum(0)

            # fourth-order central difference: truncation error ~1e-12
            d = (8 * (total(1) - total(-1)) - (total(2) - total(-2))) / 12e-3
            np.testing.assert_allclose(H[j], d, rtol=1e-8)


# --- callaway_santanna: ATT(g, t) cells of three and four units -----------

# group, time, att, se from R did 2.5.1
R_CELLS = [
    (3, 2, -1.505675, 0.326831402207),
    (3, 3, 2.687750, 0.398309588292),
    (3, 4, 3.223850, 0.946497781957),
    (3, 5, 2.506050, 0.591883731192),
    (4, 2, 0.382600, 0.729792025169),
    (4, 3, 0.678800, 0.720700875884),
    (4, 4, 1.129750, 0.407659822953),
    (4, 5, 1.002550, 0.114414755386),
]


def _cs(d: pd.DataFrame, **kw):
    kw = {"control_group": "notyettreated", "base_period": "varying", **kw}
    return sp.callaway_santanna(d, y="y", g="g", t="t", i="id", **kw)


@pytest.mark.parametrize("estimator", ["dr", "reg", "ipw"])
def test_cells_of_three_and_four_units_match_r_did(panel, estimator):
    """One and two treated units, two never-treated units: no cell has five."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = _cs(panel, estimator=estimator)
    got = r.detail[["group", "time", "att", "se"]].to_numpy(dtype=float)
    want = np.array(R_CELLS)
    np.testing.assert_array_equal(got[:, :2], want[:, :2])
    np.testing.assert_allclose(got[:, 2:], want[:, 2:], rtol=1e-9)
    assert r.estimate == pytest.approx(1.81175, rel=1e-9)
    assert r.se == pytest.approx(0.643430193685, rel=1e-9)
    assert not r.model_info.get("dropped_gt_cells")


def test_a_cell_of_two_units_has_no_standard_error(panel):
    """One treated and one comparison unit fit exactly: refused, not reported."""
    two = panel[panel["id"].isin([1, 4])]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(DataInsufficient, match="standard error"):
            _cs(two)
