"""First stages of deficient rank: unit effects next to state x year effects.

``sp.gardner_did(fe=)`` against R did2s 1.2.1 and ``sp.did_imputation(fe=)``
against Stata 18 ``did_imputation``
(``_fixtures/_generate_opt27_did_first_stage_R.R`` and ``..._Stata.do``).

In every state the unit dummies and the state-year dummies add up to the same
column. A sparse LU of the normal equations did not always stop there: with
weights a pivot of 1e-16 passed for a number. Until 1.66 the standard error of
``did_imputation`` was 5% off with ``w1`` and 2.4 times too large with ``w3``
of this panel, and the estimate of ``gardner_did`` was wrong for one weight
column in three on a similar one (2.72 for 0.988), all without a warning.

Second, every level can have an untreated row and Y(0) still be unknown, when
no chain of untreated rows links the levels, or when a covariate starts to
vary with treatment. Stata stops with return code 481.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import statspai as sp
from statspai.did._normal_equations import identified_rows, solve_normal_equations
from statspai.exceptions import DataInsufficient, MethodIncompatibility

pytestmark = pytest.mark.filterwarnings("ignore::statspai.exceptions.AssumptionWarning")
FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "opt27_did_first_stage_R.json").read_text(encoding="utf-8"))
STATA = pd.read_csv(FX / "opt27_did_first_stage_Stata.csv").set_index("key")
WEIGHTS = [f"w{k}" for k in range(1, 7)]
CELLS = ["id", "state#year"]
DROPS = "ignore:.*dropped .* treated observation"


@pytest.fixture(scope="module")
def panel():
    return pd.read_csv(FX / "opt27_did_first_stage_panel.csv")


@pytest.fixture(scope="module")
def unlinked():
    return pd.read_csv(FX / "opt27_did_unlinked_panel.csv")


def _two_stage(data, **kw):
    kw = {"treat": "d", "fe": CELLS, "controls": ["x1"], "cluster": "state", **kw}
    return sp.gardner_did(data, "y", **kw)


def _impute(data, **kw):
    kw = {"fe": CELLS, "controls": ["x1"], "cluster": "state", **kw}
    return sp.did_imputation(data, "y", "id", "year", "g", parity="stata", **kw)


@pytest.mark.filterwarnings(DROPS)
@pytest.mark.parametrize("key", [*WEIGHTS, "unweighted", "late"])
def test_two_stage_matches_did2s(panel, key):
    options = {
        "unweighted": dict(cluster="id"),
        # collinear with the unit effects among the untreated: left out by both
        "late": dict(controls=["late", "x1"], weights="w1"),
    }.get(key, dict(weights=key))
    fit = _two_stage(panel, **options)
    assert fit.n_obs == R[key]["n"]
    # linear algebra on both sides, fixest to 3e-12 (seen: 2e-13)
    np.testing.assert_allclose(
        [fit.estimate, fit.se], [R[key]["b"], R[key]["se"]], rtol=1e-9
    )


@pytest.mark.filterwarnings(DROPS)
@pytest.mark.parametrize("key", WEIGHTS)
def test_imputation_matches_stata(panel, key):
    fit = _impute(panel, weights=key, autosample=True)
    ref = STATA.loc[key]
    assert (fit.n_obs, ref["rc"]) == (ref["n"], 0)
    # reghdfe stops at 1e-8, which did_imputation fixes (seen: 4e-8)
    np.testing.assert_allclose([fit.estimate, fit.se], ref[["b", "se"]], rtol=1e-6)


@pytest.mark.filterwarnings(DROPS)
def test_two_stage_on_many_weights_equals_the_dense_fit(panel):
    """Whether the LU fails depends on the last bits of the weights."""
    cell = panel["state"].astype(str) + "_" + panel["year"].astype(str)
    seen = cell.isin(cell[panel["d"] == 0]) & panel["id"].isin(
        panel.loc[panel["d"] == 0, "id"]
    )
    kept = panel[seen]
    dense = np.column_stack(
        [pd.get_dummies(kept["id"]), pd.get_dummies(cell[seen]), kept["x1"]]
    ).astype(float)
    y, un = kept["y"].to_numpy(), (kept["d"] == 0).to_numpy()
    for seed in range(12):
        w = np.random.default_rng(seed).uniform(0.2, 3, len(panel))
        root = np.sqrt(w[seen.to_numpy()])
        coef = np.linalg.lstsq(
            dense[un] * root[un, None], y[un] * root[un], rcond=1e-11
        )[0]
        want = np.average((y - dense @ coef)[~un], weights=root[~un] ** 2)
        fit = _two_stage(panel.assign(w=w), weights="w", vce="none")
        assert fit.estimate == pytest.approx(want, rel=1e-10)


def test_unlinked_rows_are_left_out_of_the_two_stage_effect(unlinked):
    kw = dict(fe=["id", "m#year"], controls=[], cluster="id")
    with pytest.warns(UserWarning, match="dropped 25 of 145 treated .* no chain"):
        fit = _two_stage(unlinked, **kw)
    ref = R["unlinked_removed"]
    np.testing.assert_allclose([fit.estimate, fit.se], [ref["b"], ref["se"]], rtol=1e-9)
    assert fit.n_obs == ref["n"] == R["unlinked_kept"]["n"] - 25
    # the two-way form, on the one market where nothing is identified
    with pytest.raises(DataInsufficient, match="no effect is"):
        sp.gardner_did(
            unlinked[unlinked["m"] == 1],
            "y",
            group="id",
            time="year",
            first_treat="g",
        )


@pytest.mark.parametrize("key", ["unlinked", "unlinked_auto", "unlinked_alone", "late"])
def test_imputation_stops_where_stata_does(panel, unlinked, key):
    assert STATA.loc[key, "rc"] == 481
    cells = dict(fe=["id", "m#year"], controls=None, cluster="id")
    data, kw = {
        "unlinked": (unlinked, cells),
        "unlinked_auto": (unlinked, dict(cells, autosample=True)),
        "unlinked_alone": (unlinked[unlinked["m"] == 1], dict(cells, fe=None)),
        "late": (panel, dict(fe=None, controls=["late", "x1"], weights="w1")),
    }[key]
    with pytest.raises(MethodIncompatibility, match="not identified"):
        _impute(data, **kw)


def test_a_full_rank_design_with_a_large_slope_is_identified(panel):
    """Slopes on the calendar year beside unit effects are nearly collinear
    (one minus R-squared is 1e-6 and below), not collinear."""
    long = panel[panel.groupby("id")["d"].transform(lambda d: (d == 0).sum()) >= 3]
    fits = [
        _impute(
            long.assign(trend=long["year"] - shift),
            fe=None,
            unit_covariates=["trend"],
        )
        for shift in (0, 2006)
    ]
    assert fits[0].estimate == pytest.approx(fits[1].estimate, rel=1e-5)
    assert fits[0].se == pytest.approx(fits[1].se, rel=1e-5)


def test_solver_and_rank_on_a_design_with_known_null_space():
    rng = np.random.default_rng(0)
    group, item = np.repeat(np.arange(4), 30), rng.integers(0, 5, 120)
    dummies = np.column_stack(
        [np.eye(4)[group], np.eye(5)[item], np.eye(2)[(item > 2).astype(int)]]
    )
    a = dummies * np.sqrt(rng.uniform(0.2, 3, 120))[:, None]
    y = rng.normal(size=120)
    x = solve_normal_equations(sparse.csc_matrix(a.T @ a), a.T @ y)
    np.testing.assert_allclose(
        a @ x, a @ np.linalg.lstsq(a, y, rcond=None)[0], atol=1e-12
    )
    probe = np.vstack([dummies[:3], np.eye(11)[[0]], np.ones((1, 11))])
    known = identified_rows(sparse.csr_matrix(a), sparse.csr_matrix(probe))
    assert known.tolist() == [True] * 3 + [False] * 2


def test_bootstrap_keeps_columns_that_start_with_an_underscore(panel):
    kw = dict(vce="bootstrap", n_boot=15, boot_seed=2, fe=None)
    plain = _impute(panel, weights="w1", **kw)
    named = panel.rename(columns={"w1": "_w1", "x1": "_x1"})
    fit = _impute(named, weights="_w1", **{**kw, "controls": ["_x1"]})
    assert (fit.estimate, fit.se) == (plain.estimate, plain.se)


@pytest.mark.filterwarnings(DROPS)
@pytest.mark.parametrize("level", [1e2, 1e5, 1e8])
def test_the_level_of_a_covariate_changes_nothing(panel, level):
    """The fixed effects take it up. A covariate whose mean is 1e5 times its
    variation must not pass for one that is collinear with them."""
    moved = panel.assign(x1=panel["x1"] + level * (1 + panel["id"] % 3))
    ref = R["w1"]
    fit = _two_stage(moved, weights="w1")
    # x1 has one decimal; at 1e8 it keeps eight digits of its variation
    np.testing.assert_allclose([fit.estimate, fit.se], [ref["b"], ref["se"]], rtol=1e-7)
    for kw in (dict(weights="w3"), dict(fe=None)):
        a = _impute(panel, autosample=True, **kw)
        b = _impute(moved, autosample=True, **kw)
        np.testing.assert_allclose([b.estimate, b.se], [a.estimate, a.se], rtol=1e-7)


@pytest.mark.filterwarnings(DROPS)
def test_a_covariate_constant_within_the_unit_drops_out(panel):
    draws = np.random.default_rng(3).normal(1e3, 1, 5001)
    fixed = panel.assign(z=draws[panel["id"]])
    for call in (_two_stage, _impute):
        kw = {} if call is _two_stage else {"autosample": True}
        for fe in (CELLS, ["id", "year"]):
            with_z = call(fixed, controls=["x1", "z"], weights="w2", fe=fe, **kw)
            without = call(fixed, controls=["x1"], weights="w2", fe=fe, **kw)
            np.testing.assert_allclose(
                [with_z.estimate, with_z.se], [without.estimate, without.se], rtol=1e-9
            )
