"""Several cutoffs or boundary points, the kink design, and the options that
only shift, grid or rename something.

``_fixtures/_generate_opt27_rd_multi.R`` writes ``opt27_rd_multi_R.json``: R
rdmulti 2.0.0 and rdrobust 4.0.0 (black boxes) and, for the Gaussian kernel of
``sp.rdmc(cutoffs=)``, ``lm`` with ``sandwich::vcovHC(type = "HC1")``. The
data are ``option_values_rd.csv`` with missing outcomes. rdmulti 2.0.0 runs
the installed rdrobust, so the StatsPAI fits use ``rdrobust_version="4.0.0"``.
The rows of ``rdms_points_R.json`` and ``rdms_cumulative_R.json`` are the
older fixtures of ``sp.rdms``, read here through ``sp.geographic_rd``.

Tolerance 1e-8: the selected bandwidths enter every number (observed 1e-11).
The identities are exact up to the rounding of a shifted score.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"


def _json(name):
    return json.loads((FX / name).read_text(encoding="utf-8"))


R = _json("opt27_rd_multi_R.json")
V4 = dict(rdrobust_version="4.0.0")


def _data():
    d = pd.read_csv(FX / "option_values_rd.csv")
    i = np.arange(1, len(d) + 1)
    d.loc[i % 19 == 0, "y"] = np.nan
    d["w"] = 1 + (i % 4) / 2
    d["tr"] = ((d.x >= 0) & (d.x2 >= 0)).astype(int)
    return d


D = _data()


def _close(got, want, rtol=1e-8):
    np.testing.assert_allclose(
        np.asarray(got, dtype=float), np.asarray(want, dtype=float), rtol=rtol
    )


def _rows(result, ref):
    rows = pd.DataFrame(result.cutoff_results)
    _close(rows["estimate_conventional"], ref["conv"])
    _close(rows["estimate_robust"], ref["bc"])
    _close(np.square(rows["se_robust"]), ref["v"])
    _close(rows["bandwidth"], ref["h"])


# --- several cutoffs or boundary points ----------------------------------------
@pytest.mark.parametrize("function", ["rdmc", "multi_cutoff_rd"])
def test_shared_score_gaussian_kernel(function):
    fit = getattr(sp, function)(
        D, y="y", x="x", cutoffs=[-0.3, 0.2], bandwidth=0.25, kernel="gaussian"
    )
    got = [[row["estimate"], row["se"]] for row in fit.cutoff_results]
    _close(got, R["shared_gaussian"])


POINTS = {
    "cluster": dict(cluster="g", vce="cr1"),
    "covs": dict(covs=["z"]),
    "weights": dict(weights="w"),
    "hc2": dict(vce="hc2"),
}


@pytest.mark.parametrize("function", ["rdms", "geographic_rd"])
@pytest.mark.parametrize("cell", sorted(POINTS))
def test_boundary_points_with_columns_of_the_data(cell, function):
    """cluster=, covs= and weights= name columns that used to be lost on the
    way to the fit on the distance, which stopped the call."""
    call = dict(y="y", x1="x", x2="x2", treat="tr", **POINTS[cell], **V4)
    fn = getattr(sp, function)
    many = fn(D, cutoff1=[0, 0], cutoff2=[0.2, 0.5], **call)
    _rows(many, R["points"][cell])
    single = fn(D, cutoff1=0, cutoff2=0.5, **call)
    _close(single.estimate, R["points"][cell]["bc"][1])


CUMULATIVE = {
    "cluster": dict(cluster="g", vce="cr1"),
    "hc3_epa": dict(vce="hc3", kernel="epanechnikov"),
}


@pytest.mark.parametrize("cell", sorted(CUMULATIVE))
def test_cumulative_cutoffs(cell):
    fit = sp.rdms(D, y="y", x1="x", cutoff1=[-0.3, 0.2], **CUMULATIVE[cell], **V4)
    _rows(fit, R["cumulative"][cell])


UNIT = {
    "cluster": dict(cluster="g", vce="cr1"),
    "hc2_p2": dict(vce="hc2", p=2),
}


@pytest.mark.parametrize("cell", sorted(UNIT))
def test_unit_specific_cutoffs(cell):
    fit = sp.multi_cutoff_rd(D, y="y", x="x", cutoff_var="cut", **UNIT[cell], **V4)
    _rows(fit, R["unit"][cell])


def test_geographic_rd_pooled_distance():
    ref = _json("rdms_points_R.json")
    fit = sp.geographic_rd(
        pd.read_csv(FX / "rdms_points_design.csv"),
        y="y",
        x1="x1",
        x2="x2",
        treat="tr",
        cutoff1=ref["cutoff1"],
        cutoff2=ref["cutoff2"],
        xnorm="xnorm",
        **V4,
    )
    rows = pd.DataFrame(fit.cutoff_results)
    _close(rows["estimate_robust"], ref["coefs_rb"])
    _close(np.square(rows["se_robust"]), ref["var_rb"])
    _close(fit.pooled_estimate, ref["pooled_coef"])
    _close(fit.pooled_estimate_robust, ref["pooled_coef_rb"])


def test_geographic_rd_ranges():
    ref = _json("rdms_cumulative_R.json")
    fit = sp.geographic_rd(
        pd.read_csv(FX / "rdms_cumulative_design.csv"),
        y="y",
        x1="x",
        cutoff1=ref["cutoffs"],
        ranges=ref["ranges"],
        **V4,
    )
    rows = pd.DataFrame(fit.cutoff_results)
    _close(rows["estimate_robust"], ref["restricted"]["coefs_rb"])
    _close(np.square(rows["se_robust"]), ref["restricted"]["var_rb"])
    _close(rows["bandwidth"], ref["restricted"]["h"])


@pytest.mark.parametrize("options", [dict(h=0.3), dict(cluster="g"), dict(foo=1)])
def test_shared_score_refuses_the_options_of_rdrobust(options):
    # all of these used to be dropped without a word, a misspelling included
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="ignored") as err:
        sp.rdmc(D, y="y", x="x", cutoffs=[-0.3, 0.2], **options)
    assert "rdms" in err.value.recovery_hint


@pytest.mark.parametrize("function", [sp.rdpower, sp.rdsampsi])
def test_power_refuses_the_arguments_of_the_other_mode(function):
    data = dict(data=D, y="y", x="x")
    for options in (dict(h=0.3), dict(cluster="g")):
        with pytest.raises(sp.exceptions.MethodIncompatibility, match="no data="):
            function(tau=0.3, **options)
        function(tau=0.3, **data, **options)
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="var_left"):
        function(tau=0.3, var_left=2.0, **data)


def test_design_mode_sample_size_uses_each_side():
    """The variance of a side is 0.35 s^2 / (n h) (docstring); the sample size
    is the smallest that reaches the target. R rdsampsi() gives the same
    numbers: test_opt27_rd_power_R_parity.py."""
    design = dict(var_left=2.0, var_right=0.5, h_left=0.3, h_right=0.8)
    n = sp.rdsampsi(tau=0.25, target_power=0.9, ratio=1.4, **design).n_left

    def power(n_left):
        v = 0.35 * (2.0 / (n_left * 0.3) + 0.5 / (1.4 * n_left * 0.8))
        shift, z = 0.25 / np.sqrt(v), stats.norm.ppf(0.975)
        return stats.norm.sf(z - shift) + stats.norm.cdf(-z - shift)

    assert power(n) >= 0.9 > power(n - 1)


@pytest.mark.parametrize("k", [0, 1])
def test_interference_order_of_the_bias_correction(k):
    ref = R["own_score"][k]
    n = len(D)
    fit = sp.rd_interference(
        D,
        y="y",
        running="x",
        neighbors=[[(i + 1) % n] for i in range(n)],
        dependency=np.eye(n),
        estimator="robust",
        q=ref["q"],
        h=0.5,
        b=0.7,
        overall_indirect=False,
    )
    row = fit.estimates.loc["ov_direct"]
    _close([row["estimate"], row["se"]], [ref["est"], ref["se"]])


# --- sp.rkd ----------------------------------------------------------------------
RKD = {
    "auto": {},
    "h": dict(h=0.6),
    "cluster": dict(cluster="g"),
    "epa_p2": dict(kernel="epanechnikov", p=2, h=0.7),
}


@pytest.mark.parametrize("cell", sorted(RKD))
def test_rkd_at_a_cutoff(cell):
    ref = R["rkd"][cell]
    # sp.rkd fits a line unless told otherwise, R rdrobust(deriv=1) a quadratic
    fit = sp.rkd(D, y="y", x="x", c=0.1, **{"p": 2, **RKD[cell]})
    info = fit.model_info
    for part, k in (("conventional", 0), ("robust", 2)):
        got = [info[part]["estimate"], info[part]["se"]]
        _close(got, [ref["coef"][k], ref["se"][k]])
    _close([fit.estimate, fit.se], [ref["coef"][2], ref["se"][2]])


# --- a cutoff moved with the score, a grid written out ---------------------------
def _moved():
    """The score on a lattice of 2^-20, and the same score plus 2: the
    distances to the cutoff are the same floating-point numbers."""
    d = D.dropna(subset=["y"]).assign(x=lambda s: np.round(s.x * 2**20) / 2**20)
    return d, d.assign(x=d.x + 2.0)


def test_locrand_moves_with_the_cutoff():
    a, b = _moved()
    windows = [0.125, 0.25]
    s = sp.rdsensitivity(a, "y", "x", wlist=windows, n_perms=200, seed=5)
    t = sp.rdsensitivity(b, "y", "x", c=2.0, wlist=windows, n_perms=200, seed=5)
    pd.testing.assert_frame_equal(s, t)
    where = dict(gamma_list=[1.0, 1.25, 1.5], n_perms=100, seed=5)
    s = sp.rdrbounds(a, "y", "x", wl=-0.125, wr=0.125, **where)
    t = sp.rdrbounds(b, "y", "x", c=2.0, wl=1.875, wr=2.125, **where)
    pd.testing.assert_frame_equal(s, t)


def test_sensitivity_grid_is_a_list_of_windows():
    table = sp.rdsensitivity(D, "y", "x", nwindows=4, n_perms=50, seed=5)
    assert len(table) == 4 and table["window"].is_monotonic_increasing
    again = sp.rdsensitivity(
        D, "y", "x", wlist=table["window"].tolist(), n_perms=50, seed=5
    )
    pd.testing.assert_frame_equal(table, again)


# --- sp.rd_optimized ------------------------------------------------------------
def test_optimized_window_is_the_sample_of_the_window():
    d = D.dropna(subset=["y"])
    fixed = dict(M=2.0, sigma2=0.8)
    a = sp.rd_optimized(d, "y", "x", h=0.4, **fixed)
    b = sp.rd_optimized(d[d.x.abs() <= 0.4], "y", "x", h=0.4, **fixed)
    _close([a.estimate, a.se], [b.estimate, b.se], 1e-9)


def test_optimized_bins_converge_to_the_unbinned_programme():
    """Each unit its own support point against averages over bins: the
    difference vanishes with the bin width."""
    d = D.dropna(subset=["y"])
    fixed = dict(M=2.0, sigma2=0.8, h=0.6)
    exact = sp.rd_optimized(d, "y", "x", num_bins=None, **fixed)
    default = sp.rd_optimized(d, "y", "x", **fixed)
    assert (default.estimate, default.se) == (exact.estimate, exact.se)
    gaps = [
        abs(sp.rd_optimized(d, "y", "x", num_bins=k, **fixed).se / exact.se - 1)
        for k in (10, 40, 160)
    ]
    # observed 9e-3, 5e-3 and 5e-4 on this sample
    assert gaps[0] > gaps[1] > gaps[2] and gaps[2] < 1e-3


def test_optimized_cells_have_no_effect_and_say_so():
    d = D.dropna(subset=["y"])
    fixed = dict(M=2.0, sigma2=0.8, h=0.4)
    with pytest.warns(Warning, match="n_cells has no effect"):
        a = sp.rd_optimized(d, "y", "x", n_cells=7, **fixed)
    b = sp.rd_optimized(d, "y", "x", **fixed)
    assert (a.estimate, a.se) == (b.estimate, b.se)


# --- boundary points of sp.rd2d ---------------------------------------------------
def test_rd2d_grid_is_a_list_of_boundary_points():
    d = D.dropna(subset=["y"]).assign(tx=lambda s: (s.x >= 0).astype(int))
    call = dict(y="y", x1="x", x2="x2", treatment="tx")
    for function in (sp.rd2d, sp.boundary_rd):
        grid = function(d, n_eval=3, h=0.6, **call)
        points = grid.detail[["b1", "b2"]].to_numpy()
        assert points.shape == (3, 2)
        same = function(d, eval_points=points, h=0.6, **call)
        pd.testing.assert_frame_equal(grid.detail, same.detail)
    a = sp.rd2d_bw(d, n_eval=3, **call)
    b = sp.rd2d_bw(d, eval_points=points, **call)
    pd.testing.assert_frame_equal(pd.DataFrame(a), pd.DataFrame(b))
