"""RD option values against R: interval bandwidths and kernels of ``sp.rd2d``,
kernels of ``sp.rdmc`` / ``sp.rdms`` / ``sp.rd_diff_in_disc``, balance tests
of ``sp.rdwinselect``.

References (``_fixtures/_generate_option_values_rd_R.R``): rd2d 1.0.0,
rdmulti 2.0.0, rdlocrand 2.0, and ``lm`` with ``sandwich`` for the
difference in discontinuities. Same CSV bytes on both sides.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "option_values_rd_R.json").read_text(encoding="utf-8"))
RTOL = 1e-8


@pytest.fixture(scope="module")
def d():
    return pd.read_csv(FX / "option_values_rd.csv")


# --- sp.rd2d -------------------------------------------------------------
RD2D = {
    "icerrd": dict(bwselect="icerrd"),
    "scalebiascrct": dict(scalebiascrct=0.5),
    "epanechnikov": dict(kernel="epanechnikov"),
    "gaussian": dict(kernel="gaussian"),
}


@pytest.mark.parametrize("cell", sorted(RD2D))
@pytest.mark.parametrize("function", ["rd2d", "boundary_rd"])
def test_rd2d(cell, function):
    b = np.array([[u, 0.3 * u] for u in (-0.6, 0.0, 0.6)])
    out = getattr(sp, function)(
        pd.read_csv(FX / "rd_open_bd.csv"),
        y="y",
        x1="x1",
        x2="x2",
        treatment="t",
        eval_points=b,
        **RD2D[cell],
    ).detail
    for theirs, ref in R["rd2d"][cell].items():
        ours = theirs.replace(".", "_")
        np.testing.assert_allclose(out[ours], ref, rtol=RTOL, err_msg=ours)


# --- sp.rd_diff_in_disc --------------------------------------------------
@pytest.mark.parametrize("kernel", ["triangular", "uniform", "epanechnikov"])
@pytest.mark.parametrize("p", [1, 2])
def test_diff_in_disc(d, kernel, p):
    ref = R["diff_in_disc"][f"{kernel}_p{p}"]
    where = dict(y="y", x="x", post="post", h=0.5, kernel=kernel, p=p)
    for vce, key in (("robust", "hc1"), ("hc1", "hc1"), ("cluster g", "cluster")):
        fit = sp.rd_diff_in_disc(d, vce=vce, **where)
        assert fit.estimate == pytest.approx(ref["est"], rel=RTOL)
        assert fit.se == pytest.approx(ref[key], rel=RTOL)


# --- sp.rdwinselect ------------------------------------------------------
def _windows(d, **kw):
    return sp.rdwinselect(
        d,
        "x",
        covs=["z", "zm"],
        wmin=0.1,
        wstep=0.05,
        nwindows=5,
        approx=True,
        **kw,
    )


@pytest.mark.parametrize("dropmissing", [False, True])
def test_window_selection(d, dropmissing):
    ref = R["rdwinselect"]["dropmissing" if dropmissing else "uniform"]["results"]
    ref = np.array(ref, dtype=float)
    out = _windows(d, dropmissing=dropmissing)
    np.testing.assert_allclose(out["p_value"], ref[:, 0], rtol=1e-9)
    np.testing.assert_allclose(out["binom_pvalue"], ref[:, 2], rtol=1e-9)
    np.testing.assert_array_equal(out["n_left"], ref[:, 3])
    np.testing.assert_array_equal(out["n_right"], ref[:, 4])


@pytest.mark.parametrize("dropmissing", [False, True])
def test_windows_grown_by_observations(d, dropmissing):
    # incomplete rows count towards the windows unless they are dropped
    # first, so the two settings end at different windows
    cell = "by_count_dropmissing" if dropmissing else "by_count"
    ref = np.array(R["rdwinselect"][cell]["results"], dtype=float)
    out = sp.rdwinselect(
        d,
        "x",
        covs=["z", "zm"],
        obsmin=20,
        wobs=8,
        nwindows=5,
        approx=True,
        dropmissing=dropmissing,
    )
    np.testing.assert_allclose(out["p_value"], ref[:, 0], rtol=1e-9)
    np.testing.assert_array_equal(out["n_left"], ref[:, 3])
    np.testing.assert_allclose(out["window_left"], ref[:, 5], rtol=1e-12)
    np.testing.assert_allclose(out["window_right"], ref[:, 6], rtol=1e-12)


@pytest.mark.parametrize("kernel", ["epanechnikov", "triangular"])
def test_window_selection_kernel(d, kernel):
    ref = np.array(R["rdwinselect"][kernel], dtype=float)
    out = _windows(d, kernel=kernel)
    np.testing.assert_allclose(out["p_value"], ref.min(axis=1), rtol=1e-9)


@pytest.mark.parametrize("kernel", ["epanechnikov", "uniform"])
def test_window_selection_linear(d, kernel):
    # rdlocrand 2.0 uses HC2 (3.0, and sp's default, HC3)
    ref = np.array(R["rdwinselect"][kernel + "_p1"], dtype=float)
    out = _windows(d, kernel=kernel, p=1, vce="hc2")
    np.testing.assert_allclose(out["p_value"], ref.min(axis=1), rtol=1e-9)


# --- sp.rdmc / sp.rdms ---------------------------------------------------
KERNELS = {"triangular": "tri", "uniform": "uni", "epanechnikov": "epa"}


def _cells(result):
    rows = result.cutoff_results
    return (
        [r["estimate_robust"] if "estimate_robust" in r else r for r in rows],
        [r["se_robust"] for r in rows],
    )


@pytest.mark.parametrize("kernel", sorted(KERNELS))
@pytest.mark.parametrize("function", ["rdmc", "multi_cutoff_rd"])
def test_multi_cutoff(d, kernel, function):
    ref = R["rdmulti"][KERNELS[kernel]]
    fit = getattr(sp, function)(
        d, y="y", x="x", cutoff_var="cut", bandwidth=0.4, kernel=kernel
    )
    est, se = _cells(fit)
    np.testing.assert_allclose(est, ref["mc_b"][:2], rtol=RTOL)
    np.testing.assert_allclose(np.square(se), ref["mc_v"][:2], rtol=RTOL)


@pytest.mark.parametrize("kernel", sorted(KERNELS))
@pytest.mark.parametrize("function", ["rdms", "geographic_rd"])
def test_two_scores(d, kernel, function):
    ref = R["rdmulti"][KERNELS[kernel]]
    fit = getattr(sp, function)(
        d.assign(tr=((d.x >= 0) & (d.x2 >= 0)).astype(int)),
        y="y",
        x1="x",
        x2="x2",
        cutoff1=[0, 0],
        cutoff2=[0.2, 0.5],
        treat="tr",
        bandwidth=0.6,
        kernel=kernel,
    )
    est, se = _cells(fit)
    np.testing.assert_allclose(est, ref["two_b"][:2], rtol=RTOL)
    np.testing.assert_allclose(np.square(se), ref["two_v"][:2], rtol=RTOL)
