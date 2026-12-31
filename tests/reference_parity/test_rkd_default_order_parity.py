"""``sp.rkd`` with no order given, against rdrobust with no order given.

R rdrobust 4.1.4 (``_generate_rkd_default_order.R``) and Stata rdrobust 11.1.1
(``.do`` of the same name) run ``deriv = 1, vce = hc1`` on two data sets:
``rd_iv_kink.csv``, and ``rkd_default_order.csv``, whose score has ties and
whose columns all have missing values, with text cluster ids. Sharp and fuzzy,
with and without clusters, three kernels, a given bandwidth, and orders 1 and 3
written out.

Tolerances. R: 1e-6 (observed 4e-9 at p = 1 and 2, 1.1e-7 at p = 3, a cubic
on a score with ties). Stata: release 11.1.1 multiplies a pilot bandwidth by
``1 + sqrt(eps)``. Against the default conventions that is up to 5.5e-5 on
these cells, sharp and fuzzy, and up to 2e-3 elsewhere
(``test_rkd_release_parity.py``), so it is compared with
``rdrobust_version="4.1.1"``, at 1e-6 (observed 7e-9, and 9.5e-8 at p = 3).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "rkd_default_order_R.json").read_text(encoding="utf-8"))
STATA = pd.read_csv(FX / "rkd_default_order_Stata.csv").set_index(["data", "cell"])
DATA = {
    "messy": (pd.read_csv(FX / "rkd_default_order.csv"), 0.25),
    "clean": (pd.read_csv(FX / "rd_iv_kink.csv"), 0.0),
}
HOW = {
    "auto": {},
    "p1": {"p": 1},
    "p3": {"p": 3},
    "h": {"h": 0.6},
    "epa": {"kernel": "epanechnikov"},
    "uni": {"kernel": "uniform"},
}
CELLS = [(d, c) for d in ("messy", "clean") for c in sorted(R[d])]


def _args(cell):
    design, vce, how = cell.split("_")
    kw = dict(HOW[how])
    if design == "fuzzy":
        kw["treatment"] = "t"
    if vce == "cluster":
        kw["cluster"] = "g"
    else:
        kw["vce"] = vce
    return kw


def _numbers(info):
    parts = [info["conventional"], info["robust"]]
    out = [[p[k] for p in parts] for k in ("estimate", "se", "pvalue")]
    return np.concatenate([*out, np.ravel([p["ci"] for p in parts])])


@pytest.mark.parametrize("data,cell", CELLS)
def test_rkd_is_rdrobust_of_R(data, cell):
    frame, c = DATA[data]
    ref = R[data][cell]
    fit = sp.rkd(frame, y="y", x="x", c=c, **_args(cell))
    want = np.concatenate([ref["coef"], ref["se"], ref["pv"], np.ravel(ref["ci"])])
    np.testing.assert_allclose(_numbers(fit.model_info), want, rtol=1e-6)
    np.testing.assert_allclose(
        [fit.model_info["bandwidth"], fit.model_info["bandwidth_b"]],
        [ref["h"], ref["b"]],
        rtol=1e-8,
    )
    np.testing.assert_allclose(
        [fit.estimate, fit.se, fit.pvalue, *fit.ci],
        [ref["coef"][1], ref["se"][1], ref["pv"][1], *ref["ci"][1]],
        rtol=1e-6,
    )
    if "treatment" not in _args(cell):
        # the two slopes that are printed, and their standard errors
        kink = fit.model_info["kink_outcome"]
        np.testing.assert_allclose(kink, ref["coef"][0], rtol=1e-6)


@pytest.mark.parametrize("data,cell", CELLS)
def test_rkd_is_rdrobust_of_Stata(data, cell):
    frame, c = DATA[data]
    ref = STATA.loc[(data, cell)]
    kw = _args(cell)
    # sp.rkd is this call (the equality), at the release of Stata's file
    same = dict(y="y", x="x", c=c, deriv=1, manipulation_test=False)
    same["vce"] = kw.pop("vce", "hc1")
    if "treatment" in kw:
        same["fuzzy"] = kw.pop("treatment")
    fit = sp.rdrobust(frame, **same, **kw, rdrobust_version="4.1.1")
    names = "conv robust se_conv se_robust pv_conv pv_robust ll_conv ul_conv"
    want = ref[(names + " ll_robust ul_robust").split()].astype(float)
    np.testing.assert_allclose(_numbers(fit.model_info), want, rtol=1e-6)
    ours = sp.rkd(frame, y="y", x="x", c=c, **_args(cell), rdrobust_version="4.1.1")
    np.testing.assert_array_equal(_numbers(ours.model_info), _numbers(fit.model_info))
    assert ours.model_info["polynomial_order"] == ref["p"]


def test_references_took_a_quadratic_when_no_order_was_given():
    for data in ("messy", "clean"):
        for cell, ref in R[data].items():
            order = {"p1": 1, "p3": 3}.get(cell.split("_")[2], 2)
            assert (ref["p"], ref["q"]) == (order, order + 1)
            row = STATA.loc[(data, cell)]
            assert (row["p"], row["q"]) == (order, order + 1)


@pytest.mark.parametrize("name", ["rkd", "kink"])
def test_the_rd_dispatcher_has_the_same_default(name):
    frame, c = DATA["clean"]
    ref = R["clean"]["fuzzy_hc1_auto"]
    fit = sp.rd(frame, y="y", x="x", c=c, method=name, treatment="t", vce="hc1")
    np.testing.assert_allclose(
        [fit.estimate, fit.se], [ref["coef"][1], ref["se"][1]], rtol=1e-6
    )


@pytest.mark.parametrize("factor", [2.0**14, 2.0**-14])
def test_slopes_do_not_depend_on_the_units_of_the_score(factor):
    """A score in dollars: the slopes that are printed came from ``Z'WZ`` in raw
    powers of the score, which a quadratic makes singular to working precision."""
    frame, _ = DATA["clean"]
    moved = frame.assign(x=frame["x"] * factor)
    for kw in ({}, {"treatment": "t"}, {"cluster": "g"}):
        a = sp.rkd(frame, y="y", x="x", **kw)
        b = sp.rkd(moved, y="y", x="x", **kw)
        np.testing.assert_allclose(b.detail["estimate"] * factor, a.detail["estimate"])
        np.testing.assert_allclose(b.detail["se"] * factor, a.detail["se"])


def test_order_one_and_two_on_a_known_kink():
    """An outcome without noise that is quadratic on each side: the slope
    rises by 0.8. The local quadratic returns it, the local line adds the
    curvature of the window."""
    x = np.linspace(-1, 1, 401)
    y = 0.5 * x + 0.8 * np.maximum(x, 0) + np.where(x >= 0, 0.9, 0.4) * x**2
    frame = pd.DataFrame({"x": x, "y": y})
    kw = dict(y="y", x="x", h=0.5, headline="conventional")
    two, one = sp.rkd(frame, **kw), sp.rkd(frame, p=1, **kw)
    assert two.estimate == pytest.approx(0.8, abs=1e-9)
    assert one.estimate - 0.8 > 0.3
