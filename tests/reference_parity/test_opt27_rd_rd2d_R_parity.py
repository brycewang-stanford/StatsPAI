"""Option values of ``sp.rd2d`` / ``sp.boundary_rd`` / ``sp.rd2d_bw`` against
R ``rd2d`` 1.0.0, one call per entry of ``opt27_rd_rd2d_cells.json``.

The same file drives the R side (``_fixtures/_generate_opt27_rd_rd2d.R``).
Compared: the estimates, standard errors, t, p, intervals, bandwidths and
effective sample sizes of every boundary point, and R's equally weighted
average over the points (``summary(fit, WBATE =)``), our headline.
Tolerance 1e-8: closed forms; the largest difference seen is 1.4e-10, in
p-values of order 1e-40.

A missing cluster: ``rd2d()`` drops the row and so does StatsPAI in both
approaches; ``rd2d.distance()`` keeps such rows as one more cluster
(``test_missing_cluster``), so R is given the complete rows there.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"
CELLS = json.loads((FX / "opt27_rd_rd2d_cells.json").read_text(encoding="utf-8"))
R = json.loads((FX / "opt27_rd_rd2d_R.json").read_text(encoding="utf-8"))
RTOL = 1e-8
POINTS = np.array([[u, 0.3 * u] for u in (-0.6, -0.3, 0.0, 0.3, 0.6)])
MAIN = {
    "estimate.p": "estimate_p",
    "std.err.p": "std_err_p",
    "estimate.q": "estimate_q",
    "std.err.q": "std_err_q",
    "t.value": "t_value",
    "p.value": "p_value",
    "ci.lower": "ci_lower",
    "ci.upper": "ci_upper",
    "N.Co": "n_co",
    "N.Tr": "n_tr",
}
BANDWIDTHS = {
    "location": {k: k for k in ("h01", "h02", "h11", "h12")},
    "distance": {"h0": "h0", "h1": "h1", "h0.rbc": "h0_rbc", "h1.rbc": "h1_rbc"},
}


def _num(values):
    values = np.atleast_1d(values)
    return np.array([np.nan if v == "NA" else float(v) for v in values])


@pytest.fixture(scope="module")
def data():
    full = pd.read_csv(FX / "rd_open_bd.csv")
    missing = full.astype(float)
    i = np.arange(1, len(full) + 1)
    missing.loc[i % 17 == 0, ["y", "yf"]] = np.nan
    missing.loc[i % 23 == 0, "x1"] = np.nan
    missing.loc[i % 29 == 0, ["g", "takeup"]] = np.nan
    mass = pd.read_csv(FX / "rd_open_bd_mass.csv")
    return {"full": full, "mass": mass, "missing": missing}


def _call(function, data, approach, cell):
    options = dict(cell)
    frame = data[options.pop("data", "full")]
    points = POINTS[[2]] if options.pop("points", None) else POINTS
    if approach == "location" and "h" in options and np.ndim(options["h"]):
        options["h"] = np.tile(options["h"], (len(points), 1))
    options.setdefault("y", "y")
    where = dict(x1="x1", x2="x2", treatment="t", eval_points=points)
    return function(frame, approach=approach, **where, **options)


def _pairs(prefix=""):
    return [(a, n) for a in ("location", "distance") for n in CELLS[prefix + a]]


@pytest.mark.parametrize("approach, name", _pairs())
def test_effects(data, approach, name):
    fit = _call(sp.rd2d, data, approach, CELLS[approach][name])
    ref = R[approach][name]
    for theirs, ours in {**MAIN, **BANDWIDTHS[approach]}.items():
        np.testing.assert_allclose(
            fit.detail[ours],
            _num(ref["main"][theirs]),
            rtol=RTOL,
            atol=1e-300,
            err_msg=ours,
        )
    average = {k: _num(v)[0] for k, v in ref["average"].items()}
    assert fit.estimate == pytest.approx(average["estimate.q"], rel=RTOL)
    assert fit.se == pytest.approx(average["std.err.q"], rel=RTOL)
    assert fit.pvalue == pytest.approx(average["p.value"], rel=RTOL, abs=1e-300)
    assert fit.ci[0] == pytest.approx(average["ci.lower"], rel=RTOL)
    assert fit.ci[1] == pytest.approx(average["ci.upper"], rel=RTOL)


@pytest.mark.parametrize("approach, name", _pairs("bw_"))
def test_bandwidths(data, approach, name):
    out = _call(sp.rd2d_bw, data, approach, CELLS["bw_" + approach][name])
    for column in out.columns[2:]:
        np.testing.assert_allclose(
            out[column], _num(R["bw_" + approach][name][column]), rtol=RTOL
        )


@pytest.mark.parametrize("name", ["side_left", "mass_off_nofloor", "fuzzy_itt"])
def test_boundary_rd_is_the_same_function(data, name):
    a = _call(sp.boundary_rd, data, "location", CELLS["location"][name])
    b = _call(sp.rd2d, data, "location", CELLS["location"][name])
    pd.testing.assert_frame_equal(a.detail, b.detail)


def test_missing_cluster():
    pooled = R["missing_cluster"]
    np.testing.assert_array_equal(pooled["missing"], pooled["new_id"])


# --- approach="pooled" is sp.rdrobust on the signed distance ----------------
@pytest.mark.parametrize(
    "options",
    [
        dict(vce="hc0"),
        dict(vce="hc3", kernel="uniform", p=2),
        dict(vce="hc2", bwselect="certwo", q=3),
        dict(h=0.4, vce="hc1", fuzzy="takeup"),
        dict(h=(0.4, 0.6), kernel="epanechnikov"),
        dict(scaleregul=0, bwcheck=40, masspoints="off"),
        dict(masspoints="check"),
        dict(cluster="g", vce="hc2", alpha=0.1),
    ],
    ids=str,
)
def test_pooled(data, options):
    # boundary x1 = 0 on the lattice: the distances are exact and tied; two
    # control rows lie on the boundary itself and stay controls
    frame = data["mass"].copy()
    frame["t"] = (frame.x1 >= 0).astype(int)
    frame.loc[np.flatnonzero(frame.x1 == 0)[:2], "t"] = 0
    a = sp.rd2d(frame, "y", "x1", "x2", "t", approach="pooled", **options)
    d = np.where(frame.t == 1, np.abs(frame.x1), -np.maximum(np.abs(frame.x1), 1e-300))
    b = sp.rdrobust(frame.assign(d=d), "y", "d", **options)
    for name in ("estimate", "se", "pvalue", "ci"):
        assert getattr(a, name) == pytest.approx(getattr(b, name), rel=1e-12)


def test_pooled_along_a_line(data):
    frame, line = data["full"], lambda v: 0.3 * v
    where = dict(x1="x1", x2="x2", treatment="t", boundary=line)
    a = sp.rd2d(frame, "y", approach="pooled", vce="hc3", **where)
    d = np.abs(frame.x2 - 0.3 * frame.x1) / np.sqrt(1.09) * (2 * frame.t - 1)
    b = sp.rdrobust(frame.assign(d=d), "y", "d", vce="hc3")
    assert a.estimate == pytest.approx(b.estimate, rel=1e-9)
    assert a.se == pytest.approx(b.se, rel=1e-9)


@pytest.mark.parametrize(
    "approach, options, word",
    [
        ("pooled", dict(bwparam="itt"), "bwparam"),
        ("pooled", dict(side="left"), "side"),
        ("pooled", dict(n_eval=3), "n_eval"),
        ("location", dict(kink_unknown=True), "kink_unknown"),
        ("location", dict(cqt=0.3), "cqt"),
        ("distance", dict(kernel_type="rad"), "kernel_type"),
        ("distance", dict(stdvars=False), "stdvars"),
    ],
)
def test_an_option_the_approach_does_not_use_is_refused(data, approach, options, word):
    where = dict(y="y", x1="x1", x2="x2", treatment="t", approach=approach)
    with pytest.raises(MethodIncompatibility, match=word) as error:
        sp.rd2d(data["full"], **where, **options)
    assert error.value.recovery_hint


@pytest.mark.parametrize("options", [dict(kernel="gaussian"), dict(bwselect="imserd")])
def test_pooled_has_the_kernels_and_selectors_of_rdrobust(data, options):
    where = dict(y="y", x1="x1", x2="x2", treatment="t", approach="pooled")
    with pytest.raises(MethodIncompatibility):
        sp.rd2d(data["full"], **where, **options)


@pytest.mark.parametrize("approach", ["location", "distance"])
def test_the_defaults_have_a_name(data, approach):
    """``vce=None`` is R's "hc1" and ``masspoints=None`` its "check"."""
    plain = _call(sp.boundary_rd, data, approach, {})
    for function in (sp.boundary_rd, sp.rd2d):
        named = _call(function, data, approach, {"vce": "hc1", "masspoints": "check"})
        assert (named.estimate, named.se) == (plain.estimate, plain.se)
        assert tuple(named.ci) == tuple(plain.ci)
