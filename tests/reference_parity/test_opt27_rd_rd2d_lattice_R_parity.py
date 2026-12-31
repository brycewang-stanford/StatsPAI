"""``sp.rd2d`` / ``sp.rd2d_bw`` on scores with many ties, against R ``rd2d``
1.0.1 (black box), one call per entry of ``opt27_rd_rd2d_lattice_cells.json``.

What the cells settle, each wrong in StatsPAI until 1.66.0:

* the sample size in the CER and kink rates counts distinct locations, or
  distinct distances to the point, unless ``masspoints="off"``;
* the ``bwcheck`` window of the fit is measured in standard deviations of the
  scores, with ``stdvars=False`` too;
* the bandwidth of the bias (``method="dpi"``) is at least the ``bwcheck``
  window;
* with ``fuzzy=`` and a derivative, the selector linearises the ratio of the
  derivative jumps, not of the level jumps.

The scores lie on multiples of 1/64, so distances and window edges are exact.
Tolerance 1e-8: closed forms, observed 1e-9 or better.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"


def _json(name):
    return json.loads((FX / name).read_text(encoding="utf-8"))


CELLS = _json("opt27_rd_rd2d_lattice_cells.json")
R = _json("opt27_rd_rd2d_lattice_R.json")
DATA = pd.read_csv(FX / "opt27_rd_rd2d_lattice.csv")
U = np.array([-0.75, -0.25, 0.0, 0.5, 1.0])
POINTS = np.column_stack([0.25 * U, U])
RTOL = 1e-8
MAIN = {
    "estimate.p": "estimate_p",
    "std.err.p": "std_err_p",
    "estimate.q": "estimate_q",
    "std.err.q": "std_err_q",
    "ci.lower": "ci_lower",
    "ci.upper": "ci_upper",
    "N.Co": "n_co",
    "N.Tr": "n_tr",
}
BANDWIDTHS = {
    "location": ("h01", "h02", "h11", "h12"),
    "distance": ("h0", "h1", "h0.rbc", "h1.rbc"),
}


def _call(function, approach, cell):
    options = dict(cell)
    if "tangvec" in options:
        options["tangvec"] = np.tile(options["tangvec"], (5, 1))
    for name in ("deriv", "kink_unknown"):
        if name in options:
            options[name] = tuple(options[name])
    where = dict(y="y", x1="x1", x2="x2", treatment="t", eval_points=POINTS)
    return function(DATA, approach=approach, **where, **options)


def _pairs(prefix=""):
    return [(a, n) for a in ("location", "distance") for n in CELLS[prefix + a]]


@pytest.mark.parametrize("approach, name", _pairs())
def test_effects(approach, name):
    table = _call(sp.rd2d, approach, CELLS[approach][name]).detail
    names = {**MAIN, **{k: k.replace(".", "_") for k in BANDWIDTHS[approach]}}
    for theirs, ours in names.items():
        want = np.array(R[approach][name][theirs], dtype=float)
        np.testing.assert_allclose(table[ours], want, rtol=RTOL, err_msg=ours)


@pytest.mark.parametrize("approach, name", _pairs("bw_"))
def test_bandwidths(approach, name):
    out = _call(sp.rd2d_bw, approach, CELLS["bw_" + approach][name])
    for column in out.columns[2:]:
        want = np.array(R["bw_" + approach][name][column], dtype=float)
        np.testing.assert_allclose(out[column], want, rtol=RTOL)


def test_fuzzy_separate_when_the_window_is_widened():
    """``fitmethod="separate"`` with ``fuzzy=`` when the bwcheck window widens
    the bandwidth. HC0 without clusters is the same for the two fit methods.
    ``rd2d`` 1.0.0 took the covariance of the two jumps from the bandwidth
    before widening (corrected in 1.0.1, rdpackages/rd2d#10)."""
    ref = {k: v["ratio"] for k, v in R["fuzzy_window"].items()}
    np.testing.assert_allclose(
        ref["separate"]["std.err.p"], ref["joint"]["std.err.p"], rtol=1e-12
    )
    where = dict(fuzzy="tk", h=0.3, vce="hc0")
    for name, more in (
        ("separate", dict(fitmethod="separate")),
        ("joint", dict(fitmethod="joint")),
        ("separate_nofloor", dict(fitmethod="separate", bwcheck=None)),
    ):
        ours = _call(sp.rd2d, "location", {**where, **more}).detail
        for col in ("estimate.p", "std.err.p", "estimate.q", "std.err.q"):
            np.testing.assert_allclose(
                ours[col.replace(".", "_")], ref[name][col], rtol=RTOL
            )
