"""``sp.rdplot`` and ``sp.rdplotdensity``: options against R.

* the numbers of ``sp.rdplot`` for every call of ``rdplot_R.json`` (R rdrobust
  4.0.0), this time through the public function: cutoff, kernel, bin rule,
  mass-point rule, interval level;
* the band around the polynomial, a StatsPAI addition: ``lm`` on each side,
  with HC1 or CR1 from ``sandwich`` when the kernel is not uniform or the
  rows are clustered (``_generate_opt27_rd_plots.R``; composed of standard
  commands, as rdrobust draws no band);
* ``sp.rdplotdensity`` at other cutoffs, orders and bandwidths against
  ``rddensity::rdplotdensity`` (rddensity 2.6, lpdensity 2.5).
"""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

import statspai as sp

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "opt27_rd_plots_R.json").read_text(encoding="utf-8"))
CASES = json.loads((FX / "rdplot_R.json").read_text(encoding="utf-8"))["cases"]
CONT = pd.read_csv(FX / "rdplot_cont.csv")
CONT["g"] = (np.arange(1, len(CONT) + 1) * 7) % 40
DATA = {"cont": CONT, "mass": pd.read_csv(FX / "rdplot_mass.csv")}
DATA["qs"] = pd.read_csv(FX / "rdplot_qs.csv")
KERNEL = {"uni": "uniform", "tri": "triangular", "epa": "epanechnikov"}
Z = 1.959963984540054


# --- the numbers behind the plot -------------------------------------------
PUBLIC = [k for k, v in CASES.items() if "error" not in v and "scale" not in v["args"]]


@pytest.mark.parametrize("key", PUBLIC)
def test_rdplot(key):
    ref = CASES[key]
    a = dict(ref["args"])
    if "kernel" in a:
        a["kernel"] = KERNEL[a["kernel"]]
    if "ci" in a:
        a["ci_level"] = a.pop("ci") / 100
    if "covs" in a:
        a["covs"] = list(np.atleast_1d(a["covs"]))
    for name in ("h", "nbins"):
        if isinstance(a.get(name), list):
            a[name] = tuple(a[name])
    fig, _ = sp.rdplot(DATA[ref["data"]], "y", "x", parity="r", **a)
    plt.close(fig)
    out = fig.rdplot_data
    np.testing.assert_array_equal(out["J"], ref["J"])
    # R puts an observation at the last edge into a bin of its own; see
    # test_rdplot_R_parity.py, which compares the merged row too
    theirs = {
        k: np.array([np.nan if v is None else v for v in np.atleast_1d(x)], dtype=float)
        for k, x in ref["vars_bins"].items()
        if k.startswith("rdplot")
    }
    extra = np.isnan(theirs["rdplot_mean_bin"])
    keep = np.flatnonzero(~extra)[: -1 if extra.any() else None]
    for column in ("mean_x", "mean_y", "se_y", "ci_l", "ci_r"):
        got = out["vars_bins"]["rdplot_" + column][keep]
        want = theirs["rdplot_" + column][keep]
        # some interval ends lie near zero: relative to the largest of a column
        scale = np.abs(want).max()
        np.testing.assert_allclose(got / scale, want / scale, atol=1e-9)


# --- the band ----------------------------------------------------------------
BAND = {
    "default": {},
    "h": dict(p=2, h=0.4),
    "weights": dict(p=2, weights="w"),
    "triangular": dict(kernel="triangular"),
    "epanechnikov_h": dict(p=1, h=0.4, kernel="epanechnikov"),
    "triangular_weights": dict(c=0.2, p=2, h=0.5, kernel="triangular", weights="w"),
    "cluster": dict(p=2, h=0.6, cluster="g"),
    "cluster_triangular": dict(p=1, h=0.5, kernel="triangular", cluster="g"),
}


def _band(fig):
    """(lower, upper) of the two shaded areas at the grid points of ``at``."""
    out = []
    for area in fig.axes[0].collections:
        v = area.get_paths()[0].vertices
        if len(v) > 1000:  # start, 500 lower, end, 500 upper backwards, close
            low, high = v[1:501, 1], v[502:1002, 1][::-1]
            out.append((low[[0, 99, 249, 399, 499]], high[[0, 99, 249, 399, 499]]))
    assert len(out) == 2
    return out


@pytest.mark.parametrize("shift", [0, 2000])
@pytest.mark.parametrize("cell", sorted(BAND))
def test_band_of_rdplot(cell, shift):
    # a score such as a year has the same band as its distance to the cutoff;
    # 2000 leaves 13 digits of x
    options = dict(BAND[cell])
    options["c"] = options.get("c", 0) + shift
    fig, _ = sp.rdplot(CONT.assign(x=CONT.x + shift), "y", "x", **options)
    plt.close(fig)
    rtol = 1e-8 if shift == 0 else 1e-6
    for side, (low, high) in zip(("left", "right"), _band(fig)):
        ref = R["band"][cell][side]
        fit, se = np.array(ref["fit"]), np.array(ref["se"])
        half = fig.rdplot_data["vars_poly"]["rdplot_x"].reshape(2, 500)
        grid = half[int(side == "right"), [0, 99, 249, 399, 499]] - shift
        np.testing.assert_allclose(grid, ref["grid"], atol=1e-12)
        np.testing.assert_allclose((high - low) / 2 / Z, se, rtol=rtol)
        np.testing.assert_allclose(((high + low) / 2 - fit) / se, 0, atol=rtol)


def test_band_level():
    # the level only scales the band
    a, b = (sp.rdplot(CONT, "y", "x", ci_level=v)[0] for v in (0.95, 0.8))
    plt.close("all")
    for (lo, hi), (lo8, hi8) in zip(_band(a), _band(b)):
        np.testing.assert_allclose((hi8 - lo8) / (hi - lo), 1.2815515655446004 / Z)


# --- sp.rdplotdensity ----------------------------------------------------------
DENSITY = {
    "p1": ("cont", dict(p=1)),
    "p3_c": ("cont", dict(p=3, c=0.2)),
    "p4": ("cont", dict(p=4)),
    "mass_c": ("mass", dict(c=0.1)),
    "h_pair": ("cont", dict(h=(0.3, 0.5))),
    "h_one_p1": ("cont", dict(h=0.4, p=1, c=-0.1)),
}


@pytest.mark.parametrize("cell", sorted(DENSITY))
def test_rdplotdensity(cell):
    name, options = DENSITY[cell]
    fig, _ = sp.rdplotdensity(DATA[name], "x", n_grid=12, nbins=17, **options)
    plt.close(fig)
    out, ref = fig.rdplotdensity_data, R["density"][cell]
    np.testing.assert_allclose(out["h"], ref["h"], rtol=1e-8)
    for side, est in (("left", out["Estl"]), ("right", out["Estr"])):
        for column, theirs in ref[side].items():
            want = np.array(theirs, dtype=float)
            # a density near zero at the edge of the data has a large
            # relative rounding error
            atol = 0 if column in ("grid", "bw", "nh") else 1e-8 * np.abs(want).max()
            np.testing.assert_allclose(est[column], want, rtol=1e-8, atol=atol)
