"""Nearest-neighbour distances on the score as supplied, against rdrobust 4.0.0.

On a grid, the distances from a value to its neighbours on the left and on
the right are equal in exact arithmetic, and whether the two are *tied* in
floating point depends on the numbers they are computed from: ``x_j - x_i``
and ``(x_j - c) - (x_i - c)`` can differ in the last bit. R ``rdrobust``
4.0.0 measures them on the score it is given, so ``rdrobust(y, x, c = 75)``
and ``rdrobust(y, x - 75)`` are different numbers on a score with ties
(here ``h`` is 1e-4 apart). Through 1.56.0 ``sp.rdrobust`` centred the score
first and returned the second number for both calls.

``rdmulti`` 2.0.0 hands ``rdrobust`` the centred score, so ``sp.rdmc`` and
``sp.rdms`` do the same.

Fixture and reference numbers: ``_fixtures/_generate_rd_nn_score_scale_R.R``.
Every column of the CSV is an integer and both languages divide by the same
power of ten, so they fit the same doubles. Tolerance: rel 1e-8, a hundred
times inside the Track A budget (every number here agrees to 3e-9).
"""

from __future__ import annotations

import json
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = pathlib.Path(__file__).parent / "_fixtures"
RTOL = 1e-8
C = 75.0


@pytest.fixture(scope="module")
def rjson():
    path = _FIX / "rd_nn_score_scale_R.json"
    if not path.exists():  # pragma: no cover
        pytest.skip("run _generate_rd_nn_score_scale_R.R first")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def df():
    raw = pd.read_csv(_FIX / "rd_nn_score_scale.csv")
    x = raw["x_milli"].to_numpy(dtype=float) / 1000.0
    return pd.DataFrame(
        {
            "y": raw["y_micro"].to_numpy(dtype=float) / 1e6,
            "x": x,
            "xc": x - C,
            "t": raw["t"].to_numpy(dtype=float),
            "z": raw["z_micro"].to_numpy(dtype=float) / 1e6,
            "g": raw["g"].to_numpy(dtype=float),
        }
    )


#: The details this file pins were removed in 4.1.0.
RELEASE = "4.0.0"

SPECS = {
    "sharp": {},
    "fuzzy": dict(fuzzy="t"),
    "covs": dict(covs=["z"]),
    "fuzzy_covs": dict(fuzzy="t", covs=["z"]),
    "epanechnikov": dict(kernel="epanechnikov"),
    "p2": dict(p=2),
    "msetwo": dict(bwselect="msetwo"),
    "cerrd": dict(bwselect="cerrd"),
    "nnmatch5": dict(nnmatch=5),
    "masspoints_off": dict(masspoints="off"),
    "hc1": dict(vce="hc1"),
}
#: Specifications whose numbers depend on nearest-neighbour ties.
NN_SPECS = [s for s in SPECS if s != "hc1"]


def _fit(df, x, c, **kw):
    kw.setdefault("rdrobust_version", RELEASE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.rdrobust(df, y="y", x=x, c=c, manipulation_test=False, **kw)


def _numbers(res):
    d = res.diagnostics
    return {
        "coef": d["conventional"]["estimate"],
        "coef_bc": d["robust"]["estimate"],
        "se": d["conventional"]["se"],
        "se_rb": d["robust"]["se"],
        "h": list(np.ravel(d["bandwidth_h"]) * np.ones(2)),
        "b": list(np.ravel(d["bandwidth_b"]) * np.ones(2)),
    }


def _assert_matches(got, ref):
    for key, want in ref.items():
        assert got[key] == pytest.approx(want, rel=RTOL), key


@pytest.mark.parametrize("spec", NN_SPECS)
def test_the_fixture_tells_the_two_scales_apart(rjson, spec):
    """R's own two calls differ, so matching one is not matching the other."""
    a, b = rjson["score"][spec]["h"][0], rjson["centred"][spec]["h"][0]
    assert abs(a - b) / b > 1e-6


def test_plug_in_residuals_do_not_depend_on_the_scale(rjson):
    """``vce='hc1'`` has no neighbours: R's two calls are the same number."""
    a, b = rjson["score"]["hc1"], rjson["centred"]["hc1"]
    for key in ("coef", "se_rb"):
        assert a[key] == pytest.approx(b[key], rel=1e-12)
    assert a["h"] == pytest.approx(b["h"], rel=1e-12)


@pytest.mark.parametrize("spec", list(SPECS))
def test_score_with_cutoff_matches_r(rjson, df, spec):
    """``sp.rdrobust(x, c=75)`` is ``rdrobust(y, x, c = 75)``."""
    _assert_matches(_numbers(_fit(df, "x", C, **SPECS[spec])), rjson["score"][spec])


@pytest.mark.parametrize("spec", list(SPECS))
def test_centred_score_matches_r(rjson, df, spec):
    """``sp.rdrobust(x - 75, c=0)`` is ``rdrobust(y, x - 75)``."""
    got = _numbers(_fit(df, "xc", 0.0, **SPECS[spec]))
    _assert_matches(got, rjson["centred"][spec])


@pytest.mark.parametrize("spec", ["sharp", "fuzzy", "covs", "msetwo"])
def test_rdbwselect_matches_r(rjson, df, spec):
    """The selector on its own returns the bandwidths of the fit."""
    kw = dict(SPECS[spec], rdrobust_version=RELEASE)
    bwselect = kw.pop("bwselect", "mserd")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bw = sp.rdbwselect(df, y="y", x="x", c=C, bwselect=bwselect, **kw)
    row = bw.iloc[0]
    ref = rjson["score"][spec]
    assert [row["h_left"], row["h_right"]] == pytest.approx(ref["h"], rel=RTOL)
    assert [row["b_left"], row["b_right"]] == pytest.approx(ref["b"], rel=RTOL)


def test_newer_convention_does_not_depend_on_the_scale(df):
    """With the 4.1.1 tie tolerance the two calls agree (same neighbours)."""
    a = _numbers(_fit(df, "x", C, rdrobust_version="4.1.1"))
    b = _numbers(_fit(df, "xc", 0.0, rdrobust_version="4.1.1"))
    for key in ("coef", "se_rb"):
        assert a[key] == pytest.approx(b[key], rel=1e-12)
    assert a["h"] == pytest.approx(b["h"], rel=1e-12)


def _check_multi(rows, ref):
    for i, row in enumerate(rows):
        assert row["estimate"] == pytest.approx(ref["coefs"][i], rel=RTOL)
        assert row["estimate_robust"] == pytest.approx(ref["coefs_rb"][i], rel=RTOL)
        assert row["se_robust"] ** 2 == pytest.approx(ref["var_rb"][i], rel=RTOL)
        assert row["bandwidth"] == pytest.approx(ref["h"][i], rel=RTOL)


def test_rdms_matches_rdmulti_on_a_tied_score(rjson, df):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sp.rdms(
            df, y="y", x1="x", cutoff1=rjson["cutoffs"], rdrobust_version=RELEASE
        )
    _check_multi(res.cutoff_results, rjson["rdms"])


def test_rdmc_matches_rdmulti_on_a_tied_score(rjson, df):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sp.rdmc(df, y="y", x="x", cutoff_var="g", rdrobust_version=RELEASE)
    _check_multi(res.cutoff_results, rjson["rdmc"])
