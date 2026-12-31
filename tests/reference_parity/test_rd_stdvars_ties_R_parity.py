"""``stdvars=True`` on a score with ties, against rdrobust 4.0.0.

Under the 4.0.0 conventions (exact ties in the nearest-neighbour variance)
two floating-point details of R ``rdrobust`` decide the numbers on a gridded
score:

* the bandwidths are selected on ``x / s``, with ``s`` R's ``sd()`` of the
  score sorted ascending. The last bit of ``s`` decides which neighbours are
  tied, so ``s`` has to be R's to the bit (``_r_sd``);
* after selection the estimate is computed on ``x / s * s``, whose last bit
  can differ from ``x``.

Through 1.56.1 ``sp.rdrobust`` used numpy's standard deviation of the centred
score and estimated on ``x``: on 240 simulated samples with ties the robust
SE or the bandwidths differed from R on most of them (up to 2e-2).

Fixture and reference numbers: ``_fixtures/_generate_rd_stdvars_ties_R.R``
(R 4.5.2 on arm64 macOS). Every column of the CSV is an integer and both
languages divide by the same power of ten. Tolerance: rel 1e-8, a hundred
times inside the Track A budget (``p = 2`` is the loosest, near 1e-9).
"""

from __future__ import annotations

import json
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.rd._cct_bandwidth import _r_sd

_FIX = pathlib.Path(__file__).parent / "_fixtures"
RTOL = 1e-8
C = 75.0


@pytest.fixture(scope="module")
def rjson():
    path = _FIX / "rd_stdvars_ties_R.json"
    if not path.exists():  # pragma: no cover
        pytest.skip("run _generate_rd_stdvars_ties_R.R first")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def df():
    raw = pd.read_csv(_FIX / "rd_stdvars_ties.csv")
    x = raw["x_tenths"].to_numpy(dtype=float) / 10.0
    return pd.DataFrame(
        {
            "y": raw["y_micro"].to_numpy(dtype=float) / 1e6,
            "x": x,
            "xc": x - C,
            "t": raw["t"].to_numpy(dtype=float),
            "z": raw["z_micro"].to_numpy(dtype=float) / 1e6,
        }
    )


#: The details this file pins were removed in 4.1.0.
RELEASE = "4.0.0"

SPECS = {
    "sharp": {},
    "fuzzy": dict(fuzzy="t"),
    "covs": dict(covs=["z"]),
    "p2": dict(p=2),
    "msetwo": dict(bwselect="msetwo"),
    "cerrd": dict(bwselect="cerrd"),
    "nnmatch5": dict(nnmatch=5),
    "masspoints_off": dict(masspoints="off"),
}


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


def test_r_sd_is_rs_sd_bit_for_bit(rjson):
    """300 vectors of length 2 to 40, every last bit."""
    vecs = rjson["sd_vectors"]
    for k, want in zip(vecs["k"], vecs["sd_hex"]):
        got = _r_sd(np.asarray(k, dtype=float) / 1000.0)
        assert got == float.fromhex(want), (k, got.hex(), want)


def test_r_sd_of_the_sorted_score(rjson, df):
    got = _r_sd(np.sort(df["x"].to_numpy()))
    assert got == float.fromhex(rjson["sd_sorted_score"])


def test_the_fixture_tells_the_details_apart(rjson):
    """R's own calls move when either detail is done otherwise."""
    ref = rjson["score"]["sharp"]
    assert abs(rjson["unsorted_sd_h"] - ref["h"][0]) / ref["h"][0] > 1e-5
    given = rjson["given_h_b"]["se_rb"]
    assert abs(given - ref["se_rb"]) / ref["se_rb"] > 1e-5


@pytest.mark.parametrize("spec", list(SPECS))
def test_score_with_cutoff_matches_r(rjson, df, spec):
    """``sp.rdrobust(x, c=75, stdvars=True)`` is R's same call."""
    got = _numbers(_fit(df, "x", C, stdvars=True, **SPECS[spec]))
    _assert_matches(got, rjson["score"][spec])


@pytest.mark.parametrize("spec", list(SPECS))
def test_centred_score_matches_r(rjson, df, spec):
    """``sp.rdrobust(x - 75, c=0, stdvars=True)`` is R's same call."""
    got = _numbers(_fit(df, "xc", 0.0, stdvars=True, **SPECS[spec]))
    _assert_matches(got, rjson["centred"][spec])


def test_given_bandwidths_ignore_stdvars(rjson, df):
    """With ``h`` and ``b`` given, R estimates on ``x``: stdvars is inert."""
    ref = rjson["score"]["sharp"]
    got = _numbers(_fit(df, "x", C, stdvars=True, h=ref["h"][0], b=ref["b"][0]))
    _assert_matches(got, rjson["given_h_b"])


@pytest.mark.parametrize("spec", ["sharp", "fuzzy", "msetwo"])
def test_rdbwselect_matches_r(rjson, df, spec):
    kw = dict(SPECS[spec], rdrobust_version=RELEASE)
    bwselect = kw.pop("bwselect", "mserd")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bw = sp.rdbwselect(df, y="y", x="x", c=C, bwselect=bwselect, stdvars=True, **kw)
    row = bw.iloc[0]
    ref = rjson["score"][spec]
    assert [row["h_left"], row["h_right"]] == pytest.approx(ref["h"], rel=RTOL)
    assert [row["b_left"], row["b_right"]] == pytest.approx(ref["b"], rel=RTOL)
