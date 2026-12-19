"""``sp.twowayfeweights`` against R ``TwoWayFEWeights`` (type ``feTR``).

Reference: ``_fixtures/did_synth_twfew_R.json``, written by
``_generate_did_synth_twfew_R.R`` (TwoWayFEWeights 2.1.0, the authors' R
package; fixest's demeaning tolerance tightened to 1e-11). That fixture was
so far compared with the internal ``dcdh_fe_weights`` only; this file runs
the public function on the same three designs:

* mpdta (Track A module 16's CSV): 500 counties, staggered adoption;
* an unbalanced grouped panel (``_fixtures/did_synth_twfew_panel.csv``,
  several rows per group-period cell);
* the same with sampling weights.

Compared: the two-way fixed-effects coefficient, the number and the sum of
positive and negative weights, both sensitivity measures (the reference's
``sensibility`` / ``sensibility2``) and every cell weight. Tolerance 1e-10
relative (cell weights: 1e-10 of the largest weight); observed 5e-14 or
better. The Stata command, which works in single precision, is compared in
``test_dcdh_textbook_stata_parity.py`` (other treatments, first
differences, controls, the random-weights test).

Not compared here: a standard error of the coefficient (the reference
reports none).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_HERE = Path(__file__).resolve().parent
_FIX = _HERE / "_fixtures"
RTOL = 1e-10


def _mpdta():
    df = pd.read_csv(_HERE.parent / "r_parity" / "data" / "16_bjs.csv")
    df["D"] = ((df["first_treat"] > 0) & (df["year"] >= df["first_treat"])).astype(int)
    return df, ("lemp", "countyreal", "year", "D"), {}


def _grouped(weights=None):
    df = pd.read_csv(_FIX / "did_synth_twfew_panel.csv")
    return df, ("y", "g", "t", "d"), ({"weights": weights} if weights else {})


CASES = {
    "twfew_mpdta": _mpdta,
    "twfew_grouped": _grouped,
    "twfew_grouped_weighted": lambda: _grouped("w"),
}


@pytest.fixture(scope="module")
def ref():
    return json.loads((_FIX / "did_synth_twfew_R.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("case", sorted(CASES))
def test_weights_and_summaries_match_r(ref, case):
    df, args, kwargs = CASES[case]()
    want = ref[case]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sp.twowayfeweights(df, *args, **kwargs)
    mi = res.model_info
    assert res.estimate == pytest.approx(want["beta"], rel=RTOL)
    assert mi["n_positive"] == want["nr_plus"]
    assert mi["n_negative"] == want["nr_minus"]
    assert mi["sum_positive"] == pytest.approx(want["sum_plus"], rel=RTOL)
    assert mi["sum_negative"] == pytest.approx(want["sum_minus"], rel=RTOL)
    assert mi["sigma_fe"] == pytest.approx(want["sensibility"], rel=RTOL)
    assert mi["sigma_fe_2"] == pytest.approx(want["sensibility2"], rel=RTOL)

    cells = pd.DataFrame(want["cells"]).rename(columns={"G": "group", "T": "time"})
    got = res.detail.merge(cells, on=["group", "time"], suffixes=("", "_r"))
    # one row per group-period cell on both sides, the same cells
    assert len(got) == len(cells) == len(res.detail)
    assert int((got["D"] != 0).sum()) == want["tot_cells"]
    scale = float(np.max(np.abs(cells["weight"])))
    np.testing.assert_allclose(
        got["weight"], got["weight_r"], rtol=0, atol=RTOL * scale
    )
