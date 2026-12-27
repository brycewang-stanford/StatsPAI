"""``sp.panel_match`` with CBPS refinement against R PanelMatch 3.1.6.

PanelMatch takes its scores from CBPS, which has no tolerance argument and
stops short of the minimum of its own over-identified criterion
(``test_cbps_R_parity.py`` proves it). ``_generate_opt27_panel_match_cbps_R.R``
runs PanelMatch twice: with stock CBPS, and with the ``optim`` CBPS calls
replaced by the same function at tight tolerances. The second is compared.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "opt27_panel_match_cbps_R.json").read_text(encoding="utf-8"))


def _fit(method):
    return sp.panel_match(
        pd.read_csv(FX / "panel_match_data.csv"),
        "y",
        "d",
        "id",
        "t",
        lag=3,
        lead=range(2),
        refinement=method,
        covariates=["lag(y, 1:2)", "x1"],
        size_match=5,
        se_method="conditional",
    )


def _sets(entries):
    return {
        (s["key"], int(c)): w
        for s in entries
        for c, w in zip(np.atleast_1d(s["controls"]), np.atleast_1d(s["weights"]))
        if w > 0
    }


@pytest.mark.parametrize("kind", ["match", "weight"])
def test_cbps_refinement_matches_panelmatch_when_cbps_converges(kind):
    ref = R["tight"][kind]
    fit = _fit(f"cbps_{kind}")
    # the minimum of a flat criterion: scores agree to about 1e-7
    np.testing.assert_allclose(fit.detail["estimate"], ref["estimate"], rtol=1e-6)
    np.testing.assert_allclose(fit.detail["se"], ref["se"], rtol=1e-6)
    frame = fit.model_info["matched_sets"].dropna(subset=["control_unit"])
    ours = {
        (f"{int(r.treated_unit)}.{int(r.time)}", int(r.control_unit)): r.weight
        for r in frame.itertuples()
        if r.weight > 0
    }
    theirs = _sets(ref["sets"])
    assert set(ours) == set(theirs)
    np.testing.assert_allclose(
        [ours[k] for k in theirs], list(theirs.values()), rtol=0, atol=1e-6
    )


def test_stock_cbps_chooses_other_controls():
    """The distance to PanelMatch as installed is the unfinished score fit:
    R itself changes its matched controls when that fit is finished."""
    assert set(_sets(R["stock"]["match"]["sets"])) != set(
        _sets(R["tight"]["match"]["sets"])
    )
