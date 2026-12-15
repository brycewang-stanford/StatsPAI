"""Track A rows registered as a convention, reproduced by a StatsPAI option.

``tests/r_parity/compare.py::ROW_GAP_NOTES`` lists Track A rows where one
reference reports a different quantity from StatsPAI's default (kind
``convention``). Where StatsPAI has an option that computes the
reference's quantity, this file runs it on the committed Track A data
and compares it with the committed golden, so the claim "the gap is the
convention and nothing else" is checked rather than argued.

Options pinned elsewhere are not repeated: ``sp.oaxaca(vce='analytic')``
(``test_oaxaca_analytic_parity.py``), ``sp.probit(information=
'expected')`` (``test_binary_information_parity.py``), and the rows that
already have a pinned row in the module itself (``pinned_by``).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest

import statspai as sp

ROOT = Path(__file__).resolve().parents[2]


def _golden(path: str) -> dict:
    rows = json.loads((ROOT / path).read_text(encoding="utf-8"))["rows"]
    return {r["statistic"]: r for r in rows}


# ---------------------------------------------------------------------------
# 17_etwfe, Stata side: jwdid absorbs unit effects (fe='unit')
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def mpdta():
    return sp.datasets.mpdta()


@pytest.mark.parametrize(
    "cgroup, tag", [("notyet", "notyet"), ("nevertreated", "never")]
)
def test_etwfe_fe_unit_is_jwdid(mpdta, cgroup, tag):
    """``jwdid ..., ivar()`` runs reghdfe with unit effects absorbed, which
    are nested in the cluster and so not counted in the CR1 factor's K.
    The default ``sp.etwfe`` fits R etwfe's cohort-dummy design (K = 20,
    6e-4 above jwdid on the SEs). ``fe='unit'`` is jwdid's design.

    Closed form given the regression (no iteration): 1e-9 relative on the
    point estimates and the SEs; observed 5e-13.
    """
    stata = _golden("tests/stata_parity/results/17_etwfe_Stata.json")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.etwfe(
            mpdta,
            y="lemp",
            group="countyreal",
            time="year",
            first_treat="first_treat",
            cluster="countyreal",
            cgroup=cgroup,
            fe="unit",
        )
    simple = stata["att_etwfe" if tag == "notyet" else "att_etwfe_never"]
    assert fit.estimate == pytest.approx(simple["estimate"], rel=1e-9)
    assert fit.se == pytest.approx(simple["se"], rel=1e-9)
    detail = fit.detail.set_index("cohort")
    for g in (2004, 2006, 2007):
        ref = stata[f"att_group_{tag}_{g}"]
        assert detail.loc[g, "att"] == pytest.approx(ref["estimate"], rel=1e-9)
        assert detail.loc[g, "se"] == pytest.approx(ref["se"], rel=1e-9)
