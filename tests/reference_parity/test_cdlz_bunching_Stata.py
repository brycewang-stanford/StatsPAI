"""sp.cdlz_bunching against the summary step of the CDLZ replication package.

Cengiz, Dube, Lindner and Zipperer (2019) ship their Table 1 regressions as
Stata estimates and compute the bunching summaries with ``lincom`` /
``nlcom`` in ``Table1_for_QJE.do`` (Harvard Dataverse doi:10.7910/DVN/TJCTC7,
CC0). ``_fixtures/_generate_cdlz_bunching_Stata.py`` runs that do-file on
the package's own data and stored estimates and records, for each of the
six specifications of Table 1, the constants it computes (E, B, EWB, the
mean percentage increase, the mean new minimum), the 45 post-period
coefficients with their clustered covariance, and the six summaries.

Feeding the same coefficients, covariance and constants to sp.cdlz_bunching
must give the same numbers. The linear summaries are lincom on both sides:
1e-12. The two nonlinear ones (%Dw and the labour-demand elasticity) agree
to 1e-12 in the estimate; their standard errors come from nlcom's numerical
derivatives against sp's analytic gradient, observed up to 2e-9: 1e-8.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

FIX = Path(__file__).parent / "_fixtures"

STAT_MAP = {
    "below_E": "missing_jobs_below",
    "above_E": "excess_jobs_above",
    "bunching_E": "pct_change_affected_employment",
    "bunchelas_E": "elasticity_wrt_mw",
    "WB_E": "pct_change_affected_wage",
    "labordem_E": "elasticity_wrt_affected_wage",
}
NONLINEAR = {"WB_E", "labordem_E"}
SPECS = ["TWFE", "ST", "DP", "ST_DP", "STQ", "STQ_DP"]


@pytest.fixture(scope="module")
def ref():
    return json.loads((FIX / "cdlz_bunching_Stata.json").read_text(encoding="utf-8"))


def _fit(spec):
    T = pd.DataFrame(spec["terms"])
    b = pd.Series(spec["b"], index=T["term"])
    V = pd.DataFrame(spec["V"], index=T["term"], columns=T["term"])
    c = spec["constants"]
    return sp.cdlz_bunching(
        terms=T,
        params=b,
        covariance=V,
        epop=c["E"],
        below_share=c["B"],
        wage_bill=c["EWB"],
        pct_mw=c["mwpc"],
        mw_level=c["wagemult"],
    )


@pytest.mark.parametrize("label", SPECS)
def test_summaries_match_cdlz_table1_code(ref, label):
    spec = ref["specs"][label]
    c = spec["constants"]
    # the package's employment elasticity uses C = 1 / (E %dMW)
    assert c["C"] == pytest.approx(1.0 / (c["E"] * c["mwpc"]), rel=1e-14)
    # five post years (0, 4, ..., 16 quarters): s = 4 bins / 5 years
    assert c["denominator"] == pytest.approx(0.2, rel=1e-15)
    summary = _fit(spec).model_info["summary"]
    for stat, theirs in spec["stata"].items():
        row = summary.loc[STAT_MAP[stat]]
        assert row["estimate"] == pytest.approx(theirs["estimate"], rel=1e-12, abs=0)
        se_tol = 1e-8 if stat in NONLINEAR else 1e-12
        assert row["se"] == pytest.approx(theirs["se"], rel=se_tol, abs=0)


@pytest.mark.parametrize("label", SPECS)
def test_published_table1_cells_reproduced(ref, label):
    """The package's stored Table 1 cells, rebuilt from sp's numbers."""
    spec = ref["specs"][label]
    summary = _fit(spec).model_info["summary"]
    for stat, name in STAT_MAP.items():
        est, se = summary.loc[name, ["estimate", "se"]]
        cell = spec["table_cells"][f"{stat}b"].rstrip("*")
        assert f"{est:.3f}" == cell
        assert f"({se:.3f})" == spec["table_cells"][f"{stat}se"]


def test_missing_term_raises(ref):
    spec = ref["specs"]["TWFE"]
    T = pd.DataFrame(spec["terms"])
    b = pd.Series(spec["b"], index=T["term"]).drop("L16treat_p4")
    V = pd.DataFrame(np.eye(len(b)), index=b.index, columns=b.index)
    c = spec["constants"]
    with pytest.raises(MethodIncompatibility):
        sp.cdlz_bunching(
            terms=T,
            params=b,
            covariance=V,
            epop=c["E"],
            below_share=c["B"],
            wage_bill=c["EWB"],
            pct_mw=c["mwpc"],
            mw_level=c["wagemult"],
        )
