"""``parity='csdid2'`` and ``parity='stata'`` against Stata csdid2 1.3 / csdid 1.81.

Every case is a Stata command line of ``_generate_csdid2_Stata.do``, run once
per ``agg()``. The line goes through ``sp.from_stata``, the call it gives is run
on the same CSV, and each ATT(g, t), each aggregate and each standard error is
compared. The panel has gaps in the periods, a cohort treated after the last
period and one treated from the first, missing cohorts, weights and a sample
with rows removed.

Tolerance 1e-6 relative; the differences are at most 1e-7 and come from the
stopping rule of each program's logit. Values of zero in Stata (a cell it does
not report) are skipped.

Three configurations of csdid2 have standard errors of their own. There csdid
gives StatsPAI's, which is tested, and the difference is asserted so that a
later version of the table cannot claim otherwise.
"""

from __future__ import annotations

import re
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

from ._intervals import every_fit

# p-values and confidence limits of every fit are the normal ones
_limits = every_fit(callaway_santanna=None, aggte=None)

FIX = Path(__file__).parent / "_fixtures"
PANEL = pd.read_csv(FIX / "csdid2_panel.csv")
CASES = pd.read_csv(FIX / "csdid2_Stata_cases.csv", sep="|").set_index("case")
GOLD = pd.read_csv(FIX / "csdid2_Stata.csv", skipinitialspace=True)
RTOL = 1e-6

#: csdid2's own standard errors -> the csdid case with StatsPAI's
OWN_SE = {"rcnocov": "v1rcnocov", "rcreg": "v1rcreg", "weightdripw": "v1weight"}
#: aggregation: (sp.aggte type, name of the headline in csdid / csdid2)
HEADLINE = {
    "simple": ("simple", ("SimpleATT", "ATT")),
    "group": ("group", ("GAverage",)),
    "calendar": ("calendar", ("TAverage", "CAverage")),
    "event": ("dynamic", ("Post_avg",)),
}


def _gold(case: str, agg: str) -> pd.DataFrame:
    rows = GOLD[(GOLD["case"] == case) & (GOLD["agg"] == agg)].set_index("term")
    assert len(rows), (case, agg)
    return rows[["b", "se"]]


@lru_cache(maxsize=None)
def _fit(case: str):
    sample, command = CASES.loc[case, ["sample", "command"]]
    data = PANEL
    if sample == "unbal":
        data = data[data["held"] == 1]
    elif sample == "nonever":
        data = data[data["g"] != 0]
    out = sp.from_stata(command)
    assert out["ok"] and out["complete"], out
    # Stata leaves out the rows without a cohort; sp.stata does this
    data = data.dropna(subset=out["rows_need"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.callaway_santanna(data, **out["arguments"]), out["arguments"]


def _cells(case: str):
    """(ours, Stata) for every ATT(g, t) Stata reports."""
    fit, args = _fit(case)
    ours, ref = [], []
    detail = fit.detail.set_index(["group", "time"])
    for term, row in _gold(case, "attgt").iterrows():
        m = re.fullmatch(r"g(\d+):t_?(\d+)_(\d+)", str(term).lower())
        if m is None or (row["b"] == 0 and row["se"] == 0):
            continue
        g, first, last = map(int, m.groups())
        # a pre-treatment cell with a long gap is named by its earlier period
        t = first if last < g and args["base_period"] == "universal" else last
        ours.append(detail.loc[(g, t), ["att", "se"]].to_numpy(dtype=float))
        ref.append(row.to_numpy(dtype=float))
    return np.array(ours), np.array(ref)


def _aggregate(case: str, agg: str):
    """(ours, Stata) for the headline and each row of one aggregation."""
    fit, args = _fit(case)
    kind, names = HEADLINE[agg]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sp.aggte(fit, type=kind, parity=args["parity"])
    gold = _gold(case, agg)
    name = next(n for n in names if n in gold.index)
    ours, ref = [(res.estimate, res.se)], [tuple(gold.loc[name])]
    if agg != "simple":
        detail = res.detail.set_index(res.detail.columns[0])
        for term, row in gold.iterrows():
            m = re.fullmatch(r"(tm|tp|g|t)(\d+)", str(term).lower())
            if m is None or (row["b"] == 0 and row["se"] == 0):
                continue
            key = int(m[2]) * (-1 if m[1] == "tm" else 1)
            ours.append(tuple(detail.loc[key, ["att", "se"]]))
            ref.append(tuple(row))
        assert len(ours) > 1
    return np.array(ours, dtype=float), np.array(ref, dtype=float)


@pytest.mark.parametrize("case", [c for c in CASES.index if c not in OWN_SE])
def test_every_cell_and_standard_error(case):
    ours, ref = _cells(case)
    assert len(ref) >= 8
    np.testing.assert_allclose(ours[:, 0], ref[:, 0], rtol=RTOL, atol=1e-9)
    np.testing.assert_allclose(ours[:, 1], ref[:, 1], rtol=RTOL)


@pytest.mark.parametrize("agg", list(HEADLINE))
@pytest.mark.parametrize("case", [c for c in CASES.index if c not in OWN_SE])
def test_every_aggregate_and_standard_error(case, agg):
    ours, ref = _aggregate(case, agg)
    np.testing.assert_allclose(ours[:, 0], ref[:, 0], rtol=RTOL, atol=1e-9)
    np.testing.assert_allclose(ours[:, 1], ref[:, 1], rtol=RTOL)


@pytest.mark.parametrize("case", list(OWN_SE))
def test_csdid2_standard_errors_that_csdid_does_not_share(case):
    """Same estimates; StatsPAI's standard errors are csdid's."""
    ours, ref = _cells(case)
    np.testing.assert_allclose(ours[:, 0], ref[:, 0], rtol=2e-6, atol=1e-9)
    assert np.max(np.abs(ours[:, 1] / ref[:, 1] - 1)) > 1e-2
    # csdid lists the cells of the cohort treated after the last period too
    _, csdid = _cells(OWN_SE[case])
    assert len(csdid) == len(ours) + 5
    np.testing.assert_allclose(ours, csdid[: len(ours)], rtol=RTOL)
    notes = sp.from_stata(CASES.loc[case, "command"])["notes"]
    assert any("standard errors" in n for n in notes)


def test_cells_without_a_base_period_are_left_out():
    """One step back or not at all: 2005 has no 2004, 2006 has 2005."""
    fit, _ = _fit("dripw")
    assert set(fit.detail["group"]) == {2003, 2006}
    default = sp.callaway_santanna(PANEL, y="y", g="g", t="t", i="id", x=["x"])
    assert 2005 in set(default.detail["group"])


def test_weights_that_change_over_time_are_refused_under_csdid2():
    data = PANEL.assign(w=PANEL["w"] * (1 + 0.1 * (PANEL["t"] - 2001)))
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="constant"):
        sp.callaway_santanna(
            data,
            y="y",
            g="g",
            t="t",
            i="id",
            weights="w",
            weights_period="earlier",
            parity="csdid2",
        )
