"""``sp.informed_sensitivity`` against R ``informedSen`` 1.0.7.

``informedSen`` poses a quadratically constrained program for the commercial
solver Gurobi. The fixture ran the package unchanged with a stand-in solver
(CVXR / Clarabel), see ``_fixtures/_generate_informed_sensitivity.R``.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.diagnostics import _informed_qp as qp
from statspai.diagnostics.informed_sensitivity import _statistics

FIX = Path(__file__).parent / "_fixtures"
DATA = pd.read_csv(FIX / "informed_sensitivity_data.csv")
REF = json.loads((FIX / "informed_sensitivity_R.json").read_text(encoding="utf-8"))
CASES = REF["cases"]


@pytest.mark.parametrize("case", CASES, ids=range(len(CASES)))
def test_decisions_agree(case):
    y, *unaffected = case["cols"]
    res = sp.informed_sensitivity(
        DATA,
        y,
        unaffected,
        "z",
        "set",
        gamma=case["gamma"],
        alpha=case["alpha"][0],
        alpha_bias=case["alpha"][1:],
        inner=case["inner"],
        trim=case["trim"],
    )
    row = res.detail.iloc[0]
    assert row["feasible"] == case["feasible"]
    assert (res.gamma_bias < case["gamma"]) == case["feasible"]
    if case["feasible"]:
        assert (res.pvalue < case["alpha"][0]) == case["rejects"]
        assert (res.gamma_critical > case["gamma"]) == case["rejects"]


@pytest.mark.parametrize("case", [c for c in CASES if c["feasible"]])
def test_deviates_at_the_solution(case):
    # R reports the deviates at the minimiser of (T - E)^2 - c V with c the
    # critical value, sp.* the smallest deviate; the same program gives both
    built, _ = _statistics(
        DATA,
        case["cols"],
        "z",
        "set",
        dict(inner=case["inner"], trim=case["trim"], quantile=0.5),
    )
    crit = stats.norm.isf(np.array(case["alpha"]) / 2) ** 2
    limits = [(built[v], c) for v, c in zip(case["cols"][1:], crit[1:])]
    theta, _, _ = qp.minimize_excess(
        built[case["cols"][0]], crit[0], limits, case["gamma"]
    )
    got = np.array([built[v].deviate(theta) for v in case["cols"]])
    want = np.array(case["deviates"])
    # the deviate of an unaffected outcome is unique only where its limit binds
    unique = np.isclose(np.abs(want), np.sqrt(crit), rtol=1e-6)
    unique[0] = True
    # 1e-6: Clarabel stops at 1e-10 in the objective, which is flat there
    np.testing.assert_allclose(got[unique], want[unique], rtol=1e-6)


def test_some_limits_bind():
    binds = [
        c["feasible"]
        and np.isclose(abs(c["deviates"][1]), stats.norm.isf(c["alpha"][1] / 2))
        for c in CASES
    ]
    assert sum(binds) >= 3
