"""sp.did_few_treated against Conley and Taber's own Stata code.

The fixture comes from running the authors' replication do-file ``ga_ew.do``
(Georgia HOPE scholarship, the two-step linear-probability column of their
Table 1) as a black box; see ``_fixtures/_generate_did_few_treated_conley_taber_Stata.do``.
Its first step estimates state x year effects from the individual CPS data;
those 504 effects (``beta``) and the policy indicator are the panel fed to
sp.did_few_treated here, so both sides start from the same bytes.

What is compared:

* the two-way fixed-effects coefficient (the do-file stores it as a float,
  so agreement is at float precision, about 6e-8 relative);
* the 41 control-state placebo draws. ga_ew.do builds them from the residuals
  of the unrestricted regression, i.e. with the estimated coefficient
  removed; sp.did_few_treated builds them from residuals with the null
  ``null_value`` imposed, so the draws coincide when ``null_value`` equals
  the estimate;
* the authors' 95% and 90% intervals, rebuilt from sp's draws with the
  order-statistic rule the do-file applies.

What is not compared: sp's reported ``ci``. Since the 2026-10 correctness fix
it inverts the two-sided placebo test (estimate +/- the m-th largest |W|),
which covers at the nominal level with few control groups; the authors'
equal-tailed order statistics are a different interval.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient

FIX = Path(__file__).parent / "_fixtures"

# Printed by ga_ew.do (Stata 18 MP, 2026-12-22); the 95% interval is the
# Conley-Taber row of column A in the authors' notes.pdf, (-0.010, 0.207).
CT_CI95 = (-0.01047528, 0.20673692)
CT_CI90 = (-0.00750808, 0.19691649)


@pytest.fixture(scope="module")
def ct():
    panel = pd.read_csv(FIX / "did_few_treated_ct_panel.csv")
    ref = pd.read_csv(FIX / "did_few_treated_ct_Stata.csv")
    return panel, ref


def _fit(panel, **kw):
    return sp.did_few_treated(
        panel, y="beta", id="state", time="year", treat="hope", **kw
    )


def test_coefficient_matches_conley_taber_code(ct):
    panel, ref = ct
    res = _fit(panel)
    alpha = float(ref["alpha"].iloc[0])
    assert res.model_info["n_control_groups"] == 41 == len(ref)
    assert res.model_info["treated_groups"] == [58]  # Georgia
    # ga_ew.do keeps the coefficient in a float variable.
    assert abs(res.estimate / alpha - 1) <= 1e-6


def test_placebo_draws_match_conley_taber_code(ct):
    panel, ref = ct
    est = _fit(panel).estimate
    res = _fit(panel, null_value=est)
    ours = np.sort(res.detail["w"].to_numpy())
    theirs = np.sort(ref["asim"].to_numpy())
    scale = np.max(np.abs(theirs))
    assert np.max(np.abs(ours - theirs)) <= 1e-6 * scale  # observed 6.4e-8


def test_authors_intervals_rebuilt_from_sp_draws(ct):
    panel, _ = ct
    est = _fit(panel).estimate
    res = _fit(panel, null_value=est)
    n_states = 42
    w_sorted = np.sort(res.detail["w"].to_numpy())
    for level, (lo_ref, hi_ref) in ((0.95, CT_CI95), (0.90, CT_CI90)):
        a = (1 - level) / 2
        # The do-file sorts the draws, takes the draws at positions
        # floor(a * (N - 1)) and ceil((1 - a) * (N - 1)) (1-based, N the
        # number of states) and reports estimate minus each.
        i_lo = int(np.floor(a * (n_states - 1))) - 1
        i_hi = int(np.ceil((1 - a) * (n_states - 1))) - 1
        lo, hi = sorted((est - w_sorted[i_lo], est - w_sorted[i_hi]))
        assert lo == pytest.approx(lo_ref, abs=5e-8)
        assert hi == pytest.approx(hi_ref, abs=5e-8)


def test_no_treated_state_raises(ct):
    panel, _ = ct
    with pytest.raises(DataInsufficient):
        _fit(panel[panel["state"] != 58])
