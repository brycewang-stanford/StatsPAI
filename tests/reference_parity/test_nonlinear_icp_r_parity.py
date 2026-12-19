"""What ``sp.nonlinear_icp`` computes, pinned against R on the same bytes.

``sp.nonlinear_icp`` fits each candidate set by pooled **least squares**
and compares the residual distributions of the environments with
two-sample Kolmogorov-Smirnov tests (every pair of environments, exact
p-value, the smallest multiplied by the number of pairs). The published
method (R ``nonlinearICP`` of its authors) uses a nonlinear regression (a
GAM or a random forest) before the same kind of residual test. The two are
therefore different procedures, and this module is not a parity claim for
the published method. It pins the pieces that do have a deterministic
reference (``_fixtures/_generate_nonlinear_icp_R.R``, four designs in
``nonlinear_icp_data.csv``):

* the invariance p-value of all eight subsets in every design equals
  ``stats::ks.test(exact = TRUE)`` on the ``lm`` residuals, combined over
  pairs the same way (1e-9 relative; observed 3e-15), and the accepted
  sets and ``parents`` follow from those p-values;
* with two environments, the accepted sets equal those of
  ``nonlinearICP::nonlinearICP`` when the package's own
  Kolmogorov-Smirnov residual test
  (``CondIndTests::ksResidualDistributions``) is given the same linear
  fit. The package uses the asymptotic p-value (its p-values are within
  0.3% of the exact ones here), so this is a comparison of decisions.

Recorded in the fixture and deliberately not asserted equal:

* with three environments the package tests each environment against the
  rest, StatsPAI every pair; both control the level, the p-values differ
  and so can the accepted sets (design 1);
* the package's default (GAM) accepts other sets than the linear fit in
  all four designs.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

import statspai as sp
from statspai.causal_discovery.icp import _invariance_test

_FIX = Path(__file__).parent / "_fixtures"
REF = json.loads((_FIX / "nonlinear_icp_R.json").read_text(encoding="utf-8"))
DATA = pd.read_csv(_FIX / "nonlinear_icp_data.csv", float_precision="round_trip")
XS = ["x1", "x2", "x3"]
ALPHA = 0.05


def _case(k):
    s = DATA[DATA["case"] == k]
    return s[XS], s["y"].to_numpy(), s["env"].to_numpy()


def test_fixture():
    assert REF["nonlinearICP"] == "0.1.2.1" and REF["CondIndTests"] == "0.1.5"
    assert [c["n_env"] for c in REF["cases"]] == [2, 3, 2, 3]
    assert all(len(c["subsets"]) == 8 for c in REF["cases"])


@pytest.mark.parametrize("case", REF["cases"], ids=lambda c: f"design{c['case']}")
def test_pvalues_are_exact_pairwise_ks_on_lm_residuals(case):
    X, y, env = _case(case["case"])
    res = sp.nonlinear_icp(X, y, env, alpha=ALPHA)
    accepted = {frozenset(s) for s in res.accepted_subsets}
    want = set()
    for sub in case["subsets"]:
        p, _ = _invariance_test(X[sub["subset"]].to_numpy(), y, env, method="nonlinear")
        # 1e-9: the same residuals (normal equations against QR) and the
        # exact two-sample Kolmogorov-Smirnov distribution on both sides;
        # 1e-300 absolute for the p-values that underflow towards zero
        assert p == pytest.approx(sub["p_pairwise_exact"], rel=1e-9, abs=1e-300)
        # no p-value of the fixture is within 2% of alpha, so the decision
        # does not hang on rounding
        assert abs(sub["p_pairwise_exact"] - ALPHA) > 0.02 * ALPHA
        if sub["p_pairwise_exact"] >= ALPHA:
            want.add(frozenset(sub["subset"]))
    assert accepted == want
    assert res.parents == set.intersection(*(set(s) for s in want))
    assert res.method == "nonlinear"


@pytest.mark.parametrize("k", [0, 2])
def test_two_environments_accept_the_sets_the_package_test_accepts(k):
    case = REF["cases"][k]
    assert case["n_env"] == 2
    X, y, env = _case(k)
    res = sp.nonlinear_icp(X, y, env, alpha=ALPHA)
    assert {frozenset(s) for s in res.accepted_subsets} == {
        frozenset(s) for s in case["accepted_package"]
    }
    # the package's asymptotic p-value against the exact one: same test,
    # another approximation of its null distribution (0.3% here at 300
    # observations per environment for p-values above 0.01; the relative
    # error of the asymptotic form grows in the tail)
    for sub in case["subsets"]:
        if sub["p_pairwise_exact"] > 0.01:
            assert sub["p_package"] == pytest.approx(sub["p_pairwise_exact"], rel=5e-3)
