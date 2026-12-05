"""sp.fisher_test against Stata 18 ``tabi ..., exact`` and R ``fisher.test``.

T2 evidence: the same tables are typed into Stata 18 (``tabi``; ``r(p_exact)``,
``r(p1_exact)``) and R 4.x (``fisher.test``, ``sprintf("%.16g")``).
"""

import numpy as np
import pytest

import statspai as sp

# exact enumeration in double precision; Stata and R print 16 digits
REL = 1e-10


@pytest.mark.parametrize(
    "table, two_sided, one_sided",
    [
        # Stata 18: tabi 3 1 \ 1 3, exact
        ([[3, 1], [1, 3]], 0.4857142857142853, 0.2428571428571426),
        # Stata 18: tabi 10 3 \ 2 15, exact
        ([[10, 3], [2, 15]], 0.0005367241191434, 0.0004651809433629),
    ],
)
def test_2x2_pvalues_match_stata(table, two_sided, one_sided):
    res = sp.fisher_test(np.array(table))
    assert res.pvalue == pytest.approx(two_sided, rel=REL)
    assert res.estimates["pvalue_one_sided"] == pytest.approx(one_sided, rel=REL)


@pytest.mark.parametrize(
    "table, expected",
    [
        # Stata 18: tabi 2 3 4 \ 5 1 0 \ 1 6 2, exact
        ([[2, 3, 4], [5, 1, 0], [1, 6, 2]], 0.0342792035849956),
        # Stata 18: tabi 8 2 5 1 \ 3 9 2 6 \ 4 4 7 3, exact
        ([[8, 2, 5, 1], [3, 9, 2, 6], [4, 4, 7, 3]], 0.0362547933573625),
    ],
)
def test_rxc_pvalue_matches_stata(table, expected):
    assert sp.fisher_test(np.array(table)).pvalue == pytest.approx(expected, rel=REL)


def test_conditional_mle_odds_ratio_matches_r():
    # R: f <- fisher.test(matrix(c(3, 1, 1, 3), 2));
    # sprintf("%.12g", c(f$estimate, f$conf.int))
    est = sp.fisher_test(np.array([[3, 1], [1, 3]])).estimates
    # both sides solve the conditional likelihood with a root finder
    assert est["odds_ratio"] == pytest.approx(6.4083196582, rel=1e-8)
    assert est["ci_lower"] == pytest.approx(0.211735595447, rel=1e-8)
    assert est["ci_upper"] == pytest.approx(626.243530589, rel=1e-8)
