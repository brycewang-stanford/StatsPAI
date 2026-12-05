"""sp.cronbach_alpha against Stata 18 ``alpha ..., asis item [std]``.

T2 evidence: the 30 x 5 item matrix below was imported into Stata 18 with
``import delimited ..., asdouble`` and run through ``alpha q1-q5, asis
item`` and ``alpha q1-q5, asis std``.
"""

import pandas as pd
import pytest

import statspai as sp

REL = 1e-9  # closed-form moments in double precision

# fmt: off
ITEMS = pd.DataFrame(
    {
        "q1": [
            4, 4, 3, 3, 4, 2, 4, 4, 3, 1, 4, 3, 5, 2, 2, 2, 2, 3, 3, 3, 4, 3, 4, 3, 3,
            1, 3, 3, 1, 3
        ],
        "q2": [
            3, 5, 4, 3, 3, 2, 4, 3, 4, 1, 5, 4, 3, 4, 4, 5, 2, 4, 3, 3, 1, 3, 2, 3, 3,
            1, 2, 1, 2, 5
        ],
        "q3": [
            5, 3, 4, 3, 4, 3, 3, 3, 4, 1, 4, 3, 4, 3, 2, 2, 3, 4, 3, 2, 3, 2, 5, 2, 1,
            1, 4, 4, 1, 2
        ],
        "q4": [
            4, 4, 4, 2, 3, 3, 4, 4, 3, 1, 3, 1, 5, 2, 3, 4, 5, 4, 4, 4, 1, 1, 3, 1, 1,
            2, 3, 1, 1, 3
        ],
        "q5": [
            3, 4, 3, 3, 2, 5, 4, 5, 5, 3, 3, 3, 3, 4, 3, 3, 1, 3, 2, 3, 3, 4, 4, 4, 4,
            3, 3, 3, 3, 3
        ],
    }
)
# fmt: on
NAMES = ["q1", "q2", "q3", "q4", "q5"]


def test_unstandardized_matches_stata():
    # Stata 18: alpha q1-q5, asis item -> r(alpha), r(cov), alpha-if-deleted
    res = sp.cronbach_alpha(ITEMS, NAMES)
    assert res.alpha == pytest.approx(0.6185873946500549, rel=REL)
    assert res.average_interitem == pytest.approx(0.3104597701149425, rel=REL)
    assert res.items.loc["q1", "alpha_if_deleted"] == pytest.approx(
        0.461155705769140556, rel=REL
    )
    assert res.items.loc["q5", "alpha_if_deleted"] == pytest.approx(
        0.698818059784565904, rel=REL
    )


def test_standardized_matches_stata():
    # Stata 18: alpha q1-q5, asis std -> r(alpha), r(rho)
    res = sp.cronbach_alpha(ITEMS, NAMES, standardized=True)
    assert res.alpha == pytest.approx(0.604281781557087117, rel=REL)
    assert res.average_interitem == pytest.approx(0.23395722944532002, rel=REL)


def test_two_items_is_spearman_brown_of_covariance():
    # k = 2: alpha = 2 c / (v1/2 + v2/2 + c) = 4 c / (v1 + v2 + 2 c), by hand
    c = ITEMS[["q1", "q2"]].cov().to_numpy()
    expected = 4 * c[0, 1] / (c[0, 0] + c[1, 1] + 2 * c[0, 1])
    res = sp.cronbach_alpha(ITEMS, ["q1", "q2"])
    assert res.alpha == pytest.approx(expected, rel=REL)
