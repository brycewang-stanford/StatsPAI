"""``sp.fitstat`` against SPost13 ``fitstat`` in Stata 18.

Data: ``tests/_book_dec05r2_ldv_data.make()``. Commands:

    quietly logit yb x1 x2
    quietly fitstat
    display r(r2_mz), r(r2_ct), r(bic_p), ...
    (likewise after ologit ycat x1 x2)

Tolerance 1e-7 relative: McKelvey-Zavoina moves with the coefficients at
Stata's convergence tolerance.
"""

from __future__ import annotations

import pytest

import statspai as sp

from .._book_dec05r2_ldv_data import make


def test_fitstat_warns_when_ordered_data_are_gone() -> None:
    fit = sp.ologit(data=make(), y="ycat", x=["x1", "x2"])
    with pytest.warns(UserWarning, match="McKelvey-Zavoina"):
        fs = sp.fitstat(fit)
    assert "r2_mz" not in fs.index
    assert fs["r2_count"] == pytest.approx(0.4475, rel=1e-12)


def test_fitstat_logit_matches_spost() -> None:
    fs = sp.fitstat(sp.logit(data=make(), y="yb", x=["x1", "x2"]))
    ref = {
        "r2_mcfadden": 0.14597808341293,
        "r2_mz": 0.2492101324569,
        "r2_cu": 0.24240607495407,
        "r2_efron": 0.18436937595735,
        "r2_tjur": 0.18448274062733,
        "r2_count_adj": 0.28994082840237,
        "bic_prime": -67.555987147393,
    }
    for key, value in ref.items():
        assert fs[key] == pytest.approx(value, rel=1e-7), key


def test_fitstat_ologit_count_r2_matches_spost() -> None:
    d = make()  # kept alive: McKelvey-Zavoina rebuilds x'b from the data
    fs = sp.fitstat(sp.ologit(data=d, y="ycat", x=["x1", "x2"]))
    assert fs["r2_count"] == pytest.approx(0.4475, rel=1e-12)
    assert fs["r2_count_adj"] == pytest.approx(0.02212389380531, rel=1e-9)
    assert fs["r2_mz"] == pytest.approx(0.045269228469146, rel=1e-7)
