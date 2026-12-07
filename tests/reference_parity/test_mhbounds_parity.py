"""``sp.mhbounds`` against Stata ``rmhbounds`` (Litwok 2020).

Data: the frame built by :func:`_frame` (``to_csv``, then Stata
``import delimited ..., asdouble``) with, in Stata,

    gen one = 1
    gen sup = 1
    gen sup2 = mod(_n, 5) > 0
    gen w2 = cond(mod(_n, 7) == 0, 0, w)
    gen yy = y
    replace yy = . in 1/3

and ``rmhbounds y, gamma(1.5 2) treated(d) weight(one) support(sup)
stratum(s)`` (and the variants named in each case). The numbers are the
columns of ``outmat`` listed with ``format %20.15g``: Q_mh+ and Q_mh- at
Gamma 1, 1.5 and 2. Stata 18 MP, rmhbounds from SSC.

The statistics are closed-form sums of exact hypergeometric moments, so
the two programs agree to about 1e-14; the tolerance 1e-10 is far below
any reportable digit.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    n = 400
    s = rng.integers(1, 9, size=n)
    d = (rng.uniform(size=n) < 0.25 + 0.05 * (s % 3)).astype(int)
    y = (rng.uniform(size=n) < 0.3 + 0.04 * s + 0.15 * d).astype(int)
    w = np.where(d == 1, 1, rng.integers(1, 4, size=n))
    df = pd.DataFrame({"y": y, "d": d, "s": s, "w": w, "one": 1, "sup": 1})
    i = np.arange(1, n + 1)
    df["sup2"] = (i % 5 > 0).astype(int)
    df["w2"] = np.where(i % 7 == 0, 0, df["w"])
    df["yy"] = df["y"].astype(float)
    df.loc[:2, "yy"] = np.nan
    return df


# (y, stratum, weight, support) -> Stata Q_mh+ at Gamma 1, 1.5, 2 and
# Q_mh- at 1.5, 2 (None = not listed)
_STATA = {
    ("y", "s", "one", "sup"): (
        1.61754542976346,
        -0.0622731138674362,
        1.1983048108322,
        3.4280587539066,
        4.74533099881973,
    ),
    ("y", "s", "w", "sup"): (
        1.61754542976346,
        -0.0622731138674362,
        1.1983048108322,
        3.4280587539066,
        4.74533099881973,
    ),
    ("y", None, "one", "sup"): (
        1.42539571859354,
        0.179598198240066,
        1.47452792884245,
        3.27577779208638,
        4.61750572208993,
    ),
    ("y", "s", "one", "sup2"): (
        1.13217427899595,
        0.199135688245441,
        None,
        2.73984019250165,
        None,
    ),
    ("y", "s", "w2", "sup"): (
        1.46352077994362,
        -0.0262606856092289,
        None,
        3.16681032395823,
        None,
    ),
    ("yy", "s", "one", "sup"): (
        1.53433752889056,
        0.0149894160371269,
        None,
        3.33834699257653,
        None,
    ),
}


@pytest.mark.parametrize("case", list(_STATA))
def test_mhbounds_matches_rmhbounds(case) -> None:
    yv, strata, wt, sup = case
    with warnings.catch_warnings():
        # non-0/1 weights and dropped missing outcomes warn by design
        warnings.simplefilter("ignore", UserWarning)
        det = sp.mhbounds(
            _frame(), yv, "d", strata, gamma=[1.5, 2.0], weights=wt, support=sup
        ).detail
    q1, qp15, qp2, qm15, qm2 = _STATA[case]
    got = [
        det.Q_mh_plus[0],
        det.Q_mh_plus[1],
        det.Q_mh_plus[2],
        det.Q_mh_minus[1],
        det.Q_mh_minus[2],
    ]
    for g, ref in zip(got, (q1, qp15, qp2, qm15, qm2)):
        if ref is not None:
            assert g == pytest.approx(ref, abs=1e-10)


def test_mhbounds_pvalues_match_rmhbounds() -> None:
    det = sp.mhbounds(_frame(), "y", "d", "s", gamma=[1.5, 2.0]).detail
    # Stata outmat p_mh+ / p_mh- at Gamma 1.5 and 2 (stratum(s), weight(one))
    assert det.p_mh_plus[1] == pytest.approx(0.524827330531936, abs=1e-12)
    assert det.p_mh_minus[1] == pytest.approx(0.000303956938994987, abs=1e-14)
    assert det.p_mh_plus[2] == pytest.approx(0.115399187203453, abs=1e-12)
    assert det.p_mh_minus[2] == pytest.approx(1.0408282646868e-06, rel=1e-9)
