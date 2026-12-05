"""Reference parity of ``sp.clark_west``.

The Clark-West statistic is the t ratio of the mean of the adjusted loss
differential ``a = e1^2 - (e2^2 - (e1 - e2)^2)``; with a Newey-West
standard error it is the t statistic of Stata 18's ``newey a, lag(L)``.
The errors are simulated (seed 11, 60 periods, rounded to 6 decimals) and
read by Stata with ``import delimited ..., asdouble``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility, NumericalInstability


def _cw() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    n = 60
    x = rng.normal(size=n)
    u = rng.normal(size=n)
    y = 0.2 * x + u
    e1 = np.round(y, 6)
    e2 = np.round(y - (0.25 * x + 0.1 * rng.normal(size=n)), 6)
    return pd.DataFrame({"e1": e1, "e2": e2})


def test_clark_west_matches_newey_lag0():
    # Stata: gen double adj = e1^2 - (e2^2 - (e1-e2)^2); newey adj, lag(0)
    #   _b[_cons] .199310077544900016, _se[_cons] .060612617564003518,
    #   t 3.28826052322257434
    res = sp.clark_west("e1", "e2", data=_cw())
    assert res["mean_adjusted"] == pytest.approx(0.199310077544900016, rel=1e-12)
    assert res["se"] == pytest.approx(0.060612617564003518, rel=1e-10)
    assert res["statistic"] == pytest.approx(3.28826052322257434, rel=1e-10)
    assert res["hac_lags"] == 0


def test_clark_west_matches_newey_lag3():
    # Stata: newey adj, lag(3) -> se .064131869682413148, t 3.10781641845000989
    d = _cw()
    res = sp.clark_west(d.e1, d.e2, h=4)
    assert res["se"] == pytest.approx(0.064131869682413148, rel=1e-10)
    assert res["statistic"] == pytest.approx(3.10781641845000989, rel=1e-10)
    assert res["hac_lags"] == 3
    same = sp.clark_west(d.e1, d.e2, hac_lags=3)
    assert same["statistic"] == res["statistic"]


def test_clark_west_identities():
    d = _cw()
    res = sp.clark_west(d.e1, d.e2)
    # the adjustment is mean (e1 - e2)^2 and the p-value one-sided normal
    assert res["mean_adjusted"] == pytest.approx(
        res["mspe1"] - res["mspe2"] + res["adjustment"], rel=1e-12
    )
    from scipy import stats

    assert res["pvalue"] == pytest.approx(stats.norm.sf(res["statistic"]), rel=1e-12)


def test_clark_west_edge_cases():
    d = _cw()
    with pytest.raises(NumericalInstability):
        sp.clark_west(d.e1, d.e1)
    with pytest.raises(MethodIncompatibility):
        sp.clark_west(d.e1, d.e2.iloc[:-1])
    with pytest.raises(MethodIncompatibility):
        sp.clark_west(d.e1, d.e2, hac_lags=-1)
