"""Reference parity of ``sp.gw_test`` (Stata 18) and identities of
``sp.fluctuation_test``.

GW: with ``Z_t = h_{t-1} d_t`` the statistic is ``n`` times the uncentred
R-squared of regressing a constant on ``Z``. Data: seed 99, 120 periods,
read by Stata with ``import delimited ..., asdouble``:

    gen double d = e1^2 - e2^2
    gen double one = 1
    gen double z1d = d if !missing(L.d)
    gen double z2d = L.d*d
    regress one z1d z2d, noconstant      -> e(N)*e(r2) 7.95278196390877
    regress one d, noconstant            -> e(N)*e(r2) 7.75994257210279
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp


def _gw() -> pd.DataFrame:
    rng = np.random.default_rng(99)
    n = 120
    e1 = rng.normal(size=n)
    e2 = 1.2 * rng.normal(size=n) + 0.3 * np.sin(np.arange(n) / 5)
    return pd.DataFrame({"e1": e1, "e2": e2})


def test_gw_test_matches_stata_nr2():
    d = _gw()
    res = sp.gw_test("e1", "e2", data=d)
    assert res["statistic"] == pytest.approx(7.95278196390877, rel=1e-12)
    assert res["n_obs"] == 119 and res["df"] == 2
    assert res["pvalue"] == pytest.approx(stats.chi2.sf(7.95278196390877, 2), rel=1e-10)
    res0 = sp.gw_test(d.e1, d.e2, instruments="constant")
    assert res0["statistic"] == pytest.approx(7.75994257210279, rel=1e-12)


def test_gw_test_constant_is_squared_uncentred_t():
    # n dbar^2 / mean(d^2): the unconditional version
    d = _gw()
    ld = d.e1.to_numpy() ** 2 - d.e2.to_numpy() ** 2
    res = sp.gw_test(loss_diff=ld, instruments="constant")
    assert res["statistic"] == pytest.approx(
        ld.size * ld.mean() ** 2 / np.mean(ld**2), rel=1e-12
    )


def test_fluctuation_full_window_is_diebold_mariano():
    # window = P: one point, the DM statistic with the same variance
    d = _gw()
    f = sp.fluctuation_test(d.e1, d.e2, window=len(d), hac_lags=0)
    dm = sp.dm_test(d.e1, d.e2, harvey=False)
    assert f["path"].iloc[0] == pytest.approx(dm["statistic"], rel=1e-12)
    assert f["critical_value"] == pytest.approx(stats.norm.ppf(0.975), rel=1e-12)


def test_fluctuation_path_is_rolling_mean_over_sigma():
    d = _gw()
    ld = d.e1.to_numpy() ** 2 - d.e2.to_numpy() ** 2
    f = sp.fluctuation_test(loss_diff=ld, window=30, hac_lags=2)
    s = np.sqrt(f["lrvar"])
    expect = pd.Series(ld).rolling(30).sum().dropna().to_numpy() / (s * np.sqrt(30))
    np.testing.assert_allclose(f["path"].to_numpy(), expect, rtol=1e-12)
    assert f["mu"] == pytest.approx(0.25)


def test_fluctuation_critical_value_tends_to_normal():
    # sup over one point of |B(1) - B(0)| is |N(0, 1)|: as mu -> 1 the
    # simulated quantile approaches 1.96 (Monte Carlo + grid error < 0.03)
    from statspai.timeseries.forecast_stability import _sup_bridge_cv

    assert _sup_bridge_cv(0.999, 0.05) == pytest.approx(1.959964, abs=0.03)
    # and it falls as the window widens
    assert (
        _sup_bridge_cv(0.2, 0.05)
        > _sup_bridge_cv(0.5, 0.05)
        > _sup_bridge_cv(0.8, 0.05)
    )
