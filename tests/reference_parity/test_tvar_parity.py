"""Reference parity of ``sp.tvar`` against R ``tsDyn`` 11.

Data: a two-regime VAR(2) simulated with seed 31 (250 periods), written
to CSV with ``%.17g``. R:

    m <- TVAR(d, lag = 2, nthresh = 1, thDelay = 1, trim = 0.15, mTh = 1,
              include = "const", plot = FALSE)
    m$model.specific$Thresh; coef(m); AIC(m); BIC(m); logLik(m)
    TVAR.LRtest(d, lag = 2, mTh = 1, thDelay = 1, nboot = 50,
                trim = 0.15, test = "1vs")$LRtest.val["1vs2"]
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp


def _data() -> pd.DataFrame:
    rng = np.random.default_rng(31)
    T = 250
    y = np.zeros((T, 2))
    for t in range(2, T):
        if y[t - 1, 0] <= 0.2:
            y[t] = (
                np.array([0.3, 0.1])
                + np.array([[0.5, 0.1], [0.2, 0.3]]) @ y[t - 1]
                + rng.normal(size=2) * 0.8
            )
        else:
            y[t] = (
                np.array([-0.2, 0.4])
                + np.array([[0.1, -0.2], [0.0, 0.6]]) @ y[t - 1]
                + np.array([[0.1, 0], [0, 0.1]]) @ y[t - 2]
                + rng.normal(size=2) * 0.8
            )
    return pd.DataFrame(y, columns=["y1", "y2"])


def test_tvar_matches_tsdyn():
    # R: Thresh 0.175612932349094; sum(residuals^2) 304.373695660345;
    #    AIC -200.548796959622; BIC -126.766793290158; logLik -582.519113989707
    #    Bdown[y1,] 0.418454125362223 0.608048087772358 0.0613583972591929
    #               -0.03603075871606358 0.0378981733933529
    #    Bup[y2,]   0.4435444047277667 0.0952417746365063 0.5341055448784390
    #               0.157050008729818 0.0798644519646723
    #    regimes 135 / 113; LRtest.val 1vs2 47.7746217625736
    f = sp.tvar(_data(), ["y1", "y2"], lags=2, delay=1, trim=0.15)
    assert f.threshold == pytest.approx(0.175612932349094, rel=1e-13)
    assert f.ssr == pytest.approx(304.373695660345, rel=1e-12)
    assert f.aic == pytest.approx(-200.548796959622, rel=1e-11)
    assert f.bic == pytest.approx(-126.766793290158, rel=1e-11)
    assert f.log_likelihood == pytest.approx(-582.519113989707, rel=1e-12)
    assert f.n_regime == {"low": 135, "high": 113}
    np.testing.assert_allclose(
        f.coefs["low"]["y1"].to_numpy(),
        [
            0.418454125362223,
            0.608048087772358,
            0.0613583972591929,
            -0.03603075871606358,
            0.0378981733933529,
        ],
        rtol=1e-11,
    )
    np.testing.assert_allclose(
        f.coefs["high"]["y2"].to_numpy(),
        [
            0.4435444047277667,
            0.0952417746365063,
            0.5341055448784390,
            0.157050008729818,
            0.0798644519646723,
        ],
        rtol=1e-11,
    )
    assert f.lr_statistic == pytest.approx(47.7746217625736, rel=1e-11)


def test_tvar_grid_is_the_trimmed_observed_values():
    # tsDyn's allThSSR has 173 finite candidates for 248 observations, trim
    # 0.15 (ranks ceil(0.15 T) .. floor(0.85 T) of the threshold variable)
    f = sp.tvar(_data(), ["y1", "y2"], lags=2)
    assert int(f.grid["ssr"].notna().sum()) == 173
    assert f.grid["ssr"].min() == pytest.approx(f.ssr, rel=1e-14)


def test_tvar_linearity_bootstrap_rejects_a_strong_threshold():
    # the LR of 47.8 is far beyond what the linear VAR bootstrap produces
    f = sp.tvar(_data(), ["y1", "y2"], lags=2)
    t = f.linearity_test(reps=49, seed=0)
    assert t["statistic"] == pytest.approx(f.lr_statistic, rel=1e-14)
    assert t["pvalue"] == 0.0
    assert t["critical_values"][0.95] < t["statistic"]
