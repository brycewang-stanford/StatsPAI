"""Book-report fixes of 2026-12-08 (spectral batch): AR spectrum order by
BIC, lag-window spectral estimates, Bartlett standard errors in
sp.corrgram.

Reference values from R 4.x (astsa 2.x, sandwich 3.x), printed with
``format(v, digits = 17)``; the command is next to each block. The series
are simulated here with numpy and were written to CSV (``%.17g``) for R.
"""

from __future__ import annotations

import numpy as np
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility


def _arma11() -> np.ndarray:
    rng = np.random.default_rng(1)
    e = rng.normal(size=200)
    x = np.zeros(200)
    for t in range(1, 200):
        x[t] = 0.6 * x[t - 1] + e[t] + 0.5 * e[t - 1]
    return x


def _ar2() -> np.ndarray:
    rng = np.random.default_rng(7)
    e = rng.normal(size=240)
    x = np.zeros(240)
    for t in range(2, 240):
        x[t] = 1.0 * x[t - 1] - 0.5 * x[t - 2] + e[t]
    return x + 10.0


# ------------------------------------------- Shumway-Stoffer C8: spec.ic BIC


def test_ar_spectrum_order_by_bic_matches_astsa_spec_ic():
    # u <- astsa::spec.ic(x, BIC=TRUE, detrend=FALSE, plot=FALSE)
    # u[[1]] rows ORDER 3, 8, 20; u[[2]][1:3, 2]
    x = _arma11()
    res = sp.periodogram(x, method="ar", ic="bic", max_order=20)
    assert res.order == 3
    # Levinson-Durbin in both: R and numpy agree to rounding
    np.testing.assert_allclose(
        res.table["spectrum"].iloc[:3],
        [6.2024440390272000, 6.2011905430130296, 6.1974337771302848],
        rtol=1e-12,
    )
    tab = res.ic_table
    np.testing.assert_allclose(
        tab.loc[[3, 8, 20], "AIC"],
        [5.48800781016106, 0.0, 17.50121122697309],
        rtol=0,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        tab.loc[[3, 8, 20], "BIC"],
        [0.0, 11.00357902257912, 68.08459864812865],
        rtol=0,
        atol=1e-10,
    )
    assert "BIC" in res.summary()


def test_ar_spectrum_default_still_by_aic():
    # astsa::spec.ic(x, BIC=FALSE, detrend=FALSE, plot=FALSE)[[2]][1:3, 2]
    res = sp.periodogram(_arma11(), method="ar", max_order=20)
    assert res.order == 8
    np.testing.assert_allclose(
        res.table["spectrum"].iloc[:3],
        [2.0086973069104852, 2.0098758248291597, 2.0134163338459503],
        rtol=1e-12,
    )
    assert res.settings["selected_by_aic"] is True


def test_ar_yw_bic_matches_spec_ic_table():
    # same spec.ic call: BIC is minimal at order 3, AIC at order 8
    res = sp.ar_yw(_arma11(), order_max=20, ic="bic")
    assert res.order == 3 and res.ic == "bic"
    assert res.bic.loc[8] == pytest.approx(11.00357902257912, abs=1e-10)
    assert res.aic.loc[3] == pytest.approx(5.48800781016106, abs=1e-10)
    assert sp.ar_yw(_arma11(), order_max=20).order == 8
    assert sp.ar_yw(_arma11(), order_max=4, aic=False).ic is None


def test_ic_options_fail_loudly():
    x = _arma11()
    with pytest.raises(MethodIncompatibility, match="ic="):
        sp.periodogram(x, method="ar", ic="hq")
    with pytest.raises(MethodIncompatibility, match="order"):
        sp.periodogram(x, method="ar", ic="bic", order=2)
    with pytest.raises(MethodIncompatibility, match="ic="):
        sp.periodogram(x, ic="bic")
    with pytest.raises(MethodIncompatibility, match="ic="):
        sp.ar_yw(x, ic="hq")


# --------------------------------------------- Hamilton C3: lag-window estimate


@pytest.mark.parametrize(
    "window, r_kernel, r_value",
    [
        # kernHAC(lm(x ~ 1), kernel=K, bw=13, prewhite=FALSE, adjust=FALSE,
        #         sandwich=FALSE)[1, 1] * n
        ("bartlett", "Bartlett", 973.98596511685446),
        ("parzen", "Parzen", 938.56793807837289),
        ("tukey", "Tukey-Hanning", 973.32286788274905),
    ],
)
def test_lag_window_at_frequency_zero_is_the_long_run_variance(
    window, r_kernel, r_value
):
    x = _ar2()
    res = sp.periodogram(x, method="lagwindow", window=window, window_lags=12)
    # density per cycle at 0 = sum_j k(j / 13) gamma_j = meatHAC with bw = 13;
    # same weighted sum, rounding only
    assert res.table["spectrum"].iloc[0] * x.size == pytest.approx(r_value, rel=1e-12)


def test_lag_window_is_hamiltons_formula():
    # Hamilton (6.3.15): s(w) = (1/2pi)[g0 + 2 sum_{j<=q} (1 - j/(q+1)) g_j cos(wj)]
    x = _ar2()
    n, q = x.size, 12
    xc = x - x.mean()
    g = np.array([xc[: n - j] @ xc[j:] / n for j in range(q + 1)])
    res = sp.periodogram(
        x, method="lagwindow", window_lags=q, scale="radians", n_freq=11
    )
    for i in (0, 3, 10):
        w = res.table["omega"].iloc[i]
        j = np.arange(1, q + 1)
        direct = (g[0] + 2 * np.sum((1 - j / (q + 1)) * g[1:] * np.cos(w * j))) / (
            2 * np.pi
        )
        assert res.table["spectrum"].iloc[i] == pytest.approx(direct, rel=1e-12)
    # equivalent df 2n / sum_{|j|<=q} k^2, here with k = 1 - |j| / 13
    k = 1 - np.abs(np.arange(-q, q + 1)) / (q + 1.0)
    assert res.df == pytest.approx(2 * n / np.sum(k**2), rel=1e-12)
    lo, hi = res.table.loc[3, ["lower", "upper"]]
    assert lo < res.table.loc[3, "spectrum"] < hi


def test_lag_window_options_fail_loudly():
    x = _ar2()
    with pytest.raises(MethodIncompatibility, match="window_lags"):
        sp.periodogram(x, method="lagwindow")
    with pytest.raises(MethodIncompatibility, match="window_lags"):
        sp.periodogram(x, method="lagwindow", window_lags=x.size)
    with pytest.raises(MethodIncompatibility, match="window="):
        sp.periodogram(x, method="lagwindow", window="hamming", window_lags=5)
    with pytest.raises(MethodIncompatibility, match="window_lags"):
        sp.periodogram(x, method="raw", window_lags=5)


# ------------------------------------------- Cryer-Chan C11: Bartlett SEs


def test_corrgram_bartlett_se_matches_r_plot_acf():
    # a <- acf(x, lag.max=6, plot=FALSE)
    # sqrt(cumsum(c(1, 2 * a$acf[-1]^2))) / sqrt(a$n.used)   (plot.acf, ci.type="ma")
    r = [
        0.064549722436790274,
        0.088359223755419714,
        0.090038874303813118,
        0.090702931613764359,
        0.092724016454047098,
        0.093435880434420457,
    ]
    x = _ar2()
    tab = sp.corrgram(x, lags=6, se=True)
    np.testing.assert_allclose(tab["se_AC"], r, rtol=1e-13)
    np.testing.assert_allclose(tab["se_PAC"], 1 / np.sqrt(x.size), rtol=1e-15)


def test_corrgram_default_columns_unchanged():
    tab = sp.corrgram(_ar2(), lags=6)
    assert list(tab.columns) == ["AC", "PAC", "Q", "Prob>Q"]
