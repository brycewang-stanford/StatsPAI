"""Reference parity of ``sp.midas`` / ``sp.midas_lags`` against R
``midasr`` 0.9 (``midas_r(..., Ofunction = "nls")``).

Data: 200 quarters, a monthly AR(1) regressor (seed 11) and
``y = 1 + 2 * sum nealmon(0.3, -0.05) x + 0.5 e``; R read them from CSV
files written with ``%.17g``. The R calls were

    f  <- midas_r(y ~ mls(x, 0:11, 3, nealmon), start = list(x = c(1, 0, 0)),
                  Ofunction = "optim", method = "BFGS",
                  control = list(reltol = 1e-14, maxit = 5000))
    f2 <- update(f, Ofunction = "nls"); coef(f2); sqrt(diag(vcov(f2)))

(and the same with ``nbeta`` started at ``c(1, 1.5, 3)``, and ``nealmon``
with two parameters). Tolerances: R's ``nls`` stops at its own
convergence criterion; the sums of squares agree to 1e-10 and the
StatsPAI one is never larger.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp


def _data() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    n, m = 200, 3
    x = np.zeros(n * m)
    for t in range(1, n * m):
        x[t] = 0.6 * x[t - 1] + rng.normal()
    i = np.arange(1, 13)
    w = np.exp(0.3 * i - 0.05 * i**2)
    w = w / w.sum()
    X = np.full((n, 12), np.nan)
    for q in range(n):
        for lag in range(12):
            idx = q * m + m - 1 - lag
            if idx >= 0:
                X[q, lag] = x[idx]
    y = 1 + 2 * (np.nan_to_num(X) @ w) + 0.5 * rng.normal(size=n)
    return sp.midas_lags(x, m=3, lags=12).assign(y=y)


# coefficients and standard errors printed by the R calls below, by the number
# of weight parameters
REF = {
    2: (
        [0.990269937592001, 2.030309393446877, 0.348274947031118, -0.053669255481980],
        [
            0.0377280562549413,
            0.0643370067262412,
            0.0768041705006943,
            0.00864022035598832,
        ],
    ),
    1: (
        [0.986207680936114, 2.164067106543596, -0.171119610967642],
        [0.0445014391234172, 0.0785030638026340, 0.0137896904850328],
    ),
}


def test_midas_nealmon_matches_midasr():
    # R: coef(f2) 0.990269937592001 2.030309393446877 0.348274947031118
    #    -0.053669255481980; sqrt(diag(vcov(f2))) 0.0377280562549413
    #    0.0643370067262412 0.0768041705006943 0.00864022035598832;
    #    sum(residuals(f2)^2) 53.9707252865566; Start = 4 (197 obs)
    d = _data()
    f = sp.midas(d, "y", [c for c in d.columns if c.startswith("x_")], n_theta=2)
    assert f.n_obs == 197
    # nls stops there; test_reference_stopping_points.py takes it to the end
    ref, se = REF[2]
    np.testing.assert_allclose(f.params.to_numpy(), ref, rtol=1e-5)
    np.testing.assert_allclose(f.std_errors.to_numpy(), se, rtol=5e-6)
    assert f.ssr == pytest.approx(53.9707252865566, rel=1e-11)
    assert f.ssr <= 53.9707252865566
    assert list(f.params.index) == ["(Intercept)", "x", "x:theta1", "x:theta2"]
    assert f.lag_weights["x"]["weight"].sum() == pytest.approx(1.0, rel=1e-12)


def test_midas_nealmon_one_parameter_matches_midasr():
    # R: start = list(x = c(1, 0)) -> coef 0.986207680936114 2.164067106543596
    #    -0.171119610967642; se 0.0445014391234172 0.0785030638026340
    #    0.0137896904850328; SSR 75.3720169892499
    d = _data()
    f = sp.midas(d, "y", [c for c in d.columns if c.startswith("x_")], n_theta=1)
    ref, se = REF[1]
    np.testing.assert_allclose(f.params.to_numpy(), ref, rtol=5e-6)
    np.testing.assert_allclose(f.std_errors.to_numpy(), se, rtol=5e-6)
    assert f.ssr == pytest.approx(75.3720169892499, rel=1e-10)
    assert f.ssr <= 75.3720169892499


def test_midas_nbeta_matches_midasr():
    # R: mls(x, 0:11, 3, nbeta), start c(1, 1.5, 3) -> coef 0.983330102249433
    #    2.061799919469121 1.021532714226473 2.355327493241277;
    #    se 0.0386515768625407 0.0639381700606477 0.00617890317241986
    #    0.134453699411803; SSR 56.5547343565096
    d = _data()
    f = sp.midas(d, "y", [c for c in d.columns if c.startswith("x_")], weights="nbeta")
    np.testing.assert_allclose(
        f.params.to_numpy(),
        [0.983330102249433, 2.061799919469121, 1.021532714226473, 2.355327493241277],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        f.std_errors.to_numpy(),
        [
            0.0386515768625407,
            0.0639381700606477,
            0.00617890317241986,
            0.134453699411803,
        ],
        rtol=1e-4,
    )
    assert f.ssr == pytest.approx(56.5547343565096, rel=1e-11)


def test_midas_weight_functions_match_midasr():
    # R: nealmon(c(2, 0.5, -0.1), 5) 0.391150183113919 0.477751912510196
    #    0.477751912510196 0.391150183113919 0.262195808751771
    #    nbeta(c(2, 1.5, 3), 5) 5.81902381726280e-08 1.09830396927783
    #    0.690327275093737 0.211368697438196 1.92535347424964e-31
    from statspai.timeseries.midas import _nbeta, _nealmon

    w, _ = _nealmon(np.array([0.5, -0.1]), 5)
    np.testing.assert_allclose(
        2 * w,
        [
            0.391150183113919,
            0.477751912510196,
            0.477751912510196,
            0.391150183113919,
            0.262195808751771,
        ],
        rtol=1e-13,
    )
    w, _ = _nbeta(np.array([1.5, 3.0]), 5)
    np.testing.assert_allclose(
        2 * w,
        [
            5.81902381726280e-08,
            1.09830396927783,
            0.690327275093737,
            0.211368697438196,
            1.92535347424964e-31,
        ],
        rtol=1e-12,
    )


def test_midas_lags_layout_matches_mls():
    # midasr::mls(1:6, 0:3, 3) rows: NA NA NA NA / 6 5 4 3 (most recent first)
    out = sp.midas_lags(np.arange(1.0, 7.0), m=3, lags=4)
    assert np.isnan(out.iloc[0, 3])
    assert out.iloc[0, :3].tolist() == [3.0, 2.0, 1.0]
    assert out.iloc[1].tolist() == [6.0, 5.0, 4.0, 3.0]
