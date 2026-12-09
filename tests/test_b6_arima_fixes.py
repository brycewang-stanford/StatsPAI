"""Batch 6 time-series fixes (textbook reports of 2026-12-09).

* sp.arfima standard errors in the units of the data (Ruppert-Matteson,
  SDAFE ch. 13): the numerical Hessian stepped every parameter by at least
  1e-4, so on a series with variance about 1e-4 the innovation variance
  was stepped by its own size. Reference: Stata 18 ``arfima`` (exact ML,
  OIM standard errors) on the series built by ``_frac_series`` below,
  written with ``%.17g``:

      import delimited frac.csv, clear asdouble
      gen t = _n
      tsset t
      global tight "technique(nr) nrtolerance(1e-10) tolerance(1e-12) ltolerance(1e-14)"
      arfima a, $tight
      arfima b tt, ar(1) $tight

* The exact ARFIMA likelihood by a compiled Durbin-Levinson recursion
  (Tsay, financial data with R, ch. 2: ARFIMA(1, d, 1) on 9,845 returns
  did not finish in an hour). Checked against the dense Cholesky factor of
  the Toeplitz covariance (an identity).
* ``std_errors`` aliases on ARFIMAResult and ARYWResult (Shumway-Stoffer E2).
* ``sp.arima(n_starts=)``: opt-in random starting values (Pfaff J1 / K1).
"""

import importlib

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import cholesky, solve_triangular, toeplitz

import statspai as sp
from statspai.timeseries._arima_starts import random_starts

# the module (``statspai.timeseries.arfima`` the attribute is the function)
ARF = importlib.import_module("statspai.timeseries.arfima")


def _fracnoise(n, d, rng, burn=2000):
    e = rng.standard_normal(n + burn)
    j = np.arange(1, n + burn)
    psi = np.r_[1.0, np.cumprod((j - 1 + d) / j)]
    return np.convolve(e, psi)[: n + burn][burn:]


@pytest.fixture(scope="module")
def frac():
    """a: 0.02 + 0.01 * FN(0.3); b: 3e-5 t + 0.004 * AR(1)-filtered FN(0.2)."""
    rng = np.random.default_rng(20261209)
    n = 400
    a = 0.02 + 0.01 * _fracnoise(n, 0.3, rng)
    u = _fracnoise(n + 1, 0.2, rng)
    v = np.zeros(n)
    for t in range(n):
        v[t] = (0.5 * v[t - 1] if t else 0.0) + u[t]
    tt = np.arange(1, n + 1, dtype=float)
    return pd.DataFrame({"a": a, "b": 3e-5 * tt + 0.004 * v, "tt": tt})


# Stata 18 arfima: (estimate, standard error)
STATA_A = {
    "ll": 1259.54561519941,
    "const": (0.023318951778414, np.sqrt(9.80127034722533e-06)),
    "d": (0.289436260785871, np.sqrt(0.00149832654131451)),
    "sigma2": (0.000107552861131408, np.sqrt(5.78421705666450e-11)),
}
STATA_B = {
    "ll": 1638.47372181401,
    "tt": (0.0000366453008088602, np.sqrt(3.51199381827982e-11)),
    "const": (-0.000956083321790838, np.sqrt(1.77775579542874e-06)),
    "ar.L1": (0.830503590147668, np.sqrt(0.00460353226761503)),
    "d": (-0.121726153039213, np.sqrt(0.0103525293355107)),
    "sigma2": (0.000016169891053712, np.sqrt(1.30735064975358e-12)),
}


def test_arfima_small_variance_matches_stata(frac):
    # variance of the series about 1e-4: through 1.49 SE(sigma2) was
    # 2.16e-6 against Stata's 7.61e-6 and SE(d) 1.2e-4 too large
    r = sp.arfima(frac["a"].to_numpy())
    assert r.log_likelihood == pytest.approx(STATA_A["ll"], rel=1e-8)
    for nm in ("const", "d", "sigma2"):
        b, se = STATA_A[nm]
        assert r.params[nm] == pytest.approx(b, rel=1e-6)
        assert r.se[nm] == pytest.approx(se, rel=1e-6)


def test_arfima_regressor_in_its_own_units_matches_stata(frac):
    # a trend coefficient of 3.7e-5 was stepped by 1e-4: the information
    # matrix came out indefinite and every standard error was missing
    r = sp.arfima("b", exog=["tt"], data=frac, ar=1)
    assert r.log_likelihood == pytest.approx(STATA_B["ll"], rel=1e-8)
    for nm in ("tt", "const", "ar.L1", "d", "sigma2"):
        b, se = STATA_B[nm]
        assert r.params[nm] == pytest.approx(b, rel=1e-6, abs=1e-12)
    for nm in ("tt", "const", "sigma2"):
        assert r.se[nm] == pytest.approx(STATA_B[nm][1], rel=1e-6)
    # ar.L1 and d are strongly correlated; Stata's likelihood sits 2.4e-8
    # from the exact one at its own estimates, and evaluated there our
    # Hessian (stable to 1e-6 over a 100-fold range of steps) gives SEs
    # 3e-5 / 4e-5 relative from Stata's. Hence rel=1e-4 for those two.
    for nm in ("ar.L1", "d"):
        assert r.se[nm] == pytest.approx(STATA_B[nm][1], rel=1e-4)


@pytest.mark.parametrize("scale", [1e-3, 1e3])
def test_arfima_standard_errors_scale_with_the_data(frac, scale):
    x = frac["a"].to_numpy()
    r1 = sp.arfima(x)
    r2 = sp.arfima(scale * x)
    unit = pd.Series({"const": scale, "d": 1.0, "sigma2": scale * scale})
    assert np.allclose(r2.params / unit, r1.params, rtol=1e-6)
    assert np.allclose(r2.se / unit, r1.se, rtol=1e-5)


@pytest.mark.parametrize("n", [300, 3000])
def test_durbin_levinson_kernel_is_the_cholesky_factorisation(n):
    # E = diag(L) L^{-1} Z and r = diag(L)^2 for G = L L' (an identity);
    # n = 3000 was the NumPy-loop branch before the kernel
    gamma = ARF.arfima_acvf(np.array([0.6]), np.array([-0.3]), 0.35, n)
    rng = np.random.default_rng(1)
    Z = np.column_stack([rng.standard_normal(n), np.ones(n)])
    E, r = ARF._dl_errors(gamma, Z)
    L = cholesky(toeplitz(gamma), lower=True)
    dg = np.diag(L)
    E_ref = solve_triangular(L, Z, lower=True) * dg[:, None]
    assert np.allclose(r, dg * dg, rtol=1e-10, atol=0.0)
    assert np.allclose(E, E_ref, rtol=1e-9, atol=1e-9 * np.abs(Z).max())


def test_durbin_levinson_rejects_indefinite_covariances():
    # autocovariances 1, 0.99, 0 are not positive definite
    E, r = ARF._dl_errors(np.array([1.0, 0.99, 0.0, 0.0]), np.ones((4, 1)))
    assert (r <= 0).any()
    out = ARF._profile(np.ones(4), None, np.array([1.0, 0.99, 0.0, 0.0]))
    assert out[0] == -np.inf


def test_std_errors_aliases(frac):
    r = sp.arfima(frac["a"].to_numpy())
    pd.testing.assert_series_equal(r.std_errors, r.se)
    y = sp.ar_yw(frac["a"].to_numpy(), order_max=2, aic=False)
    pd.testing.assert_series_equal(y.std_errors, y.se)


# ----------------------------------------------------------- sp.arima
def _arma11(seed=3, n=150):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n + 1)
    y = np.zeros(n + 1)
    for t in range(1, n + 1):
        y[t] = 0.5 * y[t - 1] + e[t] + 0.3 * e[t - 1]
    return y[1:]


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(n_starts=-1),
        dict(n_starts=True),
        dict(n_starts=2.5),
        dict(n_starts=3, auto=True),
        dict(n_starts=3, method="css"),
        dict(n_starts=3, order=([1, 3], 0, 1)),
    ],
)
def test_arima_n_starts_refuses_what_it_cannot_do(kwargs):
    kw = dict(order=(1, 0, 1))
    kw.update(kwargs)
    with pytest.raises(sp.exceptions.MethodIncompatibility):
        sp.arima(_arma11(), **kw)


def test_arima_n_starts_zero_is_the_default():
    y = _arma11()
    a = sp.arima(y, order=(1, 0, 1))
    b = sp.arima(y, order=(1, 0, 1), n_starts=0)
    pd.testing.assert_series_equal(a.params, b.params)
    assert "multistart" not in a.model_info


def test_arima_n_starts_never_lowers_the_likelihood():
    y = _arma11()
    a = sp.arima(y, order=(2, 0, 2))
    b = sp.arima(y, order=(2, 0, 2), n_starts=8)
    assert b.log_likelihood >= a.log_likelihood - 1e-9 * abs(a.log_likelihood)
    assert b.model_info["multistart"]["n_starts"] == 8


def test_random_starts_are_stationary_invertible_and_reproducible():
    names = ["const", "ar.L1", "ar.L2", "ma.L1", "ar.S.L12", "ma.S.L12", "sigma2"]
    base = np.array([1.0, 0, 0, 0, 0, 0, 2.0])
    a = random_starts(names, base, 25, seed=4)
    b = random_starts(names, base, 25, seed=4)
    for va, vb in zip(a, b):
        np.testing.assert_array_equal(va, vb)
        assert va[0] == 1.0 and va[-1] == 2.0
        ar_roots = np.roots(np.r_[-va[2], -va[1], 1.0])
        assert np.abs(ar_roots).min() > 1.0
        assert abs(va[3]) < 1.0 and abs(va[4]) < 1.0 and abs(va[5]) < 1.0
