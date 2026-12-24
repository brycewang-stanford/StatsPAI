"""ARMA polynomial utilities: psi (MA-infinity) weights, pi (AR-infinity)
weights, the theoretical autocorrelation and partial autocorrelation
functions, the spectral density, and the roots of the lag polynomials.

The counterparts of R's ``stats::ARMAtoMA``, ``stats::ARMAacf``,
``astsa::arma.spec`` / ``TSA::ARMAspec`` and ``polyroot``. Coefficients
follow the sign convention of ``sp.arima`` (and of R and Stata):

    x_t = ar_1 x_{t-1} + ... + ar_p x_{t-p} + e_t + ma_1 e_{t-1} + ... + ma_q e_{t-q}

Each function also takes a fitted :func:`statspai.arima` result in place
of ``ar``; its seasonal polynomials are multiplied out.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility

__all__ = ["arma_to_ma", "arma_to_ar", "arma_acf", "arma_roots", "arma_spectrum"]


def _coefs(v: Any, what: str) -> np.ndarray:
    if v is None:
        return np.zeros(0)
    a = np.atleast_1d(np.asarray(v, dtype=float)).ravel()
    if not np.isfinite(a).all():
        raise MethodIncompatibility(
            f"{what} coefficients must be finite, got {v!r}.",
            recovery_hint="Pass plain numbers, lag 1 first.",
        )
    # trailing zeros do not change the polynomial
    nz = np.flatnonzero(a)
    return a[: nz[-1] + 1] if nz.size else np.zeros(0)


def _polys_from_result(res: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Expanded AR and MA coefficients of a fitted ``sp.arima`` model."""
    params = res.params

    def poly(kind: str, sign: float) -> np.ndarray:
        out = np.array([1.0])
        for seasonal in (False, True):
            prefix = f"{kind}.S.L" if seasonal else f"{kind}.L"
            terms = {}
            for name, value in params.items():
                tail = str(name)[len(prefix) :]
                if str(name).startswith(prefix) and tail.isdigit():
                    terms[int(tail)] = float(value)
            if not terms:
                continue
            p = np.zeros(max(terms) + 1)
            p[0] = 1.0
            for lag, c in terms.items():
                p[lag] += sign * c
            out = np.convolve(out, p)
        return sign * out[1:]

    return poly("ar", -1.0), poly("ma", 1.0)


def _resolve(ar: Any, ma: Any) -> Tuple[np.ndarray, np.ndarray]:
    if hasattr(ar, "params") and hasattr(ar, "order"):
        if ma is not None:
            raise MethodIncompatibility(
                "ma= cannot be given together with a fitted model.",
                recovery_hint="Pass the fitted model alone, or plain "
                "coefficients in ar= and ma=.",
            )
        phi, theta = _polys_from_result(ar)
        return _coefs(phi, "AR"), _coefs(theta, "MA")
    return _coefs(ar, "AR"), _coefs(ma, "MA")


def _lag_max(lag_max: Any) -> int:
    if (
        isinstance(lag_max, (bool, np.bool_))
        or not isinstance(lag_max, (int, np.integer))
        or int(lag_max) < 1
    ):
        raise MethodIncompatibility(
            f"lag_max must be a positive integer, got {lag_max!r}.",
            recovery_hint="e.g. lag_max=20.",
        )
    return int(lag_max)


def _psi(phi: np.ndarray, theta: np.ndarray, m: int) -> np.ndarray:
    """psi_0 .. psi_m of (1 + sum theta B^j) / (1 - sum phi B^j)."""
    psi = np.zeros(m + 1)
    psi[0] = 1.0
    p, q = phi.shape[0], theta.shape[0]
    for j in range(1, m + 1):
        acc = theta[j - 1] if j <= q else 0.0
        for k in range(1, min(j, p) + 1):
            acc += phi[k - 1] * psi[j - k]
        psi[j] = acc
    return psi


def _min_modulus(poly: np.ndarray) -> float:
    """Smallest root modulus of ``poly[0] + poly[1] z + ...``."""
    if poly.shape[0] <= 1:
        return np.inf
    roots = np.roots(poly[::-1])
    return float(np.min(np.abs(roots))) if roots.size else np.inf


def arma_to_ma(ar: Any = None, ma: Any = None, lag_max: int = 10) -> pd.Series:
    """psi weights: the MA(infinity) representation of an ARMA model.

    ``x_t = e_t + psi_1 e_{t-1} + psi_2 e_{t-2} + ...``, the expansion of
    ``theta(B) / phi(B)``. The same numbers as R's
    ``ARMAtoMA(ar, ma, lag.max)``.

    Parameters
    ----------
    ar : sequence of float or ARIMAResult, optional
        Autoregressive coefficients, lag 1 first; or a fitted
        :func:`statspai.arima` model, whose (seasonal) polynomials are
        multiplied out.
    ma : sequence of float, optional
        Moving-average coefficients, lag 1 first.
    lag_max : int, default 10
        Number of weights.

    Returns
    -------
    pd.Series
        ``psi_1 .. psi_lag_max`` indexed by lag (``psi_0 = 1`` is left
        out, as in R).

    Notes
    -----
    The weights exist for any coefficients; they die out only when the AR
    polynomial is stationary (see :func:`statspai.arma_roots`). For an
    ARIMA model, pass the coefficients of the differenced series' ARMA
    part; the forecast variance at horizon ``h`` of a stationary model is
    ``sigma2 * (1 + psi_1^2 + ... + psi_{h-1}^2)``.

    References
    ----------
    brockwell1991time

    Examples
    --------
    >>> import statspai as sp
    >>> sp.arma_to_ma(ar=[0.5], ma=[0.4], lag_max=3).round(4).tolist()
    [0.9, 0.45, 0.225]
    """
    phi, theta = _resolve(ar, ma)
    m = _lag_max(lag_max)
    psi = _psi(phi, theta, m)[1:]
    return pd.Series(psi, index=pd.RangeIndex(1, m + 1, name="lag"), name="psi")


def arma_to_ar(ar: Any = None, ma: Any = None, lag_max: int = 10) -> pd.Series:
    """pi weights: the AR(infinity) representation of an ARMA model.

    ``x_t = pi_1 x_{t-1} + pi_2 x_{t-2} + ... + e_t``, in the sign
    convention of the ``ar`` coefficients, so a pure AR model returns its
    own coefficients followed by zeros. In R,
    ``-ARMAtoMA(ar = -ma, ma = -ar, lag.max)``.

    Parameters
    ----------
    ar : sequence of float or ARIMAResult, optional
        Autoregressive coefficients, lag 1 first; or a fitted
        :func:`statspai.arima` model.
    ma : sequence of float, optional
        Moving-average coefficients, lag 1 first.
    lag_max : int, default 10
        Number of weights.

    Returns
    -------
    pd.Series
        ``pi_1 .. pi_lag_max`` indexed by lag.

    Notes
    -----
    Shumway and Stoffer write ``pi(B) x_t = e_t`` with
    ``pi(B) = 1 + sum pi_j B^j``; their ``pi_j`` is minus the value
    returned here. The weights die out only when the MA polynomial is
    invertible.

    References
    ----------
    brockwell1991time

    Examples
    --------
    >>> import statspai as sp
    >>> sp.arma_to_ar(ma=[0.5], lag_max=3).tolist()
    [0.5, -0.25, 0.125]
    """
    phi, theta = _resolve(ar, ma)
    m = _lag_max(lag_max)
    c = _psi(-theta, -phi, m)[1:]
    return pd.Series(-c, index=pd.RangeIndex(1, m + 1, name="lag"), name="pi")


def _autocovariances(phi: np.ndarray, theta: np.ndarray, m: int) -> np.ndarray:
    """gamma(0 .. m) of a stationary ARMA process with unit innovation
    variance."""
    p, q = phi.shape[0], theta.shape[0]
    th = np.r_[1.0, theta]
    psi = _psi(phi, theta, q)
    # b_h = Cov(phi(B) x_t, x_{t-h}) = sum_{j >= h} theta_j psi_{j-h}
    b = np.zeros(max(m, p, q) + 1)
    for h in range(q + 1):
        b[h] = float(np.dot(th[h:], psi[: q + 1 - h]))
    gam = np.zeros(max(m, p) + 1)
    if p == 0:
        gam[: q + 1] = b[: q + 1]
        return gam[: m + 1]
    A = np.eye(p + 1)
    for k in range(p + 1):
        for j in range(1, p + 1):
            A[k, abs(k - j)] -= phi[j - 1]
    gam[: p + 1] = np.linalg.solve(A, b[: p + 1])
    for k in range(p + 1, max(m, p) + 1):
        acc = b[k]
        for j in range(1, p + 1):
            acc += phi[j - 1] * gam[k - j]
        gam[k] = acc
    return gam[: m + 1]


def arma_acf(
    ar: Any = None, ma: Any = None, lag_max: int = 10, pacf: bool = False
) -> pd.Series:
    """Theoretical autocorrelation (or partial autocorrelation) function
    of a stationary ARMA model.

    The same numbers as R's ``ARMAacf(ar, ma, lag.max, pacf)``.

    Parameters
    ----------
    ar : sequence of float or ARIMAResult, optional
        Autoregressive coefficients, lag 1 first; or a fitted
        :func:`statspai.arima` model (its ARMA part).
    ma : sequence of float, optional
        Moving-average coefficients, lag 1 first.
    lag_max : int, default 10
        Last lag.
    pacf : bool, default False
        Return the partial autocorrelations (lags ``1 .. lag_max``)
        instead of the autocorrelations (lags ``0 .. lag_max``).

    Returns
    -------
    pd.Series
        Indexed by lag.

    Raises
    ------
    MethodIncompatibility
        When the AR polynomial has a root on or inside the unit circle:
        the process has no stationary autocorrelations.

    References
    ----------
    brockwell1991time

    Examples
    --------
    >>> import statspai as sp
    >>> sp.arma_acf(ar=[0.5], lag_max=3).tolist()
    [1.0, 0.5, 0.25, 0.125]
    """
    phi, theta = _resolve(ar, ma)
    m = _lag_max(lag_max)
    modulus = _min_modulus(np.r_[1.0, -phi])
    if not modulus > 1.0:
        raise MethodIncompatibility(
            "arma_acf: the AR polynomial has a root of modulus "
            f"{modulus:.6g}, on or inside the unit circle; the process is "
            "not stationary and has no autocorrelation function.",
            recovery_hint="sp.arma_roots(ar) shows the roots; a stationary "
            "model needs every AR root outside the unit circle.",
            diagnostics={"min_ar_root_modulus": modulus},
        )
    gam = _autocovariances(phi, theta, m)
    rho = gam / gam[0]
    if not pacf:
        return pd.Series(rho, index=pd.RangeIndex(0, m + 1, name="lag"), name="acf")
    # Durbin-Levinson
    out = np.zeros(m)
    prev = np.zeros(0)
    v = 1.0
    for k in range(1, m + 1):
        num = rho[k] - float(np.dot(prev, rho[k - 1 : 0 : -1])) if k > 1 else rho[1]
        a = num / v
        prev = np.r_[prev - a * prev[::-1], a]
        v *= 1.0 - a * a
        out[k - 1] = a
    return pd.Series(out, index=pd.RangeIndex(1, m + 1, name="lag"), name="pacf")


def arma_roots(ar: Any = None, ma: Any = None) -> pd.DataFrame:
    """Roots of the AR and MA lag polynomials.

    The roots of ``1 - ar_1 z - ... - ar_p z^p`` and of
    ``1 + ma_1 z + ... + ma_q z^q`` (R ``polyroot(c(1, -ar))`` and
    ``polyroot(c(1, ma))``). The model is stationary when every AR root
    lies outside the unit circle and invertible when every MA root does.

    Parameters
    ----------
    ar : sequence of float or ARIMAResult, optional
        Autoregressive coefficients, lag 1 first; or a fitted
        :func:`statspai.arima` model, whose seasonal polynomials are
        multiplied out.
    ma : sequence of float, optional
        Moving-average coefficients, lag 1 first.

    Returns
    -------
    pd.DataFrame
        One row per root, columns ``polynomial`` (``'ar'`` or ``'ma'``),
        ``real``, ``imag``, ``modulus`` and ``frequency`` (the argument
        divided by ``2 pi``, in cycles per period), sorted by polynomial
        and modulus. ``attrs['stationary']`` and ``attrs['invertible']``
        hold the two verdicts.

    Notes
    -----
    Stata's ``estat aroots`` reports the inverse roots (the eigenvalues
    of the companion matrix), whose moduli are ``1 / modulus``.

    References
    ----------
    brockwell1991time

    Examples
    --------
    >>> import statspai as sp
    >>> sp.arma_roots(ar=[0.5])["modulus"].tolist()
    [2.0]
    """
    phi, theta = _resolve(ar, ma)
    rows = []
    for kind, poly in (("ar", np.r_[1.0, -phi]), ("ma", np.r_[1.0, theta])):
        if poly.shape[0] <= 1:
            continue
        for r in sorted(np.roots(poly[::-1]), key=lambda z: (abs(z), np.angle(z))):
            rows.append(
                {
                    "polynomial": kind,
                    "real": float(np.real(r)),
                    "imag": float(np.imag(r)),
                    "modulus": float(abs(r)),
                    "frequency": float(np.angle(r) / (2.0 * np.pi)),
                }
            )
    out = pd.DataFrame(
        rows, columns=["polynomial", "real", "imag", "modulus", "frequency"]
    )
    ar_mod = out.loc[out["polynomial"] == "ar", "modulus"]
    ma_mod = out.loc[out["polynomial"] == "ma", "modulus"]
    out.attrs["stationary"] = bool((ar_mod > 1.0).all())
    out.attrs["invertible"] = bool((ma_mod > 1.0).all())
    return out


def arma_spectrum(
    ar: Any = None,
    ma: Any = None,
    sigma2: Optional[float] = None,
    n_freq: int = 500,
    frequency: float = 1.0,
    scale: str = "cycles",
    normalize: bool = False,
) -> pd.DataFrame:
    """Theoretical spectral density of a stationary ARMA model.

    ``f(nu) = sigma2 |theta(exp(-2 pi i nu))|**2 / |phi(exp(-2 pi i nu))|**2``
    on ``n_freq`` equally spaced frequencies ``nu`` from 0 to 1/2 cycles per
    observation: R ``astsa::arma.spec(ar, ma, var.noise, n.freq)`` and
    ``TSA::ARMAspec(list(ar=, ma=, sigma2=))``.

    Parameters
    ----------
    ar : sequence of float or ARIMAResult, optional
        Autoregressive coefficients, lag 1 first; or a fitted
        :func:`statspai.arima` model, whose (seasonal) polynomials are
        multiplied out.
    ma : sequence of float, optional
        Moving-average coefficients, lag 1 first.
    sigma2 : float, optional
        Innovation variance. Default 1, or the estimated innovation
        variance of a fitted model passed as ``ar``.
    n_freq : int, default 500
        Number of frequencies, the end points 0 and 1/2 included (astsa's
        ``n.freq``; ``n_freq=501`` gives TSA's grid ``seq(0, 0.5, 0.001)``).
    frequency : float, default 1
        Observations per unit of time, as in :func:`statspai.periodogram`:
        frequencies are multiplied by it and the density divided by it, so
        the density still integrates to the variance and overlays a
        periodogram computed with the same ``frequency``.
    scale : {'cycles', 'radians'}, default 'cycles'
        ``'cycles'``: density per cycle per observation, integrating to the
        variance over ``(-1/2, 1/2]`` (astsa, TSA, R ``spec.ar``).
        ``'radians'``: density per radian, the former divided by
        ``2 pi`` (Hamilton, Brockwell and Davis).
    normalize : bool, default False
        Divide by the variance of the process, so that the density
        integrates to one. With ``scale='radians'`` that is the parametric
        spectral density of Stata ``psdensity``.

    Returns
    -------
    pandas.DataFrame
        Columns ``freq``, ``omega`` (``2 pi freq``), ``cycle_length``
        (``1 / freq``, infinite at 0) and ``spectrum``: the same layout as
        ``sp.periodogram(...).table``. ``attrs`` holds ``sigma2``,
        ``scale`` and ``frequency``.

    Raises
    ------
    MethodIncompatibility
        An AR root on or inside the unit circle (the spectrum is infinite
        at that root's frequency), a non-positive ``sigma2``,
        ``frequency`` or ``n_freq`` below 2.

    Notes
    -----
    A non-invertible moving-average part is accepted: its spectrum is well
    defined and equals that of the invertible model with the reciprocal
    roots and a rescaled ``sigma2`` (astsa refuses such models, TSA does
    not). astsa's ``arma.spec(frequency=)`` only relabels the frequency
    axis; multiply ``spectrum`` by ``frequency`` to get its numbers.

    References
    ----------
    brockwell1991time

    Examples
    --------
    >>> import statspai as sp
    >>> tab = sp.arma_spectrum(ar=[0.5], n_freq=3)
    >>> tab["spectrum"].round(4).tolist()
    [4.0, 0.8, 0.4444]
    """
    phi, theta = _resolve(ar, ma)
    if sigma2 is None:
        fitted = getattr(ar, "sigma2", None) if hasattr(ar, "params") else None
        sigma2 = 1.0 if fitted is None else float(fitted)
    s2 = float(sigma2)
    if not (np.isfinite(s2) and s2 > 0.0):
        raise MethodIncompatibility(
            f"arma_spectrum: sigma2={sigma2!r} is not a positive number.",
            recovery_hint="The innovation variance, e.g. sigma2=1.",
        )
    if (
        isinstance(n_freq, (bool, np.bool_))
        or not isinstance(n_freq, (int, np.integer))
        or int(n_freq) < 2
    ):
        raise MethodIncompatibility(
            f"arma_spectrum: n_freq={n_freq!r} is not an integer of at least 2.",
            recovery_hint="Use the default of 500.",
        )
    try:
        per_unit = float(frequency)
    except (TypeError, ValueError):
        per_unit = float("nan")
    if not (np.isfinite(per_unit) and per_unit > 0.0):
        raise MethodIncompatibility(
            f"arma_spectrum: frequency={frequency!r} is not a positive number.",
            recovery_hint="Observations per unit of time; 1 keeps everything "
            "per observation.",
        )
    if scale not in ("cycles", "radians"):
        raise MethodIncompatibility(
            f"arma_spectrum: scale={scale!r} is not 'cycles' or 'radians'.",
            recovery_hint="Use 'cycles' (astsa, TSA) or 'radians' (textbook).",
        )
    if not isinstance(normalize, (bool, np.bool_)):
        raise MethodIncompatibility(
            f"arma_spectrum: normalize must be True or False, got {normalize!r}.",
            recovery_hint="True divides by the variance of the process.",
        )
    modulus = _min_modulus(np.r_[1.0, -phi])
    if not modulus > 1.0:
        raise MethodIncompatibility(
            "arma_spectrum: the AR polynomial has a root of modulus "
            f"{modulus:.6g}, on or inside the unit circle; the process is "
            "not stationary and its spectral density is not finite.",
            recovery_hint="sp.arma_roots(ar) shows the roots; a stationary "
            "model needs every AR root outside the unit circle.",
            diagnostics={"min_ar_root_modulus": modulus},
        )
    freq = np.linspace(0.0, 0.5, int(n_freq))

    def transfer(poly: np.ndarray) -> np.ndarray:
        if poly.size == 0:
            return np.ones(freq.size)
        lags = np.arange(1, poly.size + 1)
        z = np.exp(-2j * np.pi * np.outer(freq, lags))
        return np.asarray(np.abs(1.0 + z @ poly) ** 2)

    spec = s2 * transfer(theta) / transfer(-phi)
    if scale == "radians":
        spec = spec / (2.0 * np.pi)
    if normalize:
        spec = spec / (s2 * _autocovariances(phi, theta, theta.size)[0])
    f_unit = freq * per_unit
    with np.errstate(divide="ignore"):
        cycle = 1.0 / f_unit
    out = pd.DataFrame(
        {
            "freq": f_unit,
            "omega": 2.0 * np.pi * f_unit,
            "cycle_length": cycle,
            "spectrum": spec / per_unit,
        }
    )
    out.attrs.update({"sigma2": s2, "scale": scale, "frequency": per_unit})
    return out
