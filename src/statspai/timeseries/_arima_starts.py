"""Extra starting values for the final fit of a mixed ARMA model.

The exact likelihood of an ARMA(p, q) model with ``p, q >= 1`` has a ridge
where the AR and MA polynomials nearly share a factor ``(1 - r B)``: on
the ridge itself the model reduces to ARMA(p-1, q-1), and just off it the
likelihood often has a higher maximum with ``|r|`` near one (a near-
cancelling pair of roots, or a moving-average root on the unit circle).
A quasi-Newton search from the default, conditional-least-squares, zero or
nested starting values does not walk along that ridge: on weekly stock
returns an ARMA(1,1) stops at ``phi = -0.26, theta = 0.18`` while the
maximum is at ``phi = -0.97, theta = 0.94``. ``sp.arima`` adopts a maximum
found from these starts only when its moving-average roots stay off the
unit circle (``RIDGE_INTERIOR``); a higher one on the circle is recorded
in ``model_info['boundary_maximum']``.

The starts built here put the estimates of the ARMA(p-1, q-1) model on
that ridge for a few values of ``r``: the AR polynomial times
``(1 - r B)`` and the MA polynomial times ``(1 - c r B)`` with ``c``
slightly below one, so the start is stationary, invertible and not
exactly on the (flat) cancellation line. Seasonal coefficients,
regressors and the innovation variance keep the nested model's values.

Kept apart from ``arima.py`` so that the fitting code stays readable.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

# Roots of the common factor tried, and the shrinkage of the MA copy.
FACTOR_ROOTS: Sequence[float] = (-0.97, -0.9, -0.5, 0.5, 0.9, 0.97)
FACTOR_RATIO = 0.98

#: A maximum reached from these starts whose smallest moving-average root
#: modulus is below this bound sits on the invertibility boundary (the
#: search, in invertible coordinates, approaches such a supremum to within
#: about 1e-6). It is reported but not adopted.
RIDGE_INTERIOR = 1.001


def common_factor_starts(
    names: Sequence[str],
    known: Dict[str, float],
    p: int,
    q: int,
    roots: Sequence[float] = FACTOR_ROOTS,
    ratio: float = FACTOR_RATIO,
) -> List[np.ndarray]:
    """Starting vectors for ARMA(p, q) on the common-factor ridge.

    Parameters
    ----------
    names : sequence of str
        statsmodels' parameter names of the ARMA(p, q) model (``ar.L1``,
        ``ma.L1``, ``ar.S.L12``, ``x1``, ``sigma2`` ...).
    known : dict
        Estimates of the ARMA(p-1, q-1) model by parameter name; names
        absent from it start at zero.
    p, q : int
        Non-seasonal AR and MA orders of the model (full lags, at least
        one each).
    roots : sequence of float
        Values of ``r`` in the factor ``(1 - r B)``, inside (-1, 1).
    ratio : float
        The MA polynomial is multiplied by ``(1 - ratio * r B)``.

    Returns
    -------
    list of numpy.ndarray
        One vector per root, ordered as ``names``.

    Examples
    --------
    >>> from statspai.timeseries._arima_starts import common_factor_starts
    >>> out = common_factor_starts(["ar.L1", "ma.L1", "sigma2"],
    ...                            {"sigma2": 1.0}, 1, 1, roots=[0.5])
    >>> [round(float(v), 3) for v in out[0]]
    [0.5, -0.49, 1.0]
    """
    if p < 1 or q < 1:
        return []
    ar_c = np.array([known.get(f"ar.L{j}", 0.0) for j in range(1, p)], dtype=float)
    ma_c = np.array([known.get(f"ma.L{j}", 0.0) for j in range(1, q)], dtype=float)
    base = np.array([known.get(nm, 0.0) for nm in names], dtype=float)
    pos = {nm: i for i, nm in enumerate(names)}
    out: List[np.ndarray] = []
    for r in roots:
        # 1 - phi_1 B - ... = (1 - ar_c(B)) (1 - r B)
        ar_poly = np.convolve(np.r_[1.0, -ar_c], [1.0, -float(r)])
        # 1 + theta_1 B + ... = (1 + ma_c(B)) (1 - ratio r B)
        ma_poly = np.convolve(np.r_[1.0, ma_c], [1.0, -ratio * float(r)])
        v = base.copy()
        for j in range(1, p + 1):
            v[pos[f"ar.L{j}"]] = -ar_poly[j]
        for j in range(1, q + 1):
            v[pos[f"ma.L{j}"]] = ma_poly[j]
        out.append(v)
    return out


# A pair of complex roots shared by the two polynomials: its modulus and the
# frequencies tried, and how the starts are screened.
PAIR_MODULUS = 0.97
PAIR_FREQUENCIES: Sequence[float] = tuple(np.pi * np.arange(1, 6) / 6)
#: iterations each pair start gets, and how many of the best are searched on
PAIR_SCREEN_ITER = 25
PAIR_REFINED = 3


def common_pair_starts(
    names: Sequence[str],
    known: Dict[str, float],
    p: int,
    q: int,
    frequencies: Sequence[float] = PAIR_FREQUENCIES,
    modulus: float = PAIR_MODULUS,
    ratio: float = FACTOR_RATIO,
) -> List[np.ndarray]:
    """Starting vectors for ARMA(p, q) near a shared pair of complex roots.

    :func:`common_factor_starts` with the quadratic factor
    ``1 - 2 r cos(w) B + r^2 B^2`` in place of ``(1 - r B)``: the AR polynomial
    of the ARMA(p-2, q-2) estimates is multiplied by it, the MA polynomial by
    the same factor with ``ratio * r``. A cycle that nearly cancels (a pair of
    MA roots on the unit circle next to a pair of AR roots) is out of reach of
    the real factors.

    Parameters
    ----------
    names : sequence of str
        Parameter names of the ARMA(p, q) model.
    known : dict
        Estimates of the ARMA(p-2, q-2) model by parameter name; names
        absent from it start at zero.
    p, q : int
        Orders of the model, at least two each.
    frequencies : sequence of float
        Values of ``w``, in (0, pi).
    modulus : float
        ``r``, inside (0, 1).
    ratio : float
        Shrinkage of ``r`` in the MA factor.

    Returns
    -------
    list of numpy.ndarray
        One vector per frequency, ordered as ``names``.

    Examples
    --------
    >>> import numpy as np
    >>> from statspai.timeseries._arima_starts import common_pair_starts
    >>> out = common_pair_starts(["ar.L1", "ar.L2", "ma.L1", "ma.L2", "sigma2"],
    ...                          {"sigma2": 1.0}, 2, 2, frequencies=[np.pi / 3],
    ...                          modulus=0.5, ratio=1.0)
    >>> [round(float(v), 3) for v in out[0]]
    [0.5, -0.25, -0.5, 0.25, 1.0]
    """
    if p < 2 or q < 2:
        return []
    ar_c = np.array([known.get(f"ar.L{j}", 0.0) for j in range(1, p - 1)], float)
    ma_c = np.array([known.get(f"ma.L{j}", 0.0) for j in range(1, q - 1)], float)
    base = np.array([known.get(nm, 0.0) for nm in names], dtype=float)
    pos = {nm: i for i, nm in enumerate(names)}
    out: List[np.ndarray] = []
    for w in frequencies:
        r, s = float(modulus), float(modulus) * ratio
        ar_poly = np.convolve(
            np.r_[1.0, -ar_c], [1.0, -2.0 * r * np.cos(float(w)), r * r]
        )
        ma_poly = np.convolve(
            np.r_[1.0, ma_c], [1.0, -2.0 * s * np.cos(float(w)), s * s]
        )
        v = base.copy()
        for j in range(1, p + 1):
            v[pos[f"ar.L{j}"]] = -ar_poly[j]
        for j in range(1, q + 1):
            v[pos[f"ma.L{j}"]] = ma_poly[j]
        out.append(v)
    return out


#: Largest partial autocorrelation drawn for an opt-in random start; the
#: search itself reaches the boundary, the starts stay off it.
RANDOM_PACF_BOUND = 0.97


def random_starts(
    names: Sequence[str],
    base: np.ndarray,
    n_starts: int,
    seed: int = 0,
    bound: float = RANDOM_PACF_BOUND,
) -> List[np.ndarray]:
    """Random stationary, invertible starting vectors (``sp.arima``'s
    ``n_starts=``).

    Each lag polynomial (``ar``, ``ma``, ``ar.S``, ``ma.S``) gets
    coefficients whose partial autocorrelations are drawn uniformly on
    ``(-bound, bound)`` and mapped to a stationary polynomial (the map
    statsmodels uses for its own search); a moving-average polynomial takes the
    negated coefficients of a stationary one, so it is invertible. The
    other parameters (mean, regressors, innovation variance) keep
    ``base``. The draws are reproducible: the same ``seed`` gives the same
    starts.

    Parameters
    ----------
    names : sequence of str
        statsmodels' parameter names, e.g. ``ar.L1``, ``ma.L2``,
        ``ar.S.L12``, ``sigma2``.
    base : numpy.ndarray
        Values of every parameter outside the lag polynomials.
    n_starts : int
        Number of vectors.
    seed : int, default 0
    bound : float, default 0.97

    Returns
    -------
    list of numpy.ndarray

    Examples
    --------
    >>> import numpy as np
    >>> from statspai.timeseries._arima_starts import random_starts
    >>> out = random_starts(["ar.L1", "ma.L1", "sigma2"], np.array([0, 0, 1.0]), 2)
    >>> len(out), all(abs(v[0]) < 1 and abs(v[1]) < 1 for v in out)
    (2, True)
    """
    from statsmodels.tsa.statespace.tools import constrain_stationary_univariate

    groups: Dict[str, List[int]] = {}
    for i, nm in enumerate(names):
        for prefix in ("ar.S.L", "ma.S.L", "ar.L", "ma.L"):
            if nm.startswith(prefix):
                groups.setdefault(prefix, []).append(i)
                break
    rng = np.random.default_rng(seed)
    out: List[np.ndarray] = []
    for _ in range(int(n_starts)):
        v = np.asarray(base, dtype=float).copy()
        for prefix, pos in groups.items():
            r = rng.uniform(-bound, bound, size=len(pos))
            coef = np.asarray(
                constrain_stationary_univariate(r / np.sqrt(1.0 - r * r)),
                dtype=float,
            )
            v[pos] = -coef if prefix.startswith("ma") else coef
        out.append(v)
    return out


#: difference steps of :func:`newton_polish`, in standard errors
_POLISH_STEP = 0.05


def newton_polish(
    loglik: Callable[[np.ndarray], float], x0: np.ndarray, max_iter: int = 4
) -> Optional[np.ndarray]:
    """The maximum next to ``x0``, by Newton steps.

    A quasi-Newton search on function values stops 1e-6 standard errors from
    the maximum, where the likelihood changes by less than its rounding.
    Here the score is a fourth-order central difference with a step of 0.05
    standard errors, which resolves it to about 1e-9.

    Returns ``None``, so that the caller keeps ``x0``, unless ``x0`` is within
    a hundredth of a standard error of an interior maximum.
    """
    x = np.asarray(x0, dtype=float).copy()
    k = x.shape[0]
    f0 = loglik(x)
    if k == 0 or not np.isfinite(f0):
        return None
    # standard errors one at a time: they only set the difference steps
    unit = np.empty(k)
    for j in range(k):
        h = 1e-3 * max(1.0, abs(float(x[j])))
        for _ in range(3):
            e = np.zeros(k)
            e[j] = h
            curve = (loglik(x + e) - 2.0 * f0 + loglik(x - e)) / h**2
            if not (np.isfinite(curve) and curve < 0.0):
                return None
            h = _POLISH_STEP / float(np.sqrt(-curve))
        unit[j] = h
    E = np.diag(unit)
    moved = 0.0
    for _ in range(max_iter):
        f = loglik(x)
        up = np.array([loglik(x + e) for e in E])
        dn = np.array([loglik(x - e) for e in E])
        up2 = np.array([loglik(x + 2.0 * e) for e in E])
        dn2 = np.array([loglik(x - 2.0 * e) for e in E])
        grad = (8.0 * (up - dn) - (up2 - dn2)) / 12.0
        H = np.diag(up - 2.0 * f + dn)
        for i in range(k):
            for j in range(i):
                H[i, j] = H[j, i] = 0.25 * (
                    loglik(x + E[i] + E[j])
                    - loglik(x + E[i] - E[j])
                    - loglik(x - E[i] + E[j])
                    + loglik(x - E[i] - E[j])
                )
        if not (np.isfinite(grad).all() and np.isfinite(H).all()):
            return None
        try:
            np.linalg.cholesky(-H)
            step = np.linalg.solve(-H, grad)
        except np.linalg.LinAlgError:
            return None
        size = float(np.sqrt(max(step @ -H @ step, 0.0)))  # in standard errors
        moved += size
        if moved > 1e-2:
            return None
        x = x + unit * step
        if size < 1e-9:
            break
    return x if loglik(x) >= f0 - 1e-10 * max(1.0, abs(f0)) else None


def observed_covariance(
    loglik: Callable[[np.ndarray], float], x0: np.ndarray
) -> Optional[np.ndarray]:
    """Inverse of the observed information of ``loglik`` at its maximum ``x0``.

    Central second differences with steps of a few hundredths of a standard
    error. A first pass, one parameter at a time, only finds the shape of the
    likelihood; the second differentiates along directions in which that shape
    is the unit sphere, with steps of 0.02 and 0.01 extrapolated to zero
    (Richardson). Every direction, also one in which an autoregressive and a
    moving-average term nearly cancel, then has a step that suits it. The
    result is good to about 1e-6.

    statsmodels differentiates with a complex step of about 1e-6 of the
    parameter. Near a unit root the stationary start of the filter carries
    rounding errors that such a step magnifies: the standard errors of a
    seasonal model with an autoregressive coefficient of 0.988 were off by
    2.4e-3.

    Returns ``None`` when a likelihood value is missing (``loglik`` returns NaN
    outside the stationary region) or the information is not positive
    definite.
    """
    x = np.asarray(x0, dtype=float)
    k = x.shape[0]
    f0 = loglik(x)
    if k == 0 or not np.isfinite(f0):
        return None
    unit = np.empty(k)
    for j in range(k):
        h = 1e-3 * max(1.0, abs(float(x[j])))
        for _ in range(4):
            e = np.zeros(k)
            e[j] = h
            curve = (loglik(x + e) - 2.0 * f0 + loglik(x - e)) / h**2
            if not np.isfinite(curve):  # over the edge: a shorter step
                h *= 0.1
                continue
            if curve >= 0.0:
                return None
            h = _POLISH_STEP / float(np.sqrt(-curve))
        if not np.isfinite(curve):
            return None
        unit[j] = h / _POLISH_STEP

    def second(D: np.ndarray, h: float) -> np.ndarray:
        """Second differences along the rows of ``D``, two values a pair."""
        up = np.array([loglik(x + h * d) for d in D])
        dn = np.array([loglik(x - h * d) for d in D])
        H = np.diag(up - 2.0 * f0 + dn)
        for i in range(k):
            for j in range(i):
                both = h * (D[i] + D[j])
                H[i, j] = H[j, i] = 0.5 * (
                    loglik(x + both)
                    + loglik(x - both)
                    - (up[i] + dn[i])
                    - (up[j] + dn[j])
                    + 2.0 * f0
                )
        return np.asarray(H / h**2)

    try:
        D = np.diag(unit)
        L = np.linalg.cholesky(-second(D, _POLISH_STEP))
        D = np.linalg.solve(L, D)  # rows: directions with curvature about -1
        H = (4.0 * second(D, 0.01) - second(D, 0.02)) / 3.0
        root = np.linalg.solve(np.linalg.cholesky(-H), D)
    except (np.linalg.LinAlgError, ValueError):
        return None
    cov = root.T @ root
    return cov if np.isfinite(cov).all() else None
