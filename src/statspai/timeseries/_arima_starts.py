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

from typing import Dict, List, Sequence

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
