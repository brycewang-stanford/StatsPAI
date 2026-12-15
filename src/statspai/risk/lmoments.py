"""L-moments and probability-weighted moments."""

from __future__ import annotations

from math import comb
from typing import Any, Tuple

import numpy as np
import pandas as pd

from .._dict_result import DictResult
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._common import as_returns


class LMomentsResult(DictResult):
    """Result of :func:`lmoments`: ``table`` (``order``, ``l_moment``,
    ``ratio``, ``se``), and the values as ``l1``, ``l2``, ``t3``, ``t4`` ...

    Examples
    --------
    >>> import statspai as sp
    >>> round(sp.lmoments([1.0, 2.0, 3.0, 4.0]).l2, 6)
    0.833333
    """

    _title = "Sample L-moments"


def sample_pwm(data: np.ndarray, count: int) -> Tuple[np.ndarray, np.ndarray]:
    """Unbiased probability-weighted moments ``b_0, ..., b_{count-1}`` and
    their influence values (one row per observation, in the order given)."""
    n = data.size
    order = np.argsort(data, kind="stable")
    x = data[order]
    ranks = np.arange(n, dtype=float)
    b = np.empty(count)
    weight: np.ndarray = np.ones(n)
    for r in range(count):
        if r:
            weight = weight * (ranks - r + 1.0) / (n - r)
        b[r] = float(np.mean(weight * x))
    # influence: x F^r + r E[X F^(r-1); X >= x] - (r + 1) b_r
    F = (ranks + 0.5) / n
    infl = np.empty((n, count))
    for r in range(count):
        own = x * F**r
        if r:
            tail = np.cumsum((x * F ** (r - 1))[::-1])[::-1] / n
            own = own + r * tail
        infl[order, r] = own
    return b, infl - infl.mean(axis=0)


def legendre(count: int) -> np.ndarray:
    """Coefficients that turn PWMs ``b`` into L-moments."""
    P = np.zeros((count, count))
    for r in range(count):
        for k in range(r + 1):
            P[r, k] = (-1.0) ** (r - k) * comb(r, k) * comb(r + k, k)
    return P


def l_moments(data: np.ndarray, count: int) -> Tuple[np.ndarray, np.ndarray]:
    """L-moments ``l_1..l_count`` and their influence values."""
    b, infl = sample_pwm(data, count)
    P = legendre(count)
    return P @ b, infl @ P.T


def lmoments(x: Any, n_moments: int = 4) -> LMomentsResult:
    """Sample L-moments and L-moment ratios.

    L-moments are expectations of linear combinations of order statistics:
    ``l1`` the mean, ``l2`` half the expected difference of two draws, and the
    ratios ``t3 = l3 / l2`` (L-skewness) and ``t4 = l4 / l2`` (L-kurtosis),
    which lie in (-1, 1). They exist whenever the mean does and react less to
    extreme observations than ordinary moments.

    Parameters
    ----------
    x : array-like
        The sample. Missing values raise.
    n_moments : int, default 4
        Number of L-moments, at most the sample size.

    Returns
    -------
    LMomentsResult
        ``table`` with ``l_moment`` (unbiased), ``ratio`` (``l_r / l_2`` from
        the third on) and ``se`` of the ratio (of the moment for the first
        two), and the same numbers as ``l1``, ``l2``, ``t3``, ...

    Notes
    -----
    The unbiased estimators of [@hosking1990lmoments], as R
    ``lmom::samlmu`` and ``lmomco::lmoms``. The standard errors come from the
    influence functions of the underlying linear order statistics and need a
    finite variance.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> r = sp.lmoments(np.random.default_rng(0).normal(size=20000))
    >>> bool(abs(r.l2 - 1 / np.sqrt(np.pi)) < 0.01), bool(abs(r.t4 - 0.1226) < 0.01)
    (True, True)

    References
    ----------
    [@hosking1990lmoments]
    """
    fn = "lmoments"
    data = as_returns(x, fn)
    if int(n_moments) != n_moments or not 1 <= n_moments <= 20:
        raise MethodIncompatibility(
            f"{fn}: n_moments={n_moments} must be an integer between 1 and 20.",
            recovery_hint="Four moments describe location, scale, skewness and "
            "kurtosis.",
        )
    m = int(n_moments)
    if data.size < max(m, 2):
        raise DataInsufficient(
            f"{fn}: {data.size} observation(s) do not give {m} L-moments.",
            recovery_hint="Ask for fewer moments or provide more data.",
            diagnostics={"n": int(data.size)},
        )
    lam, infl = l_moments(data, m)
    n = data.size
    ratio = np.full(m, np.nan)
    drop = infl.copy()
    if m >= 3:
        if not lam[1] > 0:
            raise DataInsufficient(
                f"{fn}: the sample is constant, so the ratios are undefined.",
                recovery_hint="Check the input series.",
            )
        ratio[2:] = lam[2:] / lam[1]
        drop[:, 2:] = (infl[:, 2:] - infl[:, 1:2] * ratio[2:]) / lam[1]
    se = np.sqrt((drop**2).sum(axis=0) / (n - 1) / n)
    table = pd.DataFrame(
        {"order": np.arange(1, m + 1), "l_moment": lam, "ratio": ratio, "se": se}
    )
    out = {
        f"l{r + 1}" if r < 2 else f"t{r + 1}": float(v)
        for r, v in enumerate(np.where(np.arange(m) < 2, lam, ratio))
    }
    return LMomentsResult(table=table, n=int(n), **out)


__all__ = ["lmoments", "LMomentsResult"]
