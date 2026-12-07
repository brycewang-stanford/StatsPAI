"""Huber's M-estimate of location with the MAD as the scale.

:func:`huber_location` is R's ``MASS::huber``: start from the median, take
the scale as the median absolute deviation (times 1.4826) and hold it fixed,
and iterate the winsorised mean until it moves by less than ``tol`` scales.
It is also the centring used by ``sp.rosenbaum_stratified(score=
"aligned_rank", align="huber")``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, ClassVar, Tuple

import numpy as np

from .._result_serialize import ResultProtocolMixin
from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = ["huber_location", "HuberLocationResult"]

#: Consistency constant of the MAD at the normal (R's ``mad`` default).
_MAD_CONSTANT = 1.4826


@dataclass
class HuberLocationResult(ResultProtocolMixin):
    """Result of :func:`huber_location`.

    Attributes
    ----------
    mu : float
        Huber's M-estimate of location (``MASS::huber(y)$mu``).
    s : float
        The scale held fixed in the iteration: ``1.4826`` times the median
        absolute deviation from the median (``MASS::huber(y)$s``).
    k : float
        Tuning constant: observations more than ``k * s`` from ``mu`` are
        pulled in to that distance.
    n_obs : int
        Observations used.
    n_iter : int
        Iterations of the winsorised mean.

    Examples
    --------
    >>> import statspai as sp
    >>> res = sp.huber_location([2.1, 3.4, 1.9, 5.6, 2.8, 3.1, 12.0, 2.5])
    >>> type(res).__name__
    'HuberLocationResult'
    >>> res.n_obs
    8
    """

    _citation_keys: ClassVar[Tuple[str, ...]] = ()

    mu: float
    s: float
    k: float
    n_obs: int
    n_iter: int

    def to_dict(self) -> dict:
        """JSON-safe dict of every field (agent-native serialization)."""
        from .._result_serialize import result_to_dict

        return result_to_dict(self)

    def summary(self) -> str:
        return "\n".join(
            [
                "Huber M-estimate of location",
                "----------------------------",
                f"{'mu':>10s} = {self.mu:.6g}",
                f"{'s (MAD)':>10s} = {self.s:.6g}",
                f"{'k':>10s} = {self.k:g}",
                f"{'N':>10s} = {self.n_obs}",
                f"{'iterations':>10s} = {self.n_iter}",
            ]
        )

    def __float__(self) -> float:
        return float(self.mu)

    def __repr__(self) -> str:
        return f"HuberLocationResult(mu={self.mu:.6g}, s={self.s:.6g}, k={self.k:g})"


def _huber_mu(
    y: np.ndarray, k: float, tol: float, max_iter: int
) -> Tuple[float, float, int]:
    """``(mu, s, iterations)`` for finite ``y``; raises when the MAD is zero."""
    mu = float(np.median(y))
    s = _MAD_CONSTANT * float(np.median(np.abs(y - mu)))
    if s == 0:
        raise DataInsufficient(
            "huber_location: cannot estimate the scale, the median absolute "
            "deviation is zero (more than half the values are equal).",
            recovery_hint=(
                "The median is then the natural location; Huber's estimate "
                "needs a positive scale."
            ),
            diagnostics={"n_obs": int(y.size), "median": mu},
            alternative_functions=[],
        )
    for it in range(1, max_iter + 1):
        mu1 = float(np.mean(np.clip(y, mu - k * s, mu + k * s)))
        if abs(mu - mu1) < tol * s:
            # MASS::huber returns the iterate before the final update.
            return mu, s, it
        mu = mu1
    raise DataInsufficient(
        f"huber_location: no convergence in {max_iter} iterations.",
        recovery_hint="Increase max_iter or loosen tol.",
        diagnostics={"mu": mu, "s": s, "tol": tol},
        alternative_functions=[],
    )


def huber_location(
    y: Any, k: float = 1.5, tol: float = 1e-6, max_iter: int = 1000
) -> HuberLocationResult:
    """Huber's M-estimate of location, with the scale fixed at the MAD.

    Starting from the median, the estimate is the mean of the observations
    after those further than ``k * s`` from the current estimate are pulled
    in to that distance, iterated until it changes by less than ``tol * s``.
    The scale ``s`` is the median absolute deviation from the median times
    1.4826 and is not re-estimated. This is R's ``MASS::huber(y, k, tol)``
    and returns the same ``mu`` and ``s``.

    Parameters
    ----------
    y : array-like
        Values; missing values are dropped with a warning.
    k : float, default 1.5
        Tuning constant, in units of ``s``. Larger values move the estimate
        towards the mean, smaller ones towards the median.
    tol : float, default 1e-6
        Convergence tolerance, in units of ``s``.
    max_iter : int, default 1000
        Iterations allowed before the function gives up with an error.

    Returns
    -------
    HuberLocationResult
        ``mu`` is the estimate and ``s`` the scale; ``float(result)`` is
        ``mu``.

    Raises
    ------
    DataInsufficient
        When the median absolute deviation is zero (R stops with "cannot
        estimate scale"), or no observation is left.

    Notes
    -----
    As in ``MASS::huber``, the value returned is the iterate before the one
    that met the tolerance, so it agrees with R to the last digit rather
    than to ``tol``.

    Examples
    --------
    >>> import statspai as sp
    >>> y = [2.1, 3.4, 1.9, 5.6, 2.8, 3.1, 12.0, 2.5, 3.3, -4.0, 2.9, 3.0]
    >>> res = sp.huber_location(y)
    >>> round(res.mu, 4), round(res.s, 4)
    (2.889, 0.6672)
    """
    if not (np.isfinite(k) and k > 0):
        raise MethodIncompatibility(f"huber_location: k must be positive; got {k!r}.")
    if not (np.isfinite(tol) and tol > 0):
        raise MethodIncompatibility(
            f"huber_location: tol must be positive; got {tol!r}."
        )
    if int(max_iter) != max_iter or max_iter < 1:
        raise MethodIncompatibility(
            f"huber_location: max_iter must be a positive integer; got {max_iter!r}."
        )
    arr = np.asarray(y, dtype=float).ravel()
    if np.any(np.isinf(arr)):
        raise MethodIncompatibility("huber_location: y contains infinite values.")
    missing = np.isnan(arr)
    if missing.any():
        warnings.warn(
            f"huber_location: dropped {int(missing.sum())} missing values.",
            UserWarning,
            stacklevel=2,
        )
        arr = arr[~missing]
    if arr.size == 0:
        raise DataInsufficient(
            "huber_location: no non-missing values.",
            recovery_hint="Check the input.",
            diagnostics={"n_obs": 0},
            alternative_functions=[],
        )
    mu, s, n_iter = _huber_mu(arr, float(k), float(tol), int(max_iter))
    return HuberLocationResult(
        mu=mu, s=s, k=float(k), n_obs=int(arr.size), n_iter=int(n_iter)
    )
