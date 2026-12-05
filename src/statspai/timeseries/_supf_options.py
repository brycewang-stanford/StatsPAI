"""Options of the sup-F test in :func:`statspai.structural_break`: explicit
candidate break dates and a Newey-West (HAC) Wald statistic."""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

from ..exceptions import MethodIncompatibility

__all__ = ["resolve_candidates", "resolve_hac_lags", "wald_covariance"]


def resolve_candidates(
    candidates: Any, n: int, n_coef: int, t_from: int, t_to: int
) -> Tuple[np.ndarray, int, int]:
    """Candidate break dates as sorted unique first-regime sizes.

    ``None`` keeps the trimmed range ``t_from .. t_to``. Explicit dates must
    leave at least ``n_coef + 1`` observations in each regime. Returns the
    dates and the ``(from, to)`` range the p-value is computed for.
    """
    if candidates is None:
        return np.arange(t_from, t_to + 1), t_from, t_to
    try:
        raw = np.asarray(list(np.ravel(candidates)), dtype=float)
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"structural_break: candidates must be integers, got {candidates!r}.",
            recovery_hint="candidates=range(40, 81): first-regime sizes "
            "(the break falls before that many observations).",
        ) from exc
    if raw.size == 0 or np.any(raw != np.round(raw)):
        raise MethodIncompatibility(
            "structural_break: candidates must be a non-empty set of integers "
            "(first-regime sizes).",
            recovery_hint="candidates=range(40, 81)",
        )
    dates = np.unique(raw.astype(int))
    lo, hi = n_coef + 1, n - n_coef - 1
    bad = dates[(dates < lo) | (dates > hi)]
    if bad.size:
        raise MethodIncompatibility(
            f"structural_break: candidate dates {bad.tolist()[:5]} leave fewer "
            f"than {n_coef + 1} observations in a regime; with {n} "
            f"observations and {n_coef} coefficient(s) they must lie in "
            f"{lo} .. {hi}.",
            recovery_hint="Drop dates near the ends of the sample.",
        )
    return dates, int(dates[0]), int(dates[-1])


def resolve_hac_lags(vce: str, hac_lags: Any, n: int) -> Optional[int]:
    """The Newey-West truncation lag: ``hac_lags`` or
    ``floor(4 (n/100)^(2/9))``; ``None`` unless ``vce='hac'``."""
    if vce != "hac":
        if hac_lags is not None:
            raise MethodIncompatibility(
                "structural_break: hac_lags= applies to vce='hac' only.",
                recovery_hint="Pass vce='hac' or drop hac_lags.",
            )
        return None
    if hac_lags is None:
        return int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    try:
        lags = int(hac_lags)
    except (TypeError, ValueError):
        lags = -1
    if lags != hac_lags or not 0 <= lags < n - 1:
        raise MethodIncompatibility(
            f"structural_break: hac_lags must be an integer in 0 .. {n - 2}, "
            f"got {hac_lags!r}.",
            recovery_hint="Leave it out for floor(4 (n/100)^(2/9)).",
        )
    return lags


def wald_covariance(
    W: np.ndarray,
    e: np.ndarray,
    WtW_inv: np.ndarray,
    vce: str,
    hac_lags: Optional[int],
) -> np.ndarray:
    """Covariance of the coefficients of the augmented regression.

    ``nonrobust``: ``s^2 (W'W)^-1`` with ``s^2 = e'e / (n - k)``; ``hc0`` /
    ``hc1``: White, ``hc1`` times ``n / (n - k)``; ``hac``: Newey-West with
    Bartlett weights and no small-sample factor (R
    ``sandwich::NeweyWest(lag = L, prewhite = FALSE, adjust = FALSE)``).
    """
    n, kk = W.shape
    if vce == "nonrobust":
        V_nr: np.ndarray = WtW_inv * float(e @ e) / (n - kk)
        return V_nr
    if vce == "hac":
        from ..core._numba_kernels import hac_meat

        meat = hac_meat(W, e, hac_lags)
    else:
        meat = (W * (e**2)[:, None]).T @ W
    V: np.ndarray = WtW_inv @ meat @ WtW_inv
    if vce == "hc1":
        V = V * (n / (n - kk))
    return V
