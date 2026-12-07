"""Kernel HAC covariance for ``sp.regress(robust='hac')`` beyond Newey-West.

The default ``robust='hac'`` (Bartlett kernel, an integer number of lags,
no prewhitening) keeps its own fast path in :mod:`statspai.regression.ols`.
Every other choice -- the Parzen or quadratic spectral kernel, a real
bandwidth, the Andrews (1991) or Newey-West (1994) automatic bandwidth,
VAR prewhitening -- is the long-run variance of the scores ``x_t u_t``,
which :func:`statspai.lrvar` already estimates. This module only sets the
conventions of R ``sandwich`` (scores not demeaned, the intercept's score
left out of the automatic bandwidth) and turns the long-run variance into
the meat of the sandwich. No kernel is implemented here.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, Optional, Tuple, Union, cast

import numpy as np

from ..exceptions import MethodIncompatibility, StatsPAIWarning

#: kernels ``robust='hac'`` accepts, with their :func:`statspai.lrvar` name
HAC_KERNELS: Dict[str, str] = {
    "bartlett": "bartlett",
    "newey-west": "bartlett",
    "parzen": "parzen",
    "qs": "qs",
    "quadratic spectral": "qs",
    "quadratic-spectral": "qs",
    "truncated": "truncated",
    "hansen-hodrick": "truncated",
}

#: automatic bandwidth rules, with their :func:`statspai.lrvar` name
HAC_RULES: Dict[str, str] = {
    "andrews": "andrews",
    "nw1994": "newey-west",
    "newey-west": "newey-west",
}


def resolve_hac_options(
    *,
    hac_kernel: Any,
    hac_bandwidth: Any,
    hac_prewhite: Any,
    hac_lags: Any,
) -> Optional[Dict[str, Any]]:
    """Check the HAC options; ``None`` means the classic Newey-West path.

    Returns the arguments of :func:`kernel_hac_meat` otherwise:
    ``kernel``, ``bandwidth`` (a number or an :func:`statspai.lrvar` rule),
    ``integer_lag``, ``prewhite`` and ``rule`` (the name to report).
    """
    key = str(hac_kernel).strip().lower() if hac_kernel is not None else "bartlett"
    kernel = HAC_KERNELS.get(key)
    if kernel is None:
        raise MethodIncompatibility(
            f"regress: hac_kernel={hac_kernel!r} is not known.",
            recovery_hint="Use 'bartlett' (Newey-West), 'parzen', 'qs' "
            "(quadratic spectral) or 'truncated' (Hansen-Hodrick).",
            diagnostics={"hac_kernel": repr(hac_kernel)},
        )
    if isinstance(hac_prewhite, bool):
        hac_prewhite = int(hac_prewhite)
    if not isinstance(hac_prewhite, (int, np.integer)) or int(hac_prewhite) < 0:
        raise MethodIncompatibility(
            f"regress: hac_prewhite must be a non-negative integer (the VAR "
            f"order), got {hac_prewhite!r}.",
            recovery_hint="hac_prewhite=1 is R sandwich's prewhite=TRUE.",
        )
    prewhite = int(hac_prewhite)

    auto_lag = isinstance(hac_lags, str)
    if auto_lag:
        lag_rule = HAC_RULES.get(hac_lags.strip().lower())
        if lag_rule != "newey-west":
            raise MethodIncompatibility(
                f"regress: hac_lags={hac_lags!r} is not known; it takes a "
                "non-negative integer or 'nw1994'.",
                recovery_hint="hac_lags='nw1994' is R NeweyWest(lag = NULL); "
                "for the Andrews bandwidth use hac_bandwidth='andrews'.",
            )
    if hac_bandwidth is not None and hac_lags is not None:
        raise MethodIncompatibility(
            "regress: give hac_lags= (a number of lags) or hac_bandwidth= "
            "(the kernel's scale), not both.",
            recovery_hint="With the Bartlett kernel hac_lags=L is "
            "hac_bandwidth=L + 1.",
        )

    if (
        kernel == "bartlett"
        and hac_bandwidth is None
        and not auto_lag
        and prewhite == 0
    ):
        return None  # the classic path: Newey-West with integer lags

    if auto_lag:
        if kernel != "bartlett":
            raise MethodIncompatibility(
                "regress: hac_lags='nw1994' is the Newey-West (Bartlett) lag "
                f"rule; with hac_kernel={hac_kernel!r} use "
                "hac_bandwidth='nw1994'.",
                recovery_hint="hac_bandwidth='nw1994' is R "
                "kernHAC(bw = bwNeweyWest).",
            )
        return {
            "kernel": kernel,
            "bandwidth": "newey-west",
            "integer_lag": True,
            "prewhite": prewhite,
            "rule": "nw1994 (integer lag)",
        }
    if hac_bandwidth is None:
        if hac_lags is not None and kernel == "truncated":
            # weight 1 on lags 1 .. L and 0 beyond: k(j / L) with k(x) = 1
            # for |x| <= 1 (Hansen and Hodrick; Hayashi, section 6.6)
            if int(hac_lags) < 1:
                raise MethodIncompatibility(
                    "regress: hac_kernel='truncated' needs hac_lags >= 1 "
                    f"(got {hac_lags!r}); with 0 lags it is robust='hc0'.",
                    recovery_hint="Pass the number of autocovariances, "
                    "e.g. hac_lags=4.",
                )
            return {
                "kernel": kernel,
                "bandwidth": float(int(hac_lags)),
                "integer_lag": False,
                "prewhite": prewhite,
                "rule": "fixed",
            }
        if hac_lags is not None:
            if kernel != "bartlett":
                raise MethodIncompatibility(
                    "regress: hac_lags= counts the lags of the Bartlett "
                    f"kernel; for hac_kernel={hac_kernel!r} give the scale "
                    "in hac_bandwidth= (a number, 'andrews' or 'nw1994').",
                    recovery_hint="Use hac_bandwidth=.",
                )
            # Bartlett with L lags and prewhitening: scale L + 1
            return {
                "kernel": kernel,
                "bandwidth": float(int(hac_lags) + 1),
                "integer_lag": False,
                "prewhite": prewhite,
                "rule": "fixed",
            }
        if kernel == "bartlett":
            # prewhitening with the default lag rule floor(4 (T/100)^(2/9))
            return {
                "kernel": kernel,
                "bandwidth": "rule",
                "integer_lag": False,
                "prewhite": prewhite,
                "rule": "fixed",
            }
        # R vcovHAC / kernHAC: the Andrews bandwidth by default
        return {
            "kernel": kernel,
            "bandwidth": "andrews",
            "integer_lag": False,
            "prewhite": prewhite,
            "rule": "andrews",
        }
    if isinstance(hac_bandwidth, str):
        rule = HAC_RULES.get(hac_bandwidth.strip().lower())
        if rule is None:
            raise MethodIncompatibility(
                f"regress: hac_bandwidth={hac_bandwidth!r} is not known.",
                recovery_hint="Use a positive number, 'andrews' or 'nw1994'.",
            )
        return {
            "kernel": kernel,
            "bandwidth": rule,
            "integer_lag": False,
            "prewhite": prewhite,
            "rule": "andrews" if rule == "andrews" else "nw1994",
        }
    if isinstance(hac_bandwidth, bool) or not isinstance(
        hac_bandwidth, (int, float, np.integer, np.floating)
    ):
        raise MethodIncompatibility(
            f"regress: hac_bandwidth must be a positive number, 'andrews' or "
            f"'nw1994'; got {hac_bandwidth!r}.",
            recovery_hint="hac_bandwidth=S weights lag j by k(j / S).",
        )
    bw = float(hac_bandwidth)
    if not np.isfinite(bw) or bw <= 0:
        raise MethodIncompatibility(
            f"regress: hac_bandwidth must be positive, got {hac_bandwidth!r}.",
            recovery_hint="hac_bandwidth=S weights lag j by k(j / S).",
        )
    return {
        "kernel": kernel,
        "bandwidth": bw,
        "integer_lag": False,
        "prewhite": prewhite,
        "rule": "fixed",
    }


def kernel_hac_meat(
    X: np.ndarray,
    residuals: np.ndarray,
    *,
    kernel: str,
    bandwidth: Union[float, str],
    integer_lag: bool,
    prewhite: int,
    const_col: Optional[int],
) -> Tuple[np.ndarray, float]:
    """``sum_j k(j / S) Gamma_j`` of the scores, and the bandwidth ``S``.

    ``Gamma_j = sum_t s_t s_{t-j}'`` with ``s_t = x_t u_t``, not divided by
    ``n``, so ``(X'X)^-1 meat (X'X)^-1`` is the covariance. The scores are
    not demeaned (they sum to zero when the design has a constant), and
    with more than one column the constant's score gets weight 0 in the
    automatic bandwidth, as in R ``sandwich::bwAndrews`` / ``bwNeweyWest``.
    """
    from ..timeseries.lrvar import lrvar

    scores = np.asarray(X, dtype=float) * np.asarray(residuals, dtype=float)[:, None]
    n, k = scores.shape
    weights = np.ones(k)
    if k > 1 and const_col is not None:
        weights[const_col] = 0.0
    fit = lrvar(
        scores,
        kernel=kernel,
        bandwidth=bandwidth,
        prewhite=prewhite,
        demean=False,
        adjust=False,
        integer_lag=integer_lag,
        bw_weights=cast(Any, weights) if isinstance(bandwidth, str) else None,
    )
    meat = np.atleast_2d(np.asarray(fit.lrvar, dtype=float)) * n
    if kernel == "truncated":
        # The truncated kernel's spectral window takes negative values, so
        # the estimate need not be positive semi-definite.
        eig = np.linalg.eigvalsh((meat + meat.T) / 2.0)
        if eig.min() < -1e-12 * max(abs(eig.max()), 1e-300):
            warnings.warn(
                "regress: the truncated-kernel (Hansen-Hodrick) long-run "
                "variance is not positive semi-definite here (smallest "
                f"eigenvalue {eig.min():.3g}); some variances or linear "
                "combinations can come out negative.",
                StatsPAIWarning,
                stacklevel=4,
            )
    return meat, float(fit.bandwidth)


__all__ = ["HAC_KERNELS", "HAC_RULES", "resolve_hac_options", "kernel_hac_meat"]
