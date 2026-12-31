"""Extreme-value bounds under attrition: cell means, variances, intervals.

Shared by ``sp.attrition_bounds`` (methods ``'manski'`` and
``'double_sampling'``) and ``sp.manski_bounds``.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from .._deferred import stats
from ..exceptions import DataInsufficient, MethodIncompatibility

CI_METHODS = ("imbens_manski", "bonferroni")


def check_ci_method(ci_method: str, function: str) -> None:
    if ci_method not in CI_METHODS:
        raise MethodIncompatibility(
            f"{function}: ci_method must be 'imbens_manski' or 'bonferroni'; "
            f"got {ci_method!r}.",
            recovery_hint="'imbens_manski' covers the effect, 'bonferroni' the "
            "whole identified set.",
        )


def bounds_interval(
    lower: float,
    upper: float,
    se_lower: float,
    se_upper: float,
    alpha: float,
    ci_method: str,
) -> Tuple[float, float]:
    """Confidence interval around an estimated identified set."""
    from ..bounds.lee_manski import _imbens_manski_cn

    if ci_method == "bonferroni":
        crit = float(stats.norm.ppf(1 - alpha / 2))
    else:
        crit = _imbens_manski_cn(upper - lower, max(se_lower, se_upper), alpha)
    return float(lower - crit * se_lower), float(upper + crit * se_upper)


def _neyman_arm(y: np.ndarray, n_missing: int, fill: float) -> Tuple[float, float]:
    """Mean and variance of the mean, missing outcomes set to ``fill``."""
    full = np.r_[y, np.full(n_missing, fill)]
    return float(full.mean()), float(full.var(ddof=1) / len(full))


def _mixture_arm(y: np.ndarray, n_missing: int, fill: float) -> Tuple[float, float]:
    """As :func:`_neyman_arm`, with the variance built from the respondents'."""
    n = len(y) + n_missing
    p = len(y) / n
    own = float(y.mean()) if len(y) else fill
    var = p * _var(y) + p * (1 - p) * (own - fill) ** 2
    return p * own + (1 - p) * fill, var / n


def _var(y: np.ndarray) -> float:
    return float(y.var(ddof=1)) if len(y) > 1 else 0.0


def _double_arm(
    first: np.ndarray, second: np.ndarray, n_silent: int, n_lost: int, fill: float
) -> Tuple[float, float]:
    """Mean and variance of the mean under double sampling.

    ``first`` holds the outcomes of the initial respondents and ``second``
    those of the sampled nonrespondents who answered; ``n_silent`` sampled
    nonrespondents did not, and ``n_lost`` subjects did not respond at first.
    """
    n = len(first) + n_lost
    share = len(first) / n
    if n_lost == 0:
        return float(first.mean()), _var(first) / n
    m = len(second) + n_silent
    reached = len(second) / m
    inner = float(second.mean()) if len(second) else fill
    mean2 = reached * inner + (1 - reached) * fill
    var2 = reached * _var(second) + reached * (1 - reached) * (inner - fill) ** 2
    mean1 = float(first.mean()) if len(first) else mean2
    var = share * _var(first) + share * (1 - share) * (mean1 - mean2) ** 2
    mean = share * mean1 + (1 - share) * mean2
    return mean, var / n + (1 - share) ** 2 * var2 / m


def extreme_bounds(
    y: np.ndarray,
    d: np.ndarray,
    r1: np.ndarray,
    y_lower: float,
    y_upper: float,
    *,
    attempted: Optional[np.ndarray] = None,
    r2: Optional[np.ndarray] = None,
    strata: Optional[np.ndarray] = None,
    mixture: bool = False,
) -> Dict[str, Any]:
    """Lower and upper bounds with their standard errors.

    With ``strata`` the bounds of the strata are averaged with the strata's
    sample shares as weights. ``mixture`` takes the variance of a filled
    outcome from the respondents' variance and share instead of the sample
    variance of the filled column.
    """
    codes = np.zeros(len(y), dtype=int) if strata is None else strata
    est = np.zeros(2)
    var = np.zeros(2)
    for s in np.unique(codes):
        own = codes == s
        share = own.mean()
        for arm, sign in ((1, 1.0), (0, -1.0)):
            cell = own & (d == arm)
            n_lost = int((cell & ~r1).sum())
            first = y[cell & r1]
            if cell.sum() < 2:
                raise DataInsufficient(
                    f"attrition_bounds: arm {arm} has {int(cell.sum())} unit(s) in "
                    "a stratum.",
                    recovery_hint="Every stratum needs two units of each arm; "
                    "merge small strata.",
                )
            if attempted is not None and r2 is not None:
                tried = cell & ~r1 & attempted
                if n_lost and tried.sum() < 2:
                    raise DataInsufficient(
                        f"attrition_bounds: {int(tried.sum())} of the {n_lost} "
                        f"initial nonrespondents of arm {arm} were followed up.",
                        recovery_hint="Double sampling needs a random sample of "
                        "at least two nonrespondents in every arm (and stratum).",
                    )
                second = y[tried & r2]
                n_silent = int((tried & ~r2).sum())
            # the lower bound of the effect fills the treated with the lowest
            # value and the controls with the highest
            fills = (y_lower, y_upper) if arm == 1 else (y_upper, y_lower)
            for j, fill in enumerate(fills):
                if attempted is not None and r2 is not None:
                    m, v = _double_arm(first, second, n_silent, n_lost, fill)
                else:
                    one_arm = _mixture_arm if mixture else _neyman_arm
                    m, v = one_arm(first, n_lost, fill)
                est[j] += share * sign * m
                var[j] += share**2 * v
    se = np.sqrt(var)
    return {
        "lower_bound": float(est[0]),
        "upper_bound": float(est[1]),
        "se_lower": float(se[0]),
        "se_upper": float(se[1]),
    }
