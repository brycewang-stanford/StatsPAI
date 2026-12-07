"""Power and sample size for a test of one correlation (Fisher's z).

Follows Stata 18 ``power onecorrelation``: under the alternative
``atanh(r_hat)`` is approximately normal with mean ``atanh(ra)`` and
variance ``1 / (N - 3)``, so the power of the two-sided level-``alpha`` test
of ``H0: r = r0`` is

``Phi(d - z_{1-alpha/2}) + Phi(-d - z_{1-alpha/2})``,
``d = (atanh(ra) - atanh(r0)) sqrt(N - 3)``.

Both rejection regions count (power equals ``alpha`` at ``ra = r0``), as in
``power.py::_two_sided_power``.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from ..exceptions import ConvergenceFailure, MethodIncompatibility
from .power import PowerResult

__all__ = ["power_onecorrelation"]

_SIDES = ("two-sided", "greater", "less")


def _check_r(value: Any, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(arr)) or np.any(np.abs(arr) >= 1.0):
        raise MethodIncompatibility(
            f"power_onecorrelation: {name} must lie strictly between -1 and 1, "
            f"got {value!r}.",
            recovery_hint="Pass a correlation in (-1, 1).",
        )
    return arr


def _power(n: Any, ra: Any, r0: float, alpha: float, alternative: str) -> np.ndarray:
    n = np.asarray(n, dtype=float)
    d = (np.arctanh(ra) - np.arctanh(r0)) * np.sqrt(n - 3.0)
    if alternative == "two-sided":
        z = norm.ppf(1.0 - alpha / 2.0)
        out: np.ndarray = norm.cdf(d - z) + norm.cdf(-d - z)
    elif alternative == "greater":
        out = norm.cdf(d - norm.ppf(1.0 - alpha))
    else:
        out = norm.cdf(-d - norm.ppf(1.0 - alpha))
    return out


def power_onecorrelation(
    n: Any = None,
    effect_size: Any = None,
    r0: float = 0.0,
    alpha: float = 0.05,
    power: Optional[float] = None,
    alternative: str = "two-sided",
    direction: str = "upper",
) -> PowerResult:
    """Power, sample size or detectable correlation for a test of one
    correlation coefficient (Fisher's z test, Stata ``power onecorrelation``).

    Give two of ``n``, ``effect_size`` and ``power``; the third is computed.

    Parameters
    ----------
    n : int, array-like or None
        Sample size (number of pairs). ``None`` solves for the smallest
        sample size reaching ``power`` (the fractional solution is in
        ``params['n_exact']``, the reported ``n`` rounds it up, as Stata).
    effect_size : float, array-like or None
        The correlation under the alternative (Stata's ``ra``). ``None``
        solves for the correlation detectable with ``power`` at ``n``.
    r0 : float, default 0.0
        The correlation under the null.
    alpha : float, default 0.05
        Significance level.
    power : float, optional
        Target power, used when ``n`` or ``effect_size`` is ``None``.
    alternative : {'two-sided', 'greater', 'less'}, default 'two-sided'
        Two-sided test, or a one-sided test of ``r > r0`` / ``r < r0``
        (Stata ``onesided`` with ``ra`` above / below ``r0``).
    direction : {'upper', 'lower'}, default 'upper'
        When solving for the correlation: look above ``r0`` or below it
        (Stata ``direction()``).

    Returns
    -------
    PowerResult
        ``design='onecorrelation'``; ``params`` holds ``r0``, ``alpha``,
        ``alternative`` and, when ``n`` was solved, ``n_exact``.

    Notes
    -----
    The Fisher z approximation needs ``n > 3``.

    Examples
    --------
    >>> import statspai as sp
    >>> round(float(sp.power("onecorrelation", n=50, effect_size=0.3).power), 6)
    0.564368
    >>> sp.power("onecorrelation", effect_size=0.3, power=0.8).n
    85
    """
    if alternative not in _SIDES:
        raise MethodIncompatibility(
            f"power_onecorrelation: unknown alternative {alternative!r}.",
            recovery_hint="Use 'two-sided', 'greater' or 'less'.",
        )
    if direction not in ("upper", "lower"):
        raise MethodIncompatibility(
            f"power_onecorrelation: direction must be 'upper' or 'lower', "
            f"got {direction!r}.",
            recovery_hint="Pass direction='upper' (ra > r0) or 'lower'.",
        )
    if not 0.0 < alpha < 1.0:
        raise MethodIncompatibility(
            f"alpha must lie in (0, 1), got {alpha}.",
            recovery_hint="Pass e.g. alpha=0.05.",
        )
    r0 = float(_check_r(r0, "r0"))
    n_given = n is not None
    es_given = effect_size is not None
    if n_given and es_given:
        if power is not None:
            raise MethodIncompatibility(
                "Give two of n, effect_size and power, not all three.",
                recovery_hint="Drop power= to compute the power.",
            )
        n_arr = np.asarray(list(n) if isinstance(n, range) else n, dtype=float)
        if np.any(n_arr <= 3):
            raise MethodIncompatibility(
                "power_onecorrelation: Fisher's z test needs n > 3.",
                recovery_hint="Pass sample sizes above 3.",
            )
        ra = _check_r(effect_size, "effect_size")
        pw = _power(n_arr, ra, r0, alpha, alternative)
        return PowerResult(
            power_val=float(pw) if pw.ndim == 0 else pw,
            n=n,
            effect_size=effect_size,
            design="onecorrelation",
            params=dict(
                n=n,
                effect_size=effect_size,
                r0=r0,
                alpha=alpha,
                alternative=alternative,
            ),
        )
    if power is None or not 0.0 < float(power) < 1.0:
        raise MethodIncompatibility(
            "power_onecorrelation: give two of n, effect_size and power "
            "(power strictly between 0 and 1).",
            recovery_hint="Pass power=0.8 with n= or effect_size=.",
        )
    target = float(power)
    if es_given:
        ra_f = float(_check_r(effect_size, "effect_size"))
        if ra_f == r0:
            raise MethodIncompatibility(
                "power_onecorrelation: effect_size equals r0, no sample size "
                "reaches the target power.",
                recovery_hint="Pass a correlation different from r0.",
            )
        if _power(1e12, ra_f, r0, alpha, alternative) < target:
            raise ConvergenceFailure(
                "power_onecorrelation: the one-sided test points away from "
                "effect_size; no sample size reaches the target power.",
                recovery_hint="Check alternative= against the sign of "
                "effect_size - r0.",
            )

        def gap_n(x: float) -> float:
            return float(_power(x, ra_f, r0, alpha, alternative)) - target

        hi = 8.0
        while gap_n(hi) < 0:
            hi *= 2.0
        n_exact = brentq(gap_n, 3.0 + 1e-12, hi, xtol=1e-12, rtol=1e-14)
        n_int = int(math.ceil(n_exact - 1e-9))
        return PowerResult(
            power_val=float(_power(n_int, ra_f, r0, alpha, alternative)),
            n=n_int,
            effect_size=ra_f,
            design="onecorrelation",
            params=dict(
                n=n_int,
                effect_size=ra_f,
                r0=r0,
                alpha=alpha,
                alternative=alternative,
                power_target=target,
                n_exact=float(n_exact),
            ),
        )
    n_f = float(n)
    if n_f <= 3:
        raise MethodIncompatibility(
            "power_onecorrelation: Fisher's z test needs n > 3.",
            recovery_hint="Pass a sample size above 3.",
        )
    sign = 1.0 if direction == "upper" else -1.0
    z0 = math.atanh(r0)

    def gap_r(t: float) -> float:
        ra_t = math.tanh(z0 + sign * t)
        return float(_power(n_f, ra_t, r0, alpha, alternative)) - target

    hi = 1.0
    while gap_r(hi) < 0:
        hi *= 2.0
        if hi > 40:
            raise ConvergenceFailure(
                "power_onecorrelation: no correlation in the given direction "
                "reaches the target power.",
                recovery_hint="Check alternative= against direction=.",
            )
    t_star = brentq(gap_r, 0.0, hi, xtol=1e-14, rtol=1e-14)
    ra_star = math.tanh(z0 + sign * t_star)
    return PowerResult(
        power_val=target,
        n=n,
        effect_size=ra_star,
        design="onecorrelation",
        params=dict(
            n=n,
            effect_size=ra_star,
            r0=r0,
            alpha=alpha,
            alternative=alternative,
            power_target=target,
            direction=direction,
        ),
    )
