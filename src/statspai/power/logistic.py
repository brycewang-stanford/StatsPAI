"""Power of the Wald test of one slope in a logistic regression."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import integrate, optimize, special

from .._aliases import accepts_aliases
from .._deferred import stats
from ..exceptions import ConvergenceFailure, MethodIncompatibility
from .power import PowerResult
from .ttest_power import _SIDES

__all__ = ["power_logistic"]

# family -> (default parameters, meaning)
_FAMILIES: Dict[str, Tuple[Tuple[float, ...], str]] = {
    "bernoulli": ((0.5,), "Pr(x = 1)"),
    "normal": ((0.0, 1.0), "(mean, sd)"),
    "lognormal": ((0.0, 1.0), "(mean, sd) of log x"),
    "exponential": ((1.0,), "rate"),
    "poisson": ((1.0,), "mean"),
    "uniform": ((0.0, 1.0), "(lower, upper)"),
}


def _bad(message: str, hint: str) -> MethodIncompatibility:
    return MethodIncompatibility(f"power_logistic: {message}", recovery_hint=hint)


def _parameters(family: str, parameter: Any) -> Tuple[float, ...]:
    default, meaning = _FAMILIES[family]
    if parameter is None:
        return default
    par = tuple(float(v) for v in np.atleast_1d(parameter))
    hint = f"For family='{family}' parameter= is {meaning}, default {default}."
    if len(par) != len(default) or not all(math.isfinite(v) for v in par):
        raise _bad(f"parameter={parameter!r} does not fit family='{family}'.", hint)
    valid = {
        "bernoulli": lambda p: 0.0 < p[0] < 1.0,
        "normal": lambda p: p[1] > 0.0,
        "lognormal": lambda p: p[1] > 0.0,
        "exponential": lambda p: p[0] > 0.0,
        "poisson": lambda p: p[0] > 0.0,
        "uniform": lambda p: p[0] < p[1],
    }[family]
    if not valid(par):
        raise _bad(f"parameter={parameter!r} is out of range.", hint)
    return par


def _nodes(family: str, par: Tuple[float, ...]) -> Tuple[Any, ...]:
    """The predictor: ('sum', x, probability) or ('integral', x(t), pdf(t), a, b)."""
    if family == "bernoulli":
        return "sum", np.array([0.0, 1.0]), np.array([1.0 - par[0], par[0]])
    if family == "poisson":
        # beyond this bound the mass is below 1e-20
        x = np.arange(0.0, math.ceil(par[0] + 12.0 * math.sqrt(par[0])) + 40.0)
        return "sum", x, stats.poisson.pmf(x, par[0])
    if family == "normal":
        return "integral", lambda t: par[0] + par[1] * t, stats.norm.pdf, -9.0, 9.0
    if family == "lognormal":
        return (
            "integral",
            lambda t: np.exp(par[0] + par[1] * t),
            stats.norm.pdf,
            -9.0,
            9.0,
        )
    if family == "exponential":
        return "integral", lambda t: t / par[0], lambda t: np.exp(-t), 0.0, 42.0
    width = par[1] - par[0]
    return "integral", lambda t: par[0] + width * t, np.ones_like, 0.0, 1.0


def _unit_variance(b0: float, b1: float, predictor: Tuple[Any, ...]) -> float:
    """n times the variance of the slope: the inverse expected information."""

    def weight(x: Any) -> Any:
        eta = b0 + b1 * x
        return special.expit(eta) * special.expit(-eta)

    if predictor[0] == "sum":
        _, x, p = predictor
        w = p * weight(x)
        m = [float(np.sum(w * x**k)) for k in range(3)]
    else:
        _, x_of, pdf, a, b = predictor
        # 60 panels of a 20-point Gauss rule: exact to rounding while the index
        # moves by less than about 8 logits within a panel
        edges = np.linspace(a, b, 61)
        z, g = np.polynomial.legendre.leggauss(20)
        half = (b - a) / 120.0
        t = (edges[:-1, None] + half * (z[None, :] + 1.0)).ravel()
        w = np.tile(g * half, 60) * pdf(t)
        x = x_of(t)
        w = w * weight(x)
        m = [float(np.sum(w * x**k)) for k in range(3)]
        if abs(b1) * np.max(np.abs(np.diff(x_of(edges)))) > 8.0:
            # a jump of the probability inside one panel: adaptive rule there
            crossing = _crossing(b0, b1, x_of, a, b)
            m = [
                integrate.quad(
                    lambda s, k=k: float(x_of(s) ** k * weight(x_of(s)) * pdf(s)),
                    a,
                    b,
                    points=crossing,
                    limit=500,
                    epsabs=0.0,
                    epsrel=1e-10,
                )[0]
                for k in range(3)
            ]
    det = m[0] * m[2] - m[1] ** 2
    if not det > 1e-12 * m[0] * m[2]:
        return math.inf
    return m[0] / det


def _crossing(
    b0: float, b1: float, x_of: Callable[[Any], Any], a: float, b: float
) -> Optional[list]:
    """Points around which the probability goes through one half."""
    target = -b0 / b1
    if not x_of(a) < target < x_of(b):
        return None
    c = optimize.brentq(lambda s: float(x_of(s)) - target, a, b)
    slope = abs(b1) * (float(x_of(c + 1e-6)) - float(x_of(c - 1e-6))) / 2e-6
    around = [c + k / slope for k in (-30, -5, 0, 5, 30)]
    return [v for v in around if a < v < b]


def _rejection(n: Any, b1: float, v: float, alpha: float, side: str) -> Any:
    shift = np.sqrt(np.asarray(n, dtype=float) / v) * b1
    if side == "two-sided":
        z = stats.norm.isf(alpha / 2.0)
        return stats.norm.sf(z - shift) + stats.norm.cdf(-z - shift)
    z = stats.norm.isf(alpha)
    return stats.norm.sf(z - shift) if side == "greater" else stats.norm.cdf(-z - shift)


@accepts_aliases(power_target="power")
def power_logistic(
    n: Union[int, float, Sequence[float], None] = None,
    effect_size: Optional[float] = None,
    power: Optional[float] = None,
    *,
    p0: Optional[float] = None,
    p1: Optional[float] = None,
    odds_ratio: Optional[float] = None,
    family: str = "bernoulli",
    parameter: Union[float, Sequence[float], None] = None,
    alpha: float = 0.05,
    alternative: str = "two-sided",
) -> PowerResult:
    """Power, sample size or detectable effect in a logistic regression.

    Normal approximation of the Wald test of the slope in
    ``logit Pr(y = 1) = b0 + b1 x``, with the variance from the expected
    information under the alternative and the stated distribution of ``x``
    [@demidenko2007sample]. Counterpart of R ``WebPower::wp.logistic``.

    Parameters
    ----------
    n : int or sequence of int, optional
        Total sample size; ``None`` to solve for it. A sequence gives a power
        curve.
    effect_size : float, optional
        The slope ``b1``: the log odds ratio of a one-unit change of ``x``.
        ``p1`` and ``odds_ratio`` say the same thing in other units; give one
        of the three, or none to solve for the detectable effect.
    power : float, optional
        Target power, when ``n`` or the effect is to be found.
    p0 : float
        ``Pr(y = 1 | x = 0)``. Required: the variance depends on it.
    p1 : float, optional
        ``Pr(y = 1 | x = 1)``.
    odds_ratio : float, optional
        ``exp(b1)``.
    family : {'bernoulli', 'normal', 'lognormal', 'exponential', 'poisson', \
'uniform'}, default 'bernoulli'
        Distribution of ``x``.
    parameter : float or sequence of float, optional
        Parameters of ``family``: ``Pr(x = 1)`` (0.5), ``(mean, sd)`` (0, 1),
        ``(mean, sd)`` of ``log x`` (0, 1), rate (1), mean (1), ``(lower,
        upper)`` (0, 1).
    alpha : float, default 0.05
        Significance level.
    alternative : {'two-sided', 'greater', 'less'}
        Direction of the test.

    Returns
    -------
    PowerResult
        ``effect_size`` is ``b1``. ``params`` holds ``beta0``, ``p0``,
        ``p1``, ``odds_ratio``, ``unit_variance`` (``n`` times the variance
        of the slope) and, when ``n`` was solved for, the fractional
        ``n_exact``, which is what ``wp.logistic`` prints.

    Notes
    -----
    The effect is per unit of ``x``: standardise ``x``, or rescale the
    effect, before comparing predictors. Other regressors are not modelled;
    when ``x`` is correlated with them the test has less power than stated.
    Power is not monotone in ``b1``: with a very strong effect the variance
    of the slope grows faster than the slope. The detectable effect is the
    smallest one that reaches the target.

    Examples
    --------
    >>> import statspai as sp
    >>> r = sp.power_logistic(n=200, p0=0.15, p1=0.1, family="normal")
    >>> round(r.power, 4)
    0.6299
    >>> sp.power_logistic(p0=0.2, odds_ratio=2.0, power=0.8).n
    352
    >>> sp.power("logistic", n=[100, 200, 400], effect_size=0.7, p0=0.2).power.round(2)
    array([0.33, 0.57, 0.86])

    References
    ----------
    [@demidenko2007sample]
    """
    fam = str(family).lower()
    if fam not in _FAMILIES:
        raise _bad(f"unknown family {family!r}.", f"Use one of {sorted(_FAMILIES)}.")
    side = _SIDES.get(str(alternative).lower().replace(" ", "-"))
    if side is None:
        raise _bad(
            f"unknown alternative {alternative!r}.",
            "Use 'two-sided', 'greater' or 'less'.",
        )
    if p0 is None:
        raise _bad(
            "p0= is missing.",
            "Give the probability of the outcome at x = 0, e.g. p0=0.2; the "
            "power of a logistic regression depends on it.",
        )
    if not 0.0 < p0 < 1.0 or (p1 is not None and not 0.0 < p1 < 1.0):
        raise _bad("p0 and p1 are probabilities.", "Give values inside (0, 1).")
    if not 0.0 < alpha < 1.0:
        raise _bad(
            "alpha, the size of the test, must be between 0 and 1.",
            "Use e.g. alpha=0.05.",
        )
    if odds_ratio is not None and not odds_ratio > 0.0:
        raise _bad("odds_ratio must be positive.", "1 means no effect.")
    if sum(v is not None for v in (effect_size, p1, odds_ratio)) > 1:
        raise _bad(
            "effect_size, p1 and odds_ratio are three ways to give one effect.",
            "Keep one of them.",
        )
    b0 = float(special.logit(p0))
    b1: Optional[float] = None
    if effect_size is not None:
        b1 = float(effect_size)
    elif p1 is not None:
        b1 = float(special.logit(p1)) - b0
    elif odds_ratio is not None:
        b1 = math.log(odds_ratio)
    if sum(v is not None for v in (n, b1, power)) != 2:
        raise _bad(
            "give exactly two of n, the effect and power.",
            "e.g. sp.power_logistic(p0=0.2, p1=0.35, power=0.8) solves for n.",
        )
    if power is not None and not alpha < power < 1.0:
        raise _bad(
            f"power must lie between alpha ({alpha}) and 1.",
            "A test has power alpha when the effect is zero.",
        )
    sizes = None if n is None else np.asarray(n, dtype=float)
    if sizes is not None and (sizes.size == 0 or not np.all(sizes >= 2)):
        raise _bad("n must be at least 2.", "n is the total sample size.")
    par = _parameters(fam, parameter)
    predictor = _nodes(fam, par)

    n_exact: Optional[float] = None
    if b1 is None:
        assert power is not None and sizes is not None
        if sizes.size != 1:
            raise _bad(
                "the detectable effect is solved for one n.", "Pass a single n=."
            )
        b1 = _detectable(b0, predictor, float(sizes), power, alpha, side)
        unit = _unit_variance(b0, b1, predictor)
    else:
        unit = _unit_variance(b0, b1, predictor)
        if not math.isfinite(unit):
            raise _bad(
                "the information about the slope is zero at this effect.",
                "The outcome is the same for almost every x; use a smaller "
                "effect or other parameters.",
            )
    if n is None:
        assert power is not None
        if b1 == 0.0 or (side == "greater") != (b1 > 0.0) and side != "two-sided":
            raise _bad(
                "no sample size reaches that power: the effect is zero or on the "
                "wrong side of a one-sided test.",
                "Check the sign of the effect against alternative=.",
            )
        n_exact = _sample_size(b1, unit, power, alpha, side)
        n = max(2, int(math.ceil(n_exact - 1e-9)))
    achieved = _rejection(n, b1, unit, alpha, side)
    return PowerResult(
        power_val=float(achieved) if np.ndim(achieved) == 0 else achieved,
        n=n if np.ndim(n) == 0 else np.asarray(n),
        effect_size=float(b1),
        design="logistic",
        params={
            "beta0": b0,
            "p0": float(p0),
            "p1": float(special.expit(b0 + b1)),
            "odds_ratio": math.exp(b1),
            "family": fam,
            "parameter": par,
            "alternative": side,
            "alpha": alpha,
            "unit_variance": unit,
            "n_exact": n_exact,
        },
    )


def _sample_size(b1: float, v: float, power: float, alpha: float, side: str) -> float:
    def gap(log_n: float) -> float:
        return float(_rejection(math.exp(log_n), b1, v, alpha, side)) - power

    # the one-sided formula bounds the two-sided answer from above
    tail = alpha / 2.0 if side == "two-sided" else alpha
    z = stats.norm.isf(tail) + stats.norm.ppf(power)
    if side != "two-sided":
        return float(v * z**2 / b1**2)
    hi = math.log(v * max(z, 1e-3) ** 2 / b1**2) + 1e-6
    lo = hi - 1.0
    while gap(lo) > 0.0:
        lo -= 1.0
    return math.exp(optimize.brentq(gap, lo, hi, xtol=1e-13, rtol=1e-14))


def _detectable(
    b0: float,
    predictor: Tuple[Any, ...],
    n: float,
    power: float,
    alpha: float,
    side: str,
) -> float:
    sign = -1.0 if side == "less" else 1.0

    def gap(b: float) -> float:
        v = _unit_variance(b0, sign * b, predictor)
        return float(_rejection(n, sign * b, v, alpha, side)) - power

    # steps in units of the standard error at no effect
    step = 0.05 * math.sqrt(_unit_variance(b0, 0.0, predictor) / n)
    lo, hi, best = 0.0, step, 0.0
    while True:
        value = gap(hi)
        if value >= 0.0:
            return sign * float(optimize.brentq(gap, lo, hi, xtol=1e-13))
        best = max(best, value + power)
        if value + power < 0.5 * best or hi > 1e4 * step:
            raise ConvergenceFailure(
                f"power_logistic: no effect reaches power {power} with n = {n:g}; "
                f"the largest power is about {best:.2f}.",
                recovery_hint="Increase n or lower the target power.",
            )
        lo, hi = hi, hi * 1.05 + step
