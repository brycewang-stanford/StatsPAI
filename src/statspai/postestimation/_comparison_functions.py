"""The comparison names of ``sp.comparisons`` and what each computes.

The vocabulary and the definitions are those of the table "Comparison
functions" in the help page of R ``marginaleffects::comparisons`` (GPL-3,
run as a black box). With ``hi`` and ``lo`` the predictions at the high and
low value of the focal variable:

* per row: ``difference`` ``hi - lo``, ``ratio`` ``hi / lo``, ``lnratio``
  ``log(hi / lo)``, ``lnor`` the log odds ratio, ``lift`` ``(hi - lo) / lo``;
* of the average predictions (the ``avg`` forms): the same function of
  ``mean(hi)`` and ``mean(lo)``;
* slopes of a numeric variable: ``dydx``, ``eyex``, ``eydx``, ``dyex`` and
  ``expdydx`` (``exp(prediction)`` times its slope). marginaleffects takes
  them as forward differences over a small step; here they are the limit.

Averaging changes a per-row name to its ``avg`` form, as in marginaleffects.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Optional, Tuple, Union, cast

import numpy as np

from ..exceptions import MethodIncompatibility
from ._me_model import Step, StepValue, _Averager

__all__ = [
    "COMPARISONS",
    "Comparison",
    "contrast_label",
    "pair_step",
    "parse_comparison",
    "slope_step",
]

_PAIR = ("difference", "ratio", "lnratio", "lnor", "lift")
_SLOPE = ("dydx", "eyex", "eydx", "dyex", "expdydx")

#: every accepted name
COMPARISONS: Tuple[str, ...] = tuple(
    name + suffix for name in _PAIR + _SLOPE for suffix in ("", "avg")
)

SLOPE_LABELS = {
    "dydx": "dY/dX",
    "eyex": "eY/eX",
    "eydx": "eY/dX",
    "dyex": "dY/eX",
    "expdydx": "exp(dY/dX)",
}

Custom = Callable[[np.ndarray, np.ndarray], Any]


class Comparison:
    """A parsed ``comparison=``: its base name, whether it is a function of
    the average predictions, and the user's function when it is one."""

    def __init__(self, base: str, averaged: bool, custom: Optional[Custom] = None):
        self.base, self.averaged, self.custom = base, averaged, custom

    @property
    def is_slope(self) -> bool:
        return self.base in _SLOPE

    @property
    def is_difference(self) -> bool:
        """Linear in the predictions (an absorbed effect cancels)."""
        return self.base in ("difference", "dydx")


def parse_comparison(
    comparison: Union[str, Custom], fn: str, average: bool, weighted: bool
) -> Comparison:
    """``comparison=`` as a :class:`Comparison`; ``average`` when the
    contrasts are averaged (``avg_comparisons`` or ``by=``)."""
    if callable(comparison):
        return Comparison("custom", average, comparison)
    name = comparison
    if isinstance(name, str) and name.endswith("avgwts"):
        if not weighted:
            raise MethodIncompatibility(
                f"{fn}: comparison={comparison!r} averages with weights; pass wts=.",
                recovery_hint=f"Add wts='<column>', or use "
                f"comparison={name[:-3]!r} for the unweighted average.",
            )
        name = name[:-3]
    if name not in COMPARISONS:
        raise MethodIncompatibility(
            f"{fn}: comparison must be one of {list(COMPARISONS)} or a "
            f"function (hi, lo), got {comparison!r}.",
            recovery_hint="E.g. comparison='lift' or "
            "comparison=lambda hi, lo: hi.mean() / lo.mean().",
        )
    base = name[:-3] if name.endswith("avg") else name
    return Comparison(base, average or name.endswith("avg"))


def contrast_label(label: str, comparison: Comparison) -> str:
    """marginaleffects' contrast label for ``comparison``."""
    base, averaged = comparison.base, comparison.averaged
    if base == "difference" or comparison.is_slope:
        return label
    if base == "lift":
        return f"lift({label})"
    pair = re.fullmatch(r"(.+) - (.+)", label) if not label.startswith("(") else None
    if base in ("lnor", "custom"):
        if pair is None:
            return label
        hi, lo = pair.groups()
        return f"ln(odds({hi}) / odds({lo}))" if base == "lnor" else f"{hi}, {lo}"
    if pair is None:  # "+1", centred and fixed-value numeric changes
        return f"mean({label})" if averaged else label
    hi, lo = pair.groups()
    if averaged:
        hi, lo = f"mean({hi})", f"mean({lo})"
    return f"ln({hi} / {lo})" if base == "lnratio" else f"{hi} / {lo}"


def _pair_value(
    base: str, hi: np.ndarray, lo: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``f(hi, lo)`` and its derivatives with respect to ``hi`` and ``lo``."""
    if base == "difference":
        one = np.ones_like(hi)
        return hi - lo, one, -one
    with np.errstate(divide="ignore", invalid="ignore"):
        if base in ("ratio", "lift"):
            d_hi, d_lo = 1.0 / lo, -hi / lo**2
            return (hi / lo if base == "ratio" else (hi - lo) / lo), d_hi, d_lo
        if base == "lnratio":
            return np.log(hi / lo), 1.0 / hi, -1.0 / lo
    if np.any((lo <= 0) | (lo >= 1) | (hi <= 0) | (hi >= 1)):
        raise MethodIncompatibility(
            "comparison='lnor' / 'lnoravg' needs predictions strictly between "
            "0 and 1 (probabilities); some are not.",
            recovery_hint="Use it after a binary-outcome model on the "
            "response scale, or use comparison='lnratio'.",
        )
    value = np.log(hi / (1 - hi)) - np.log(lo / (1 - lo))
    return value, 1.0 / (hi * (1 - hi)), -1.0 / (lo * (1 - lo))


def _combine(base: str, high: StepValue, low: StepValue) -> StepValue:
    (hi, j_hi), (lo, j_lo) = high, low
    value, d_hi, d_lo = _pair_value(base, hi, lo)
    if j_hi is None or j_lo is None:
        return value, None
    if base == "difference":
        return value, j_hi - j_lo
    return value, d_hi[:, None] * j_hi + d_lo[:, None] * j_lo


def pair_step(
    comparison: Comparison,
    low: Step,
    high: Step,
    averager: Optional[_Averager],
    se_beta: Optional[np.ndarray],
    fn: str,
) -> Step:
    """The contrast of two predictions as one step.

    ``averager`` is None for unit-level contrasts; ``se_beta`` scales the
    differences that replace the derivative of a user's function.
    """
    base = comparison.base
    if base == "custom":
        return _custom_step(
            cast(Custom, comparison.custom), low, high, averager, se_beta, fn
        )
    if averager is None:
        return lambda beta, grad: _combine(base, high(beta, grad), low(beta, grad))
    avg = averager
    if base == "difference":
        return lambda beta, grad: avg(_combine(base, high(beta, grad), low(beta, grad)))
    return lambda beta, grad: _combine(
        base, avg(high(beta, grad)), avg(low(beta, grad))
    )


def _custom_step(
    f: Custom,
    low: Step,
    high: Step,
    averager: Optional[_Averager],
    se_beta: Optional[np.ndarray],
    fn: str,
) -> Step:
    """A user's ``f(hi, lo)``, differentiated by central differences in the
    coefficients with a step of 1e-4 standard errors."""

    def one(hi: np.ndarray, lo: np.ndarray, ww: Optional[np.ndarray]) -> Any:
        value = np.asarray(f(hi, lo), dtype=float)
        if value.ndim == 0 or value.shape == (1,):
            return float(value.reshape(-1)[0])
        if value.shape == hi.shape:
            return value if ww is None else float(ww @ value)
        raise MethodIncompatibility(
            f"{fn}: the comparison function must return one number or one per "
            f"row ({hi.shape[0]}); it returned shape {value.shape}.",
            recovery_hint="E.g. lambda hi, lo: hi.mean() / lo.mean().",
        )

    def value(beta: np.ndarray) -> np.ndarray:
        hi, lo = high(beta, False)[0], low(beta, False)[0]
        if averager is not None:
            return np.array([one(hi[i], lo[i], w) for i, w in averager.parts])
        out = one(hi, lo, None)
        if np.ndim(out) == 0:
            raise MethodIncompatibility(
                f"{fn}: the comparison function returned a single number for "
                "unit-level contrasts.",
                recovery_hint="Use sp.avg_comparisons (or by=) for a function "
                "of all the rows.",
            )
        return np.asarray(out)

    def step(beta: np.ndarray, grad: bool) -> StepValue:
        est = value(beta)
        if not grad:
            return est, None
        scale = np.zeros_like(beta) if se_beta is None else se_beta
        jac = np.zeros((est.size, beta.size))
        for j, s in enumerate(scale):
            h = 1e-4 * s
            if not h > 0:  # a coefficient without variance adds none
                continue
            up, dn = beta.copy(), beta.copy()
            up[j] += h
            dn[j] -= h
            jac[:, j] = (value(up) - value(dn)) / (2.0 * h)
        return est, jac

    return step


def slope_step(
    base: str, slope: Step, level: Optional[Step], x: Optional[np.ndarray]
) -> Step:
    """Unit-level slope (``dydx``), elasticity or semi-elasticity.

    ``level`` gives the prediction and ``x`` the variable, where the
    quantity needs them.
    """
    if base == "dydx":
        return slope

    def step(beta: np.ndarray, grad: bool) -> StepValue:
        s, js = slope(beta, grad)
        if base == "dyex":
            xx = cast(np.ndarray, x)
            return s * xx, None if js is None else js * xx[:, None]
        mu, jmu = cast(Step, level)(beta, grad)
        if base == "expdydx":
            e = np.exp(mu)
            if js is None or jmu is None:
                return e * s, None
            return e * s, e[:, None] * js + (e * s)[:, None] * jmu
        value = s / mu
        jac = None
        if js is not None and jmu is not None:
            jac = js / mu[:, None] - (s / mu**2)[:, None] * jmu
        if base == "eyex":
            xx = cast(np.ndarray, x)
            value = value * xx
            jac = None if jac is None else jac * xx[:, None]
        return value, jac

    return step
