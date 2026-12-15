"""Time value of money: present values, internal rates of return, annuities.

The sign convention is that of spreadsheets and numpy-financial: cash paid
out is negative, cash received positive, and the five quantities of an
annuity satisfy ::

    pv (1 + r)^n + pmt (1 + r w) ((1 + r)^n - 1) / r + fv = 0

with ``w = 1`` for payments at the beginning of a period and 0 at the end.
"""

from __future__ import annotations

import warnings
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..exceptions import AssumptionWarning, MethodIncompatibility

__all__ = [
    "npv",
    "irr",
    "mirr",
    "xnpv",
    "xirr",
    "pv",
    "fv",
    "pmt",
    "nper",
    "interest_rate",
    "ipmt",
    "ppmt",
]

Number = Union[float, Sequence[float], np.ndarray]


def _timing(when: Any, fn: str) -> float:
    table = {"end": 0.0, "begin": 1.0, 0: 0.0, 1: 1.0}
    if isinstance(when, (str, int, np.integer)) and when in table:
        return table[when]
    raise MethodIncompatibility(
        f"{fn}: when= must be 'end' or 'begin', got {when!r}.",
        recovery_hint="'end': payments at the end of each period (an ordinary "
        "annuity); 'begin': at its beginning (an annuity due).",
    )


def _scalar(out: np.ndarray) -> Any:
    return float(out) if np.ndim(out) == 0 else out


def _factor(rate: np.ndarray, n: np.ndarray, w: float) -> Tuple[Any, Any]:
    """``(1 + r)^n`` and ``(1 + r w) ((1 + r)^n - 1) / r`` without
    cancellation at small rates."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        log_growth = n * np.log1p(rate)
        growth = np.exp(log_growth)
        annuity = np.where(rate == 0.0, n, np.expm1(log_growth) / rate)
    return growth, (1.0 + rate * w) * annuity


def _arrays(*values: Any) -> List[np.ndarray]:
    return list(np.broadcast_arrays(*[np.asarray(v, dtype=float) for v in values]))


def fv(rate: Number, nper: Number, pmt: Number, pv: Number, when: Any = "end") -> Any:
    """Future value of a deposit and a stream of equal payments.

    Parameters
    ----------
    rate : float or array
        Interest rate per period.
    nper : float or array
        Number of periods.
    pmt : float or array
        Payment each period (negative: paid).
    pv : float or array
        Present value (negative: deposited now).
    when : {'end', 'begin'}, default 'end'
        Payments at the end or the beginning of each period.

    Returns
    -------
    float or numpy.ndarray
        The same as numpy-financial ``fv`` and Excel ``FV``.

    Examples
    --------
    >>> import statspai as sp
    >>> round(sp.fv(0.05 / 12, 120, -100, -100), 2)
    15692.93
    """
    r, n, p, v = _arrays(rate, nper, pmt, pv)
    growth, annuity = _factor(r, n, _timing(when, "fv"))
    return _scalar(-(v * growth + p * annuity))


def pv(
    rate: Number, nper: Number, pmt: Number, fv: Number = 0.0, when: Any = "end"
) -> Any:
    """Present value of a stream of equal payments and a final amount.

    Parameters
    ----------
    rate, nper, pmt : float or array
        Rate per period, number of periods, payment each period.
    fv : float or array, default 0
        Amount received (positive) or paid (negative) at the end.
    when : {'end', 'begin'}, default 'end'
        Payments at the end or the beginning of each period.

    Returns
    -------
    float or numpy.ndarray
        The same as numpy-financial ``pv`` and Excel ``PV``.

    Examples
    --------
    A bond with a 6 per cent annual coupon, ten years, yield 5 per cent:

    >>> import statspai as sp
    >>> round(-sp.pv(0.05, 10, 6, 100), 4)
    107.7217
    """
    r, n, p, f = _arrays(rate, nper, pmt, fv)
    growth, annuity = _factor(r, n, _timing(when, "pv"))
    return _scalar(-(f + p * annuity) / growth)


def pmt(
    rate: Number, nper: Number, pv: Number, fv: Number = 0.0, when: Any = "end"
) -> Any:
    """Level payment that repays a loan (or reaches a target).

    Parameters
    ----------
    rate, nper : float or array
        Rate per period and number of periods.
    pv : float or array
        Amount borrowed now (positive: received).
    fv : float or array, default 0
        Balance wanted at the end.
    when : {'end', 'begin'}, default 'end'
        Payments at the end or the beginning of each period.

    Returns
    -------
    float or numpy.ndarray
        The payment (negative for a loan received), as numpy-financial
        ``pmt`` and Excel ``PMT``.

    Examples
    --------
    >>> import statspai as sp
    >>> round(sp.pmt(0.075 / 12, 12 * 15, 200000), 2)
    -1854.02
    """
    r, n, v, f = _arrays(rate, nper, pv, fv)
    growth, annuity = _factor(r, n, _timing(when, "pmt"))
    return _scalar(-(f + v * growth) / annuity)


def nper(
    rate: Number, pmt: Number, pv: Number, fv: Number = 0.0, when: Any = "end"
) -> Any:
    """Number of periods needed to repay a loan or reach a target.

    Parameters
    ----------
    rate, pmt, pv : float or array
        Rate per period, payment each period, present value.
    fv : float or array, default 0
        Balance at the end.
    when : {'end', 'begin'}, default 'end'
        Payments at the end or the beginning of each period.

    Returns
    -------
    float or numpy.ndarray
        Periods, not rounded (numpy-financial ``nper``, Excel ``NPER``);
        NaN when the payments never get there.

    Examples
    --------
    >>> import statspai as sp
    >>> round(sp.nper(0.07 / 12, -150, 8000), 4)
    64.0733
    """
    r, p, v, f = _arrays(rate, pmt, pv, fv)
    w = _timing(when, "nper")
    with np.errstate(divide="ignore", invalid="ignore"):
        z = p * (1.0 + r * w) / r
        out = np.where(r == 0.0, -(f + v) / p, np.log((z - f) / (z + v)) / np.log1p(r))
    return _scalar(out)


def _balance(rate: Any, per: Any, nper: Any, pv: Any, fv_: Any, w: float) -> Any:
    """Interest part of payment ``per``."""
    level = np.asarray(pmt(rate, nper, pv, fv_, int(w)), dtype=float)
    growth, annuity = _factor(rate, per - 1.0, w)
    interest = -(pv * growth + level * annuity) * rate  # on the balance left
    if w:
        interest = np.where(per == 1.0, 0.0, interest / (1.0 + rate))
    return np.where((per < 1.0) | (per > nper), np.nan, interest)


def ipmt(
    rate: Number,
    per: Number,
    nper: Number,
    pv: Number,
    fv: Number = 0.0,
    when: Any = "end",
) -> Any:
    """Interest part of payment number ``per`` of a level-payment loan.

    Parameters
    ----------
    rate : float or array
        Rate per period.
    per : int or array
        Which payment, ``1..nper``.
    nper, pv : float or array
        Number of periods and amount borrowed.
    fv : float or array, default 0
        Balance at the end.
    when : {'end', 'begin'}, default 'end'
        Payments at the end or the beginning of each period.

    Returns
    -------
    float or numpy.ndarray
        ``ipmt + ppmt = pmt``; NaN outside ``1..nper``.

    Examples
    --------
    >>> import statspai as sp
    >>> round(sp.ipmt(0.0824 / 12, 1, 12, 2500), 4)
    -17.1667
    """
    r, k, n, v, f = _arrays(rate, per, nper, pv, fv)
    return _scalar(_balance(r, k, n, v, f, _timing(when, "ipmt")))


def ppmt(
    rate: Number,
    per: Number,
    nper: Number,
    pv: Number,
    fv: Number = 0.0,
    when: Any = "end",
) -> Any:
    """Principal part of payment number ``per`` of a level-payment loan.

    Parameters
    ----------
    rate : float or array
        Rate per period.
    per : int or array
        Which payment, ``1..nper``.
    nper, pv : float or array
        Number of periods and amount borrowed.
    fv : float or array, default 0
        Balance at the end.
    when : {'end', 'begin'}, default 'end'
        Payments at the end or the beginning of each period.

    Returns
    -------
    float or numpy.ndarray
        ``pmt - ipmt``.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> principal = sp.ppmt(0.0824 / 12, np.arange(1, 13), 12, 2500)
    >>> round(float(principal.sum()), 6)
    -2500.0
    """
    r, k, n, v, f = _arrays(rate, per, nper, pv, fv)
    level = np.asarray(pmt(r, n, v, f, when), dtype=float)
    return _scalar(level - _balance(r, k, n, v, f, _timing(when, "ppmt")))


def _flows(values: Any, fn: str) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    if v.ndim != 1 or v.size < 1 or not np.isfinite(v).all():
        raise MethodIncompatibility(
            f"{fn}: values= must be a list of finite cash flows.",
            recovery_hint="The first is the one at time 0, e.g. [-100, 60, 60].",
        )
    return v


def npv(rate: Number, values: Sequence[float]) -> Any:
    """Net present value ``sum_i values[i] / (1 + rate)^i``, ``i = 0, 1, ...``.

    Parameters
    ----------
    rate : float or array
        Discount rate per period; an array gives one value per rate.
    values : sequence of float
        Cash flows, the first at time 0.

    Returns
    -------
    float or numpy.ndarray
        As numpy-financial ``npv``. Excel's ``NPV`` discounts the first
        flow by one period too: it is this number divided by ``1 + rate``.

    Examples
    --------
    >>> import statspai as sp
    >>> round(sp.npv(0.08, [-40000, 5000, 8000, 12000, 30000]), 4)
    3065.2227
    """
    v = _flows(values, "npv")
    r = np.asarray(rate, dtype=float)
    d = 1.0 / (1.0 + r)
    return _scalar(np.polynomial.polynomial.polyval(d, v))


def _rate_roots(amounts: np.ndarray, times: np.ndarray) -> np.ndarray:
    """All rates ``r > -1`` with ``sum a_i (1 + r)^(-t_i) = 0``.

    In ``s = log(1 + r)`` the sum ``g(s) = sum a_i exp(-t_i s)`` is an
    exponential sum: it has at most as many roots as the ordered amounts
    have changes of sign, and its derivative (after dividing by the first
    exponential) has one change less. The roots of ``g`` are separated by
    those of that derivative, which gives a bracket for each of them.
    """
    from scipy.optimize import brentq

    order = np.argsort(times, kind="stable")
    t_all, where = np.unique(times[order], return_inverse=True)
    a = np.zeros(t_all.size)
    np.add.at(a, where, amounts[order])
    keep = a != 0.0
    a, t = a[keep], t_all[keep] - (t_all[keep][0] if keep.any() else 0.0)
    if a.size < 2 or np.all(a > 0) or np.all(a < 0):
        return np.empty(0)
    a = a / np.max(np.abs(a))

    def value(s: float, c: np.ndarray, u: np.ndarray) -> float:
        z = -u * s
        return float(np.sum(c * np.exp(z - z.max())))  # sign and zeros only

    def roots(c: np.ndarray, u: np.ndarray) -> List[float]:
        flips = int(np.sum(np.sign(c[1:]) != np.sign(c[:-1])))
        if flips == 0:
            return []
        if flips == 1:
            inner: List[float] = []
        else:
            # divide by exp(-u_k s) at a change of sign: the derivative then
            # has one change of sign less
            k = int(np.argmax(np.sign(c[1:]) != np.sign(c[:-1])))
            mid = 0.5 * (u[k] + u[k + 1])
            inner = roots(c * (mid - u), u)
        out: List[float] = []
        # beyond these the first / last term dominates the rest
        span = np.log(1.0 + np.abs(c).sum() / min(abs(c[0]), abs(c[-1])))
        hi = span / float(u[1] - u[0]) + 1.0
        lo = -span / float(u[-1] - u[-2]) - 1.0
        points = [min([lo] + [p - 1.0 for p in inner])]
        points += sorted(inner) + [max([hi] + [p + 1.0 for p in inner])]
        values = [value(p, c, u) for p in points]
        for i in range(len(points) - 1):
            if i and abs(values[i]) < 1e-14:  # a double root
                out.append(points[i])
                continue
            if values[i] * values[i + 1] < 0 and not (
                abs(values[i + 1]) < 1e-14 and i + 1 < len(points) - 1
            ):
                out.append(
                    float(
                        brentq(
                            value,
                            points[i],
                            points[i + 1],
                            args=(c, u),
                            xtol=1e-15,
                            rtol=8.9e-16,
                            maxiter=500,
                        )
                    )
                )
        return sorted(out)

    found = np.expm1(np.asarray(roots(a, t), dtype=float))
    return np.asarray(found)


def _choose(
    roots: np.ndarray, guess: float, all_roots: bool, fn: str, stacklevel: int = 3
) -> Any:
    if all_roots:
        return roots
    if roots.size == 0:
        return float("nan")
    if roots.size > 1:
        listed = ", ".join(f"{r:.6g}" for r in roots)
        warnings.warn(
            AssumptionWarning(
                f"{fn}: {roots.size} rates give a net present value of zero "
                f"({listed}); the one nearest to {guess:g} is returned. The "
                "internal rate of return does not rank projects then.",
                recovery_hint="Use npv() at the cost of capital, mirr(), or "
                "all_roots=True.",
                diagnostics={"roots": roots.tolist()},
            ),
            stacklevel=stacklevel,
        )
    return float(roots[int(np.argmin(np.abs(roots - guess)))])


def irr(values: Sequence[float], *, guess: float = 0.0, all_roots: bool = False) -> Any:
    """Internal rate of return of equally spaced cash flows.

    Parameters
    ----------
    values : sequence of float
        Cash flows, the first at time 0; outlays are negative.
    guess : float, default 0
        With several rates the one nearest to ``guess`` is returned.
        numpy-financial takes the one nearest to zero.
    all_roots : bool, default False
        Return every rate above -100 per cent as an array, in increasing
        order.

    Returns
    -------
    float or numpy.ndarray
        The rate per period; NaN when no rate makes the net present value
        zero, as when all flows have one sign.

    Warns
    -----
    AssumptionWarning
        More than one rate solves the equation, which needs at least two
        changes of sign in the flows.

    Examples
    --------
    >>> import statspai as sp
    >>> round(sp.irr([-100, 39, 59, 55, 20]), 5)
    0.28095
    >>> sp.irr([-100, 230, -132], all_roots=True).round(6).tolist()
    [0.1, 0.2]
    """
    v = _flows(values, "irr")
    roots = _rate_roots(v, np.arange(v.size, dtype=float))
    return _choose(roots, float(guess), all_roots, "irr")


def mirr(values: Sequence[float], finance_rate: float, reinvest_rate: float) -> float:
    """Modified internal rate of return.

    Outlays are discounted to time 0 at ``finance_rate`` and receipts
    carried to the end at ``reinvest_rate``; the result is the growth rate
    from one to the other, which is always unique.

    Parameters
    ----------
    values : sequence of float
        Cash flows, the first at time 0.
    finance_rate, reinvest_rate : float
        Rate paid on the outlays and earned on the receipts.

    Returns
    -------
    float
        As numpy-financial ``mirr`` and Excel ``MIRR``; NaN without both an
        outlay and a receipt.

    Examples
    --------
    >>> import statspai as sp
    >>> round(sp.mirr([-120000, 39000, 30000, 21000, 37000, 46000], 0.10, 0.12), 6)
    0.126094
    """
    v = _flows(values, "mirr")
    if not (np.any(v > 0) and np.any(v < 0)):
        return float("nan")
    t = np.arange(v.size)
    n = v.size - 1
    paid = -np.sum(np.where(v < 0, v, 0.0) * (1.0 + finance_rate) ** (-t))
    grown = np.sum(np.where(v > 0, v, 0.0) * (1.0 + reinvest_rate) ** (n - t))
    return float((grown / paid) ** (1.0 / n) - 1.0)


def _dated(values: Any, dates: Any, fn: str) -> Tuple[np.ndarray, np.ndarray]:
    v = _flows(values, fn)
    stamps = pd.to_datetime(pd.Series(list(dates)))
    if len(stamps) != v.size or stamps.isna().any():
        raise MethodIncompatibility(
            f"{fn}: dates= needs one valid date per cash flow ({v.size}).",
            recovery_hint="E.g. ['2024-01-01', '2024-07-01'].",
        )
    days = (stamps - stamps.iloc[0]).dt.days.to_numpy(dtype=float)
    return v, days / 365.0


def xnpv(rate: Number, values: Sequence[float], dates: Sequence[Any]) -> Any:
    """Net present value of cash flows on given dates (Excel ``XNPV``).

    Parameters
    ----------
    rate : float or array
        Annual rate.
    values : sequence of float
        Cash flows.
    dates : sequence of date-like
        Their dates; flows are discounted to the first one listed, with
        years of 365 days.

    Returns
    -------
    float or numpy.ndarray

    Examples
    --------
    >>> import statspai as sp
    >>> days = ["2008-01-01", "2008-03-01", "2008-10-30", "2009-02-15", "2009-04-01"]
    >>> round(sp.xnpv(0.09, [-10000, 2750, 4250, 3250, 2750], days), 2)
    2086.65
    """
    v, t = _dated(values, dates, "xnpv")
    r = np.asarray(rate, dtype=float)
    return _scalar(np.sum(v * (1.0 + r[..., None]) ** (-t), axis=-1))


def xirr(
    values: Sequence[float],
    dates: Sequence[Any],
    *,
    guess: float = 0.0,
    all_roots: bool = False,
) -> Any:
    """Internal rate of return of cash flows on given dates (Excel ``XIRR``).

    Parameters
    ----------
    values : sequence of float
        Cash flows; outlays are negative.
    dates : sequence of date-like
        Their dates, in any order; years have 365 days.
    guess : float, default 0
        With several rates the one nearest to ``guess`` is returned.
    all_roots : bool, default False
        Return every rate above -100 per cent as an array.

    Returns
    -------
    float or numpy.ndarray
        Annual rate; NaN when none exists.

    Examples
    --------
    >>> import statspai as sp
    >>> days = ["2008-01-01", "2008-03-01", "2008-10-30", "2009-02-15", "2009-04-01"]
    >>> round(sp.xirr([-10000, 2750, 4250, 3250, 2750], days), 6)
    0.373363
    """
    v, t = _dated(values, dates, "xirr")
    return _choose(_rate_roots(v, t), float(guess), all_roots, "xirr")


def interest_rate(
    nper: float,
    pmt: float,
    pv: float,
    fv: float = 0.0,
    when: Any = "end",
    *,
    guess: Optional[float] = None,
) -> float:
    """Rate per period of an annuity (Excel and numpy-financial ``rate``).

    Parameters
    ----------
    nper : int
        Number of periods, a whole number.
    pmt, pv : float
        Payment each period and present value.
    fv : float, default 0
        Amount at the end.
    when : {'end', 'begin'}, default 'end'
        Payments at the end or the beginning of each period.
    guess : float, optional
        With two solutions, the one nearest to it is returned (default 0).

    Returns
    -------
    float
        NaN when no rate solves the equation. The name differs from
        numpy-financial because :func:`sp.rate` is the rank-weighted
        average treatment effect.

    Examples
    --------
    The yield of a ten-year bond with a 6 per cent coupon bought at 95:

    >>> import statspai as sp
    >>> round(sp.interest_rate(10, 6, -95, 100), 6)
    0.067021
    """
    w = _timing(when, "interest_rate")
    n = float(nper)
    if n != np.floor(n) or n < 1:
        raise MethodIncompatibility(
            f"interest_rate: nper= must be a whole number of periods, got {nper!r}.",
            recovery_hint="Change the period, e.g. months for years.",
        )
    flows = np.zeros(int(n) + 1)
    flows[0] += float(pv)
    flows[-1] += float(fv)
    if w:
        flows[:-1] += float(pmt)
    else:
        flows[1:] += float(pmt)
    roots = _rate_roots(flows, np.arange(flows.size, dtype=float))
    return float(_choose(roots, float(guess or 0.0), False, "interest_rate"))
