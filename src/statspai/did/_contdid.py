"""One ``(g, t)`` cell of DiD with a continuous treatment.

The estimator is the parametric (sieve) one of Callaway, Goodman-Bacon and
Sant'Anna [callaway2024difference]. Within a cell, every unit has an outcome
change ``dy`` between the base period and period ``t``. Units with a positive
dose are treated, units with dose zero are the comparison group. Under strong
parallel trends

* ``ATT(d) = E[dy | D = d] - E[dy | D = 0]``,
* ``ACRT(d) = dATT(d) / dd``,

and the paper's summary parameters average them over the treated doses:
``ATT^o = E[ATT(D) | D > 0]`` and ``ACRT^o = E[ACRT(D) | D > 0]``.

``E[dy | D = d]`` among the treated is a regression of ``dy`` on an intercept
and a B-spline basis in the dose, so ``ACRT(d)`` is the same coefficients on
the derivative of the basis. The comparison group enters only through its mean
change, which is why the ACRT is identified even without it.

Provenance
----------
Written clean-room on 2026-12-16 from the paper [callaway2024difference], the
``contdid`` help pages and NEWS (documentation), and the output of ``contdid``
0.1.3 run as a black box on the parity fixtures. No ``contdid``, ``ptetools``
or ``BMisc`` source code was consulted. The conventions pinned by that output
are recorded where they are implemented:

* The spline basis is that of R ``splines::bs`` with ``intercept = FALSE``: the
  full B-spline basis on the knot vector with ``degree + 1`` copies of each
  boundary knot, first column dropped, plus a separate regression intercept.
* The boundary knots are the smallest and largest positive dose in the cell,
  and the reported curves are evaluated on that same basis (``contdid`` 0.1.3,
  its NEWS #16).
* The default dose grid is the 10th to 99th percentiles of the positive doses
  in steps of one percentage point; quantiles are R's default type 7.
* Interior knots placed by quantile sit at the ``j / (k + 1)`` quantiles of
  the positive doses.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.interpolate import BSpline

from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = [
    "ContDoseFit",
    "bspline_basis",
    "cont_did_cell",
    "default_dose_grid",
    "knots_by_quantile",
]

_CONTEXT = "continuous DiD"


@dataclass
class ContDoseFit:
    """One ``(g, t)`` cell of the continuous-treatment estimator.

    Attributes
    ----------
    dose_grid : ndarray
        Doses at which the curves are reported.
    att_d, acrt_d : ndarray
        ``ATT(d)`` and ``ACRT(d)`` on ``dose_grid``.
    att_overall, acrt_overall : float
        Averages of ``ATT(D)`` and ``ACRT(D)`` over the treated units.
    influence : ndarray
        Influence function of ``acrt_overall``, one entry per input unit, on
        the scale of the whole cell: ``var(acrt_overall)`` is estimated by
        ``mean(influence ** 2) / len(influence)``. Zero for comparison units,
        because the ACRT does not depend on them, and for units with a
        negative or missing dose, which belong to neither group.
    coefficients : ndarray
        Intercept followed by the spline coefficients of the treated-unit
        regression.
    knots : ndarray
        Interior knots of the basis.
    n_treated, n_control : int
        Units with a positive dose and with dose zero.
    """

    dose_grid: np.ndarray
    att_d: np.ndarray
    acrt_d: np.ndarray
    att_overall: float
    acrt_overall: float
    influence: np.ndarray
    coefficients: np.ndarray
    knots: np.ndarray
    n_treated: int
    n_control: int


def bspline_basis(
    x: Sequence[float],
    *,
    degree: int,
    knots: Sequence[float],
    lower: float,
    upper: float,
    deriv: int = 0,
) -> np.ndarray:
    """B-spline basis in the convention of R ``splines::bs(intercept=FALSE)``.

    Parameters
    ----------
    x : sequence of float
        Points at which to evaluate the basis.
    degree : int
        Polynomial degree, at least 1.
    knots : sequence of float
        Interior knots, strictly inside ``(lower, upper)``.
    lower, upper : float
        Boundary knots.
    deriv : int, default 0
        Order of the derivative to return; ``0`` gives the basis itself.

    Returns
    -------
    ndarray of shape ``(len(x), degree + len(knots))``
        The basis (or its derivative) without its first column, which the
        regression intercept replaces. Points outside ``[lower, upper]`` get
        the polynomial continuation of the nearest piece.
    """
    degree = int(degree)
    if degree < 1:
        raise MethodIncompatibility(
            f"{_CONTEXT}: spline `degree` must be at least 1.",
            diagnostics={"context": _CONTEXT, "degree": degree},
        )
    lower, upper = float(lower), float(upper)
    interior = np.sort(np.asarray(knots, dtype=float).ravel())
    if interior.size and (interior[0] <= lower or interior[-1] >= upper):
        raise MethodIncompatibility(
            f"{_CONTEXT}: interior knots must lie strictly inside the "
            "observed dose range.",
            diagnostics={
                "context": _CONTEXT,
                "knots": interior.tolist(),
                "range": [lower, upper],
            },
        )
    if not upper > lower:
        raise MethodIncompatibility(
            f"{_CONTEXT}: the dose takes a single value, so a spline in it "
            "cannot be fitted.",
            diagnostics={"context": _CONTEXT, "range": [lower, upper]},
        )
    t = np.concatenate(
        [np.full(degree + 1, lower), interior, np.full(degree + 1, upper)]
    )
    n_basis = t.size - degree - 1
    # Coefficient matrix = identity: column j of the vector-valued spline is
    # the j-th basis function, so derivatives come for free.
    spline = BSpline(t, np.eye(n_basis), degree, extrapolate=True)
    if deriv:
        spline = spline.derivative(int(deriv))
    values = spline(np.asarray(x, dtype=float).ravel())
    return np.asarray(values)[:, 1:]


def _ols(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Least squares with a rank check; returns ``(coefficients, residuals)``."""
    if _matrix_rank(X) < X.shape[1]:
        raise DataInsufficient(
            f"{_CONTEXT}: the dose spline basis is collinear on this cell -- "
            "usually too many knots for the doses actually observed.",
            diagnostics={"context": _CONTEXT, "n": X.shape[0], "k": X.shape[1]},
        )
    beta = _lstsq(X, y, rcond=None)[0]
    return beta, y - X @ beta


def cont_did_cell(
    *,
    dose: np.ndarray,
    dy: np.ndarray,
    dose_grid: np.ndarray,
    degree: int = 1,
    knots: Optional[Sequence[float]] = None,
) -> ContDoseFit:
    """Estimate ``ATT(d)``, ``ACRT(d)`` and their averages for one cell.

    Parameters
    ----------
    dose : ndarray
        Dose of each unit in the cell; zero for comparison units.
    dy : ndarray
        Outcome change of each unit between the base period and ``t``.
    dose_grid : ndarray
        Doses at which to report the curves.
    degree : int, default 1
        Degree of the B-spline in the dose.
    knots : sequence of float, optional
        Interior knots; none by default (a global polynomial).

    Returns
    -------
    ContDoseFit

    Raises
    ------
    DataInsufficient
        No treated units, no comparison units, or a spline basis that is
        collinear on the treated doses.
    MethodIncompatibility
        ``degree < 1``, knots outside the treated dose range, a single
        treated dose, or ``dose`` and ``dy`` of different lengths.
    """
    dose = np.asarray(dose, dtype=float).ravel()
    dy = np.asarray(dy, dtype=float).ravel()
    grid = np.asarray(dose_grid, dtype=float).ravel()
    interior = np.asarray([] if knots is None else knots, dtype=float).ravel()
    if dose.shape != dy.shape:
        raise MethodIncompatibility(
            f"{_CONTEXT}: dose and dy have different lengths "
            f"({dose.size} and {dy.size}).",
            diagnostics={"context": _CONTEXT, "n_dose": dose.size, "n_dy": dy.size},
        )

    treated = dose > 0
    control = dose == 0
    n_treated, n_control = int(treated.sum()), int(control.sum())
    if n_treated == 0:
        raise DataInsufficient(
            f"{_CONTEXT}: no units with a positive dose in this cell.",
            diagnostics={"context": _CONTEXT},
        )
    if n_control == 0:
        raise DataInsufficient(
            f"{_CONTEXT}: no zero-dose units to level the curve against, so "
            "ATT(d) is not identified (ACRT(d) would still be).",
            diagnostics={"context": _CONTEXT, "n_treated": n_treated},
        )

    d1, y1 = dose[treated], dy[treated]
    lower, upper = float(d1.min()), float(d1.max())

    def basis(points, deriv=0):
        return bspline_basis(
            points,
            degree=degree,
            knots=interior,
            lower=lower,
            upper=upper,
            deriv=deriv,
        )

    X = np.column_stack([np.ones(n_treated), basis(d1)])
    beta, resid = _ols(X, y1)
    gamma = beta[1:]
    control_mean = float(np.mean(dy[control]))

    # Curves on the fitted basis: the conditional mean minus the comparison
    # mean, and its derivative.
    att_d = beta[0] + basis(grid) @ gamma - control_mean
    acrt_d = basis(grid, deriv=1) @ gamma

    att_overall = float(np.mean(X @ beta)) - control_mean
    slopes = basis(d1, deriv=1) @ gamma
    acrt_overall = float(np.mean(slopes))

    # Influence of the average derivative among the treated: the spread of
    # the unit-level slopes around their mean, plus the delta-method term for
    # the estimated coefficients. ``mean_grad`` is the gradient of the average
    # derivative in beta (zero for the intercept).
    mean_grad = np.concatenate([[0.0], basis(d1, deriv=1).mean(axis=0)])
    bread = np.linalg.inv(X.T @ X / n_treated)
    psi_treated = (slopes - acrt_overall) + (X * resid[:, None]) @ bread @ mean_grad
    # Rescale from the treated units to the whole cell so that
    # var = mean(influence ** 2) / n holds with n the cell size.
    influence = np.zeros(dose.size)
    influence[treated] = (dose.size / n_treated) * psi_treated

    return ContDoseFit(
        dose_grid=grid,
        att_d=np.asarray(att_d, dtype=float),
        acrt_d=np.asarray(acrt_d, dtype=float),
        att_overall=att_overall,
        acrt_overall=acrt_overall,
        influence=influence,
        coefficients=beta,
        knots=interior,
        n_treated=n_treated,
        n_control=n_control,
    )


def default_dose_grid(
    dose: np.ndarray, *, lower_q: float = 0.1, upper_q: float = 0.99
) -> np.ndarray:
    """Quantiles of the positive doses, one percentage point apart.

    Parameters
    ----------
    dose : ndarray
        Doses; zeros and missing values are ignored.
    lower_q, upper_q : float
        First and last quantile, rounded to whole percentage points.

    Returns
    -------
    ndarray
        The 10th, 11th, ..., 99th percentiles by default (90 points), using
        linear interpolation (R ``quantile`` type 7).
    """
    pos = np.asarray(dose, dtype=float).ravel()
    pos = pos[pos > 0]
    if pos.size == 0:
        raise DataInsufficient(
            f"{_CONTEXT}: no positive doses to build a grid from.",
            diagnostics={"context": _CONTEXT},
        )
    # Integer percents divided by 100 give the exact decimal probabilities,
    # free of the drift an accumulated 0.01 step would add.
    lo, hi = int(round(lower_q * 100)), int(round(upper_q * 100))
    return np.quantile(pos, np.arange(lo, hi + 1) / 100.0)


def knots_by_quantile(dose: np.ndarray, num_knots: int) -> List[float]:
    """Interior knots at equally spaced quantiles of the positive doses.

    Parameters
    ----------
    dose : ndarray
        Doses; zeros and missing values are ignored.
    num_knots : int
        Number of knots ``k``; ``k <= 0`` gives none.

    Returns
    -------
    list of float
        The ``j / (k + 1)`` quantiles for ``j = 1, ..., k``.
    """
    k = int(num_knots)
    if k <= 0:
        return []
    pos = np.asarray(dose, dtype=float).ravel()
    pos = pos[pos > 0]
    probs = np.linspace(0.0, 1.0, k + 2)[1:-1]
    return [float(v) for v in np.quantile(pos, probs)]
