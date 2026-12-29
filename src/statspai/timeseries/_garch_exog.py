"""Regressors of the mean equation of :func:`statspai.garch` (``exog=``).

``y_t = mu + x_t' b + u_t`` (Stata ``arch y x1 x2, ...``): the series and
its regressors are read together, so that the rows dropped at the ends
(the first row of a lag or a difference) are the same for both.
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import MethodIncompatibility
from ._forecast_common import require_time_order

#: values of ``constraints=``
CONSTRAINTS = ("stationary", "positive_variance")
#: with ``constraints='positive_variance'``, a conditional variance below
#: this fraction of the sample variance of the residuals is infeasible: the
#: likelihood grows without bound as a variance approaches zero at a date
#: whose residual is near zero
VARIANCE_FLOOR = 1e-6


def check_constraints(constraints: object) -> str:
    """``constraints=`` after checking it is one of :data:`CONSTRAINTS`."""
    if constraints not in CONSTRAINTS:
        raise MethodIncompatibility(
            f"garch: constraints={constraints!r} is not one of {list(CONSTRAINTS)}.",
            recovery_hint="'stationary' (default) keeps omega > 0, the ARCH "
            "and GARCH coefficients >= 0 and their sum < 1; "
            "'positive_variance' only requires positive conditional "
            "variances in the sample (Stata's unconstrained arch).",
            diagnostics={"allowed": list(CONSTRAINTS)},
        )
    return str(constraints)


def _names_of(exog: Any, k: int) -> List[str]:
    if isinstance(exog, pd.DataFrame):
        return [str(c) for c in exog.columns]
    if isinstance(exog, pd.Series) and exog.name is not None:
        return [str(exog.name)]
    return [f"x{j + 1}" for j in range(k)]


def series_and_regressors(
    y: object, exog: Any, data: Optional[pd.DataFrame]
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """The series and the T x k matrix of regressors, with their names.

    With ``data=``, ``y`` and ``exog`` name columns (``exog`` a name or a
    list of names); the rows where any of them is missing at either end
    are dropped, and a missing value inside the sample is an error. Without
    ``data=``, ``exog`` is an array, Series or DataFrame with one row per
    observation of ``y``.
    """
    if data is not None:
        cols = [exog] if isinstance(exog, str) else list(exog)
        if not cols or not all(isinstance(c, str) for c in cols):
            raise MethodIncompatibility(
                "garch: with data=, exog= is a column name or a list of names.",
                recovery_hint="sp.garch('y', data=df, exog=['x1', 'x2']).",
            )
        missing = [c for c in [y] + cols if not isinstance(c, str) or c not in data]
        if missing:
            raise MethodIncompatibility(
                f"garch: {missing} are not columns of data.",
                recovery_hint="Check the column names.",
                diagnostics={"columns": [str(c) for c in data.columns][:20]},
            )
        require_time_order(data.index, fn="garch")
        block = data[[y] + cols].to_numpy(dtype=float)
        ok = np.all(np.isfinite(block), axis=1)
        keep = np.flatnonzero(ok)
        if keep.size == 0:
            raise MethodIncompatibility(
                "garch: no row has y and every regressor non-missing."
            )
        block = block[keep[0] : keep[-1] + 1]
        if not np.all(np.isfinite(block)):
            raise MethodIncompatibility(
                "garch: y or a regressor is missing inside the sample; the "
                "recursion needs consecutive observations.",
                recovery_hint="Drop or impute the gap first.",
            )
        return block[:, 0], block[:, 1:], [str(c) for c in cols]
    if isinstance(exog, str) or (
        isinstance(exog, (list, tuple)) and exog and isinstance(exog[0], str)
    ):
        raise MethodIncompatibility(
            "garch: exog= names columns; pass data= as well.",
            recovery_hint="sp.garch('y', data=df, exog=['x']), or pass arrays.",
        )
    from .garch import _series_argument

    y_arr = _series_argument(y, None, "garch")
    if isinstance(exog, (pd.Series, pd.DataFrame)):
        require_time_order(exog.index, fn="garch")
    X = np.asarray(exog, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2 or X.shape[0] != y_arr.shape[0]:
        raise MethodIncompatibility(
            f"garch: exog has shape {X.shape}; it needs one row per "
            f"observation of y ({y_arr.shape[0]}).",
            recovery_hint="Pass a T x k array, or columns with data=.",
        )
    if not np.all(np.isfinite(X)):
        raise MethodIncompatibility(
            "garch: exog contains NaN or inf.",
            recovery_hint="Drop the rows (with y) or pass columns with data=, "
            "which trims missing rows at either end.",
        )
    return y_arr, X, _names_of(exog, X.shape[1])


def check_design(X: np.ndarray, mean: bool) -> None:
    """Refuse regressors that are constant (with ``mean=True``) or
    collinear: their coefficients are not identified."""
    T, k = X.shape
    if k == 0:
        raise MethodIncompatibility("garch: exog= has no columns.")
    design = np.column_stack(([np.ones(T)] if mean else []) + [X])
    rank = _matrix_rank(design)
    if rank < design.shape[1] or (mean and np.any(np.std(X, axis=0) == 0.0)):
        raise MethodIncompatibility(
            "garch: the regressors of the mean are collinear (or constant "
            "alongside the constant mean); their coefficients are not "
            "identified.",
            recovery_hint="Drop the redundant column, or pass mean=False "
            "when a column is the constant.",
            diagnostics={"rank": int(rank), "columns": int(design.shape[1])},
        )


def warn_if_degenerate(s2: np.ndarray, floor: float) -> bool:
    """Warn when the smallest conditional variance of a
    ``constraints='positive_variance'`` fit sits at the floor: the
    likelihood is then climbing towards a zero variance, not a maximum."""
    import warnings

    low = float(np.min(s2))
    if low < 10.0 * floor:
        warnings.warn(
            f"garch: a conditional variance of the estimate is {low:.3g}, at "
            "the floor of constraints='positive_variance' (1e-6 of the "
            "sample variance). Without the sign restrictions the likelihood "
            "grows without bound as a variance approaches zero; the estimate "
            "is not an interior maximum and its standard errors are not "
            "valid.",
            RuntimeWarning,
            stacklevel=3,
        )
        return True
    return False


#: Score statistic below which an estimate counts as a stationary point: the
#: log likelihood could rise by about half of it.
_STATIONARY = 1e-6


def score_statistic(scores: np.ndarray, scale: np.ndarray) -> float:
    """``s' (S'S)^{-1} s`` of the T x K per-observation ``scores`` (NaN when
    a score is not finite). It is unchanged by a rescaling of the columns;
    ``scale`` only conditions the least-squares problem."""
    S = np.asarray(scores, float) * np.asarray(scale, float)
    if not np.all(np.isfinite(S)):
        return float("nan")
    # the explained sum of squares of 1 on S
    size = np.sqrt(np.sum(S**2, axis=0))
    S = S / np.where(size > 0.0, size, 1.0)
    return float(np.sum(S @ _lstsq(S, np.ones(len(S)), rcond=None)[0]))


def interior_maximum(scores: np.ndarray, scale: np.ndarray) -> bool:
    """Whether a ``constraints='positive_variance'`` estimate is a
    stationary point; warn when it is not.

    Without the sign restrictions the likelihood can keep rising up to the
    edge of the region where every conditional variance stays positive
    (an explosive variance equation on data with little volatility
    clustering). The search then stops on that edge with a large score,
    and the curvature there is no basis for standard errors. The test is
    the score statistic ``s' (S'S)^{-1} s`` (``S`` the per-observation
    scores, ``s`` their sum), which does not depend on the units of the
    parameters: about 1e-13 at an interior maximum and above 10 on the edge.
    Until 1.51.1 it was the largest scaled score against 1e-3. Where a
    parameter is known to 1e-3 of its scale, rounding alone reaches that.
    """
    import warnings

    stat = score_statistic(scores, scale)
    if stat < _STATIONARY:
        return True
    warnings.warn(
        "garch: with constraints='positive_variance' the likelihood rises up "
        "to the edge of the region where the conditional variances stay "
        f"positive (score statistic {stat:.3g}, zero at a maximum); the "
        "estimate is not an interior maximum, so its standard errors are "
        "set to NaN. constraints='stationary' fits the restricted model.",
        RuntimeWarning,
        stacklevel=3,
    )
    return False
