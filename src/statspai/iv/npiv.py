"""
Nonparametric IV (NPIV) by sieve two-stage least squares.

The structural function ``h`` in ``Y = h(D) + X'b + U`` with
``E[U | Z, X] = 0`` is approximated by a series ``p(D)'c`` and the
coefficients solve the sample moment conditions

    sum_i q(Z_i, X_i) (Y_i - p(D_i)'c - X_i'b) = 0

with a series ``q`` of the instruments: two-stage least squares in which
*every* series term of ``D`` is an endogenous regressor (Newey and Powell
2003; Blundell, Chen and Kristensen 2007). The series are global
polynomials or cubic B-splines with knots at the quantiles.

Regressing ``Y`` on ``p(Dhat)``, with ``Dhat`` the first-stage fit, is a
different and inconsistent procedure unless ``h`` is linear, because the
series of a projection is not the projection of the series. This function
computed it until December 2026.

References
----------
Newey, W.K. and Powell, J.L. (2003). "Instrumental Variable Estimation
    of Nonparametric Models." *Econometrica*, 71(5), 1565-1578. [@newey2003instrumental]

Blundell, R., Chen, X. and Kristensen, D. (2007). "Semi-Nonparametric
    IV Estimation of Shape-Invariant Engel Curves." *Econometrica*,
    75(6), 1613-1669. [@blundell2007semi]

Darolles, S., Fan, Y., Florens, J.-P. and Renault, E. (2011). "Nonparametric
    instrumental regression." *Econometrica*, 79(5), 1541-1565.
    [@darolles2011nonparametric]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Union

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..core._critical import Z95
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..core._linalg import pinv as _pinv
from ..exceptions import DataInsufficient, IdentificationFailure, MethodIncompatibility


@dataclass
class NPIVResult(ResultProtocolMixin):
    """Nonparametric IV estimation result.

    Attributes
    ----------
    h_values, h_se : ndarray
        Structural function on ``d_grid`` (control variables at their
        means) and its pointwise standard error, robust to
        heteroskedasticity.
    d_grid : ndarray
        Treatment values, in the units of the data.
    first_stage_f : float
        F statistic of the instrument series in the regression of ``D``.
        It says nothing about the nonlinear terms: see
        ``extra["ill_posedness"]``.
    residuals : ndarray
        ``Y - h(D) - X'b`` for the rows without missing values.
    extra : dict
        ``theta`` (series coefficients, then those of the controls),
        ``cov`` (their covariance), ``center`` and ``scale`` of ``D`` in
        the polynomial basis, ``ill_posedness`` (the inverse of the
        smallest canonical correlation of the two series; large values
        mean an imprecise ``h``), ``rows`` (positions used).

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> z, v = rng.normal(size=(2, 500))
    >>> d = z + 0.5 * v
    >>> df = pd.DataFrame({"y": d**2 + v, "d": d, "z": z})
    >>> r = sp.iv.npiv("y", "d", "z", data=df, k_d=2, k_z=3)
    >>> isinstance(r, sp.iv.NPIVResult)
    True
    """

    h_values: np.ndarray
    h_se: np.ndarray
    d_grid: np.ndarray
    first_stage_f: float
    regularization: float
    basis_type: str
    k_d: int
    k_z: int
    n_obs: int
    residuals: np.ndarray
    extra: dict

    def summary(self) -> str:
        lines = [
            "Nonparametric IV (Newey-Powell 2003 sieve)",
            "-" * 60,
            f"  Observations         : {self.n_obs}",
            f"  Basis                : {self.basis_type}  (k_d={self.k_d}, "
            f"k_z={self.k_z})",
            f"  Ridge penalty        : {self.regularization:.4g}",
            f"  First-stage F        : {self.first_stage_f:.2f}",
            f"  Ill-posedness        : {self.extra['ill_posedness']:.2f}",
            f"  h(D) evaluated at    : {len(self.d_grid)} grid points "
            f"[{self.d_grid.min():.2f}, {self.d_grid.max():.2f}]",
        ]
        return "\n".join(lines)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "D": self.d_grid,
                "h": self.h_values,
                "se": self.h_se,
                "ci_lower": self.h_values - Z95 * self.h_se,
                "ci_upper": self.h_values + Z95 * self.h_se,
            }
        )


def _grab(v: Any, data: Any, cols: bool = False) -> np.ndarray:
    if isinstance(v, str):
        return np.asarray(data[v].values.astype(float))
    if cols and isinstance(v, list) and all(isinstance(x, str) for x in v):
        return np.asarray(data[v].values.astype(float))
    return np.asarray(v, dtype=float)


class _Basis:
    """Series of one variable: ``K + 1`` functions whose span contains the
    constant, fixed by the sample it is built from."""

    def __init__(self, x: np.ndarray, K: int, kind: str):
        self.K, self.kind = int(K), kind
        self.center, self.scale = float(x.mean()), float(x.std()) or 1.0
        if kind == "auto":
            self.kind = "polynomial" if K <= 5 else "bspline"
        elif kind not in ("polynomial", "bspline"):
            raise MethodIncompatibility(
                f"npiv: Unknown basis: {kind!r}.",
                recovery_hint="Use 'auto', 'polynomial' or 'bspline'.",
            )
        if self.kind == "bspline":
            deg = min(3, self.K)
            inner = np.quantile(x, np.linspace(0, 1, self.K - deg + 2)[1:-1])
            lo, hi = float(x.min()), float(x.max())
            inner = np.unique(inner[(inner > lo) & (inner < hi)])
            self.knots = np.r_[[lo] * (deg + 1), inner, [hi] * (deg + 1)]
            self.deg = deg

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.kind == "polynomial":
            return np.vander((x - self.center) / self.scale, self.K + 1, True)
        from scipy.interpolate import BSpline

        size = len(self.knots) - self.deg - 1
        return np.asarray(BSpline(self.knots, np.eye(size), self.deg)(x))

    def free(self, x: np.ndarray) -> np.ndarray:
        """The functions without the constant: zero at ``x = 0``."""
        return np.asarray((self(x) - self(np.zeros(1)))[:, 1:])


def _residualize(M: np.ndarray, W: Optional[np.ndarray]) -> np.ndarray:
    if W is None or W.size == 0 or W.shape[1] == 0:
        return M
    b, *_ = _lstsq(W, M, rcond=None)
    return np.asarray(M - W @ b)


def _orthonormal(Q: np.ndarray) -> np.ndarray:
    """Orthonormal basis of the columns of ``Q``; redundant ones (a
    polynomial in an instrument with few values) are dropped."""
    norm = np.linalg.norm(Q, axis=0)
    u, s, _ = np.linalg.svd(Q / np.where(norm > 0, norm, 1.0), full_matrices=False)
    return np.asarray(u[:, s > 1e-10 * s[0]])


def npiv(
    y: Union[np.ndarray, pd.Series, str],
    endog: Union[np.ndarray, pd.Series, str],
    instruments: Union[np.ndarray, pd.DataFrame, pd.Series, str, list],
    exog: Any = None,
    data: Optional[pd.DataFrame] = None,
    k_d: int = 4,
    k_z: int = 4,
    basis: str = "auto",
    regularization: float = 0.0,
    d_grid: Optional[np.ndarray] = None,
    add_const: bool = True,
) -> NPIVResult:
    """
    Nonparametric IV by sieve two-stage least squares.

    Estimates ``h`` in ``Y = h(D) + X'b + U``, ``E[U | Z, X] = 0``: the
    series of ``D`` is instrumented by the series of ``Z``
    [@newey2003instrumental]. R ``npiv::npiv`` with fixed dimensions.

    Parameters
    ----------
    y : str, array or Series
        Outcome.
    endog : str, array or Series
        Endogenous regressor ``D``.
    instruments : str, list of str, array or DataFrame
        Excluded instruments ``Z``. With several, the instrument series
        is the union of the series of each.
    exog : str, list of str or array, optional
        Exogenous controls; they enter linearly and instrument
        themselves.
    data : DataFrame, optional
        Data holding the named columns.
    k_d : int, default 4
        Dimension of the series of ``D`` besides the constant: the
        polynomial degree, or, for B-splines, the number of functions
        minus one (degree 3 and ``k_d - 3`` interior knots at the
        quantiles). It is the smoothing parameter: too large a value
        gives a noisy ``h``, the more so the weaker the instruments.
    k_z : int, default 4
        The same for each instrument. Identification needs at least
        ``k_d`` instrument terms.
    basis : {"auto", "polynomial", "bspline"}, default "auto"
        ``"auto"`` uses polynomials up to dimension 5 and B-splines above.
    regularization : float, default 0.0
        Ridge penalty on the non-constant series coefficients, added to
        their projected cross-product matrix (``D`` standardised for
        polynomials).
    d_grid : array, optional
        Values of ``D`` at which ``h`` is returned, in the units of the
        data. Default: 100 points over the sample range. The series
        estimate is imprecise at the ends of that range.
    add_const : bool, default True
        Include a constant. With ``False`` the estimate satisfies
        ``h(0) = 0``.

    Returns
    -------
    NPIVResult

    Notes
    -----
    Standard errors are the two-stage least squares sandwich (HC0) of the
    series regression evaluated at the grid, for the given dimensions:
    they do not cover the approximation error of the series. A choice of
    ``k_d`` can be judged by the stability of ``h`` and by
    ``extra["ill_posedness"]``.

    References
    ----------
    [@newey2003instrumental], [@blundell2007semi],
    [@darolles2011nonparametric]

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> z, v = rng.normal(size=(2, 2000))
    >>> d = z + 0.5 * v
    >>> df = pd.DataFrame({"y": d**2 + v, "d": d, "z": z})
    >>> r = sp.iv.npiv("y", "d", "z", data=df, k_d=2, k_z=3, d_grid=[-1.0, 0.0, 1.0])
    >>> bool(np.all(np.abs(r.h_values - [1.0, 0.0, 1.0]) < 0.15))
    True
    """
    Y: np.ndarray = _grab(y, data).reshape(-1)
    D: np.ndarray = _grab(endog, data).reshape(-1)
    Z: np.ndarray = _grab(instruments, data, cols=True)
    Z = Z.reshape(len(Z), -1)
    X: np.ndarray = (
        np.empty((len(Y), 0)) if exog is None else _grab(exog, data, cols=True)
    )
    X = X.reshape(len(X), -1)
    if not len(Y) == len(D) == len(Z) == len(X):
        raise MethodIncompatibility(
            "npiv: y, endog, instruments and exog have different lengths.",
            recovery_hint="Pass column names together with data=.",
        )
    if int(k_d) < 1 or int(k_z) < 1:
        raise MethodIncompatibility(
            "npiv: k_d and k_z must be at least 1.",
            recovery_hint="k_d=1 is linear two-stage least squares.",
        )
    if not regularization >= 0:
        raise MethodIncompatibility(
            "npiv: regularization must be non-negative.",
            recovery_hint="Use 0 for the unpenalised estimate.",
        )
    full = np.column_stack([Y, D, Z, X])
    rows = np.flatnonzero(np.isfinite(full).all(axis=1))
    Y, D, Z, X = Y[rows], D[rows], Z[rows], X[rows]
    n = len(Y)
    terms = int(k_d) + int(k_z) * Z.shape[1] + X.shape[1] + 1
    if n <= terms:
        raise DataInsufficient(
            f"npiv: {n} complete observations for {terms} series terms.",
            recovery_hint="Lower k_d and k_z.",
            diagnostics={"n_obs": n, "terms": terms},
        )
    if np.ptp(D) == 0:
        raise IdentificationFailure(
            "npiv: the endogenous regressor is constant.",
            recovery_hint="Check the column and the estimation sample.",
        )

    # Series. The constant is spanned by the first block of each side.
    base_d = _Basis(D, int(k_d), basis)
    one = np.ones((n, 1))
    ex = X - X.mean(axis=0) if add_const else X
    if add_const:
        P = np.column_stack([base_d(D), ex])
    else:
        P = np.column_stack([base_d.free(D), ex])
    own = [_Basis(z, int(k_z), basis)(z) for z in Z.T if np.ptp(z) > 0]
    instr = [_residualize(b, one) for b in own] if add_const else own
    excluded = np.column_stack(instr) if instr else np.empty((n, 0))
    const = one if add_const else np.empty((n, 0))
    Q = _orthonormal(np.column_stack([const, ex, excluded]))
    J = P.shape[1]
    if Q.shape[1] < J:
        raise IdentificationFailure(
            f"npiv: {Q.shape[1]} independent instrument terms for {J} "
            "coefficients, so h is not identified at this dimension.",
            recovery_hint="Lower k_d, raise k_z, or add instruments. A binary "
            "instrument identifies a linear h only.",
            diagnostics={"instrument_terms": int(Q.shape[1]), "coefficients": J},
        )
    Pq = Q.T @ P
    u_svd = np.linalg.svd(Q.T @ _orthonormal(P), compute_uv=False)
    weakest = float(u_svd[-1])
    if weakest < 1e-8:
        raise IdentificationFailure(
            "npiv: a combination of the series terms of the endogenous "
            "regressor is uncorrelated with every instrument term.",
            recovery_hint="Lower k_d or use stronger instruments.",
            diagnostics={"smallest_canonical_correlation": weakest},
        )

    # Two-stage least squares, with an optional ridge on h.
    A = Pq.T @ Pq
    if regularization > 0:
        size = J - X.shape[1]
        if add_const and base_d.kind == "bspline":
            # The constant is the sum of the functions: leave it free.
            pen = np.eye(size) - np.full((size, size), 1.0 / size)
        else:
            pen = np.eye(size)
            if add_const:
                pen[0, 0] = 0.0
        A[:size, :size] += regularization * pen
        bread = np.linalg.inv(A)
        theta = bread @ (Pq.T @ (Q.T @ Y))
    else:
        theta = _lstsq(Pq, Q.T @ Y, rcond=None)[0]
        half = _pinv(Pq)
        bread = half @ half.T
    residuals = Y - P @ theta
    score = (Q @ Pq) * residuals[:, None]
    cov_theta = bread @ (score.T @ score) @ bread

    # First stage of D itself.
    W = np.column_stack([const, ex])
    r_full = _residualize(D.reshape(-1, 1), Q).ravel()
    r_null = _residualize(D.reshape(-1, 1), W).ravel()
    rss = float(r_full @ r_full)
    extra_terms = Q.shape[1] - (_matrix_rank(W) if W.shape[1] else 0)
    first_f = float("inf")
    if rss > 1e-20 * float(r_null @ r_null):
        gain = float(r_null @ r_null) - rss
        first_f = (gain / max(extra_terms, 1)) / (rss / (n - Q.shape[1]))

    # h on the grid, controls at their means.
    if d_grid is None:
        d_grid = np.linspace(float(D.min()), float(D.max()), 100)
    d_grid = np.asarray(d_grid, dtype=float).reshape(-1)
    at = base_d(d_grid) if add_const else base_d.free(d_grid)
    h_grid = at @ theta[: at.shape[1]]
    block = cov_theta[: at.shape[1], : at.shape[1]]
    h_se = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", at, block, at), 0.0))

    _result = NPIVResult(
        h_values=h_grid,
        h_se=h_se,
        d_grid=d_grid,
        first_stage_f=float(first_f),
        regularization=float(regularization),
        basis_type=basis,
        k_d=k_d,
        k_z=k_z,
        n_obs=n,
        residuals=residuals,
        extra={
            "theta": theta,
            "cov": cov_theta,
            "center": base_d.center,
            "scale": base_d.scale,
            "ill_posedness": 1.0 / weakest,
            "rows": rows,
        },
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.iv.npiv",
            params={
                "y": y if isinstance(y, str) else None,
                "endog": endog if isinstance(endog, str) else None,
                "k_d": k_d,
                "k_z": k_z,
                "basis": basis,
                "regularization": regularization,
                "add_const": add_const,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result


__all__ = ["npiv", "NPIVResult"]
