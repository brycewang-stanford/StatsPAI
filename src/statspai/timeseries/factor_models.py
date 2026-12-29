"""Factor models of a panel of time series: asymptotic principal components
and the factor model with constrained loadings."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = [
    "asymptotic_pca",
    "AsymptoticPCAResult",
    "constrained_factor",
    "ConstrainedFactorResult",
]


def _panel(
    data: Any, variables: Optional[Sequence[str]], who: str
) -> Tuple[np.ndarray, List[str], pd.Index]:
    from .._input_validation import check_columns

    if not isinstance(data, pd.DataFrame):
        arr = np.asarray(data, dtype=float)
        if arr.ndim != 2:
            raise MethodIncompatibility(
                f"sp.{who}: data must be a T x N panel.",
                recovery_hint="Periods in the rows, series in the columns.",
            )
        data = pd.DataFrame(arr, columns=[f"y{i + 1}" for i in range(arr.shape[1])])
    if variables is None:
        variables = data.select_dtypes(include=[np.number]).columns.tolist()
    names = list(variables)
    check_columns(data, {"variables": names}, function=f"sp.{who}")
    X = data[names].to_numpy(dtype=float)
    if not np.isfinite(X).all():
        raise MethodIncompatibility(
            f"sp.{who}: the panel has missing or infinite values.",
            recovery_hint="Use a balanced panel: drop the periods or the "
            "series with gaps.",
        )
    return X, [str(v) for v in names], data.index


def _fix_signs(load: np.ndarray, fac: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Largest loading of each factor positive."""
    big = np.abs(load).argmax(axis=0)
    sign = np.sign(load[big, np.arange(load.shape[1])])
    sign[sign == 0] = 1.0
    return load * sign, fac * sign


def _table(values: np.ndarray, rows: Any, prefix: str = "factor") -> pd.DataFrame:
    cols = [f"{prefix}{j + 1}" for j in range(values.shape[1])]
    return pd.DataFrame(values, index=rows, columns=cols)


@dataclass
class AsymptoticPCAResult(ResultProtocolMixin):
    """Factors of :func:`statspai.asymptotic_pca`.

    Attributes
    ----------
    factors : pandas.DataFrame
        ``T x r``, with ``F'F / T = I``.
    loadings : pandas.DataFrame
        ``N x r``, the least-squares slopes of each series on the factors.
    eigenvalues : numpy.ndarray
        Of ``X X' / (N T)``, decreasing; their share of the sum is the
        variance explained.
    explained : pandas.Series
        Share of the variation of the panel explained by each factor.
    criteria : pandas.DataFrame
        Bai and Ng's ``ICp1``, ``ICp2`` and ``ICp3`` for 0 up to
        ``max_factors`` factors.
    n_factors : int
    residual_variance : pandas.Series
        Idiosyncratic variance of each series.

    Examples
    --------
    >>> import numpy as np, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> f = rng.normal(size=(40, 2)); b = rng.normal(size=(200, 2))
    >>> sp.asymptotic_pca(f @ b.T + rng.normal(size=(40, 200))).n_factors
    2
    """

    factors: pd.DataFrame
    loadings: pd.DataFrame
    eigenvalues: np.ndarray
    explained: pd.Series
    criteria: pd.DataFrame
    n_factors: int
    residual_variance: pd.Series
    demean: str = "series"

    _citation_keys: ClassVar[Tuple[str, ...]] = ("connor1988risk", "bai2002determining")

    def summary(self) -> str:
        return "\n".join(
            [
                f"Asymptotic principal components: {self.n_factors} factor(s), "
                f"T = {len(self.factors)}, N = {len(self.loadings)}",
                "Explained share: "
                + ", ".join(f"{v:.4f}" for v in self.explained.iloc[: self.n_factors]),
                self.criteria.to_string(float_format=lambda v: f"{v:.4f}"),
            ]
        )


def asymptotic_pca(
    data: Any,
    n_factors: Optional[int] = None,
    variables: Optional[Sequence[str]] = None,
    *,
    demean: str = "series",
    max_factors: int = 8,
    criterion: str = "ICp2",
    refine: bool = False,
) -> AsymptoticPCAResult:
    """Asymptotic principal components for a panel with many more series than
    periods (Connor and Korajczyk; R ``MTS::apca``).

    The factors are eigenvectors of the ``T x T`` cross-product matrix
    ``X X' / N``, so the size of the problem is the number of periods. The
    number of factors can be chosen by the criteria of Bai and Ng.

    Parameters
    ----------
    data : DataFrame or array
        ``T x N`` panel, periods in the rows.
    n_factors : int, optional
        Number of factors. By default the minimiser of ``criterion``.
    variables : sequence of str, optional
        Columns to use; default all numeric ones.
    demean : {'series', 'period', 'none'}, default 'series'
        Remove the mean of each series over time, the cross-sectional mean
        of each period (``MTS::apca``), or nothing.
    max_factors : int, default 8
        Largest number in the table of criteria, capped at ``min(T, N) - 1``.
    criterion : {'ICp1', 'ICp2', 'ICp3'}, default 'ICp2'
    refine : bool, default False
        Second pass with each series divided by the standard deviation of
        its first-pass residual, which is more efficient when the
        idiosyncratic variances differ.

    Returns
    -------
    AsymptoticPCAResult

    Notes
    -----
    With ``demean='series'`` the factors span the same space as the scores
    of an ordinary principal component analysis of the ``N`` series.
    ``MTS::apca`` returns eigenvectors of unit length as factors: multiply
    by ``sqrt(T)`` for the scale used here. Signs make the largest loading
    of each factor positive.

    Examples
    --------
    >>> import numpy as np, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> f = rng.normal(size=(40, 2)); b = rng.normal(size=(200, 2))
    >>> fit = sp.asymptotic_pca(f @ b.T + rng.normal(size=(40, 200)))
    >>> fit.n_factors, fit.factors.shape, fit.loadings.shape
    (2, (40, 2), (200, 2))

    References
    ----------
    [@connor1988risk], [@bai2002determining], [@tsay2014multivariate]
    """
    who = "asymptotic_pca"
    X, names, index = _panel(data, variables, who)
    T, N = X.shape
    if min(T, N) < 3:
        raise DataInsufficient(
            f"sp.{who}: a {T} x {N} panel is too small.",
            recovery_hint="At least three periods and three series.",
        )
    if demean == "series":
        X = X - X.mean(axis=0)
    elif demean == "period":
        X = X - X.mean(axis=1, keepdims=True)
    elif demean != "none":
        raise MethodIncompatibility(
            f"sp.{who}: demean must be 'series', 'period' or 'none', got {demean!r}.",
            recovery_hint="Use 'series' for factors of fluctuations over time.",
        )
    cap = min(T, N) - 1
    v: Any  # the loop's option value, later the eigenvectors
    for label, v in (("n_factors", n_factors), ("max_factors", max_factors)):
        if v is not None and (
            isinstance(v, bool)
            or int(v) != v
            or v < 1
            or (label == "n_factors" and v > cap)
        ):
            raise MethodIncompatibility(
                f"sp.{who}: {label} must be an integer from 1 to {cap}, got {v!r}.",
                recovery_hint="Leave n_factors unset to choose it by a criterion.",
            )
    if criterion not in ("ICp1", "ICp2", "ICp3"):
        raise MethodIncompatibility(
            f"sp.{who}: criterion must be 'ICp1', 'ICp2' or 'ICp3', got "
            f"{criterion!r}.",
            recovery_hint="Use the default 'ICp2'.",
        )

    def pass_(Z: np.ndarray) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, int]:
        w, v = np.linalg.eigh(Z @ Z.T / (N * T))
        w, v = np.clip(w[::-1], 0.0, None), v[:, ::-1]
        if w[0] <= 0:
            raise MethodIncompatibility(
                f"sp.{who}: the panel has no variation.",
                recovery_hint="Check the data.",
            )
        top = min(int(max_factors), cap)
        left = w.sum() - np.concatenate([[0.0], np.cumsum(w)])[: top + 1]
        r = np.arange(top + 1)
        low = min(N, T)
        rate = (N + T) / (N * T)
        with np.errstate(divide="ignore"):
            base = np.log(np.maximum(left, 0.0))
        table = pd.DataFrame(
            {
                "ICp1": base + r * rate * np.log(1.0 / rate),
                "ICp2": base + r * rate * np.log(low),
                "ICp3": base + r * np.log(low) / low,
            },
            index=pd.RangeIndex(top + 1, name="n_factors"),
        )
        r_used = int(table[criterion].idxmin()) if n_factors is None else int(n_factors)
        return w, v, table, r_used

    w, v, table, r_used = pass_(X)
    if r_used == 0:
        raise MethodIncompatibility(
            f"sp.{who}: {criterion} chooses no factor.",
            recovery_hint="Set n_factors= to extract them anyway.",
            diagnostics={"criteria": table.round(6).to_dict()},
        )
    F = v[:, :r_used] * np.sqrt(T)
    L = X.T @ F / T
    if refine:
        sd = np.sqrt(np.mean((X - F @ L.T) ** 2, axis=0))
        if sd.min() <= 1e-10 * sd.max():
            raise MethodIncompatibility(
                f"sp.{who}: a series is fitted exactly by the factors, so it "
                "cannot be weighted by its residual variance.",
                recovery_hint="Use refine=False or fewer factors.",
            )
        w, v, table, _ = pass_(X / sd)
        F = v[:, :r_used] * np.sqrt(T)
        L = X.T @ F / T
    L, F = _fix_signs(L, F)
    share = w / w.sum()
    return AsymptoticPCAResult(
        factors=_table(F, index),
        loadings=_table(L, names),
        eigenvalues=w,
        explained=pd.Series(share, index=[f"factor{j + 1}" for j in range(T)]),
        criteria=table,
        n_factors=r_used,
        residual_variance=pd.Series(np.mean((X - F @ L.T) ** 2, axis=0), index=names),
        demean=demean,
    )


@dataclass
class ConstrainedFactorResult(ResultProtocolMixin):
    """Fit of :func:`statspai.constrained_factor`.

    Attributes
    ----------
    omega : pandas.DataFrame
        ``m x r``: the loadings are ``H omega``.
    loadings : pandas.DataFrame
        ``N x r``, for the standardised series.
    factors : pandas.DataFrame
        ``T x r``, uncorrelated with unit variance (divisor ``T``).
    noise_cov : pandas.DataFrame
        Covariance of the standardised series less ``H omega omega' H'``.
    eigenvalues : numpy.ndarray
        Of the covariance of ``X H (H'H)^{-1/2}``.
    explained : float
        Share of the total variation explained by the constrained factors.
    explained_unconstrained : float
        Share explained by ``r`` unconstrained principal components.

    Examples
    --------
    >>> import numpy as np, statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> H = np.repeat(np.eye(2), 3, axis=0)
    >>> x = rng.normal(size=(300, 2)) @ H.T + 0.5 * rng.normal(size=(300, 6))
    >>> sp.constrained_factor(x, H, n_factors=2).loadings.shape
    (6, 2)
    """

    omega: pd.DataFrame
    loadings: pd.DataFrame
    factors: pd.DataFrame = field(repr=False)
    noise_cov: pd.DataFrame = field(repr=False)
    eigenvalues: np.ndarray
    explained: float
    explained_unconstrained: float
    n_obs: int

    _citation_keys: ClassVar[Tuple[str, ...]] = ("tsai2010constrained",)

    def summary(self) -> str:
        return "\n".join(
            [
                f"Constrained factor model: {self.omega.shape[1]} factor(s), "
                f"{self.omega.shape[0]} constraint columns, T = {self.n_obs}",
                f"Variation explained: {self.explained:.4f} (unconstrained "
                f"principal components: {self.explained_unconstrained:.4f})",
                "Omega",
                self.omega.to_string(float_format=lambda v: f"{v:.4f}"),
                "Loadings H Omega",
                self.loadings.to_string(float_format=lambda v: f"{v:.4f}"),
            ]
        )


def constrained_factor(
    data: Any,
    constraints: Any,
    n_factors: int = 1,
    variables: Optional[Sequence[str]] = None,
    *,
    standardize: bool = True,
) -> ConstrainedFactorResult:
    """Factor model whose loadings are combinations of known columns, by
    least squares (Tsai and Tsay; R ``MTS::hfactor``).

    ``x_t = H omega f_t + e_t``. The columns of ``H`` encode what is known
    about the series, for example dummies for the sector of each stock or
    the level and slope of a yield curve. The model has ``m r`` loadings
    instead of ``N r``.

    Parameters
    ----------
    data : DataFrame or array
        ``T x N`` panel.
    constraints : array or DataFrame
        ``H``, ``N x m`` of full column rank; row ``i`` belongs to series
        ``i``. A DataFrame must have the series names as its index.
    n_factors : int, default 1
        ``r``, at most ``m``.
    variables : sequence of str, optional
    standardize : bool, default True
        Divide each demeaned series by its standard deviation.

    Returns
    -------
    ConstrainedFactorResult

    Notes
    -----
    The factors are the principal components of ``X H (H'H)^{-1/2}``. They
    minimise the residual sum of squares given the constraint. Compare
    ``explained`` with ``explained_unconstrained``: a small loss supports
    ``H``. ``MTS::hfactor`` scales the factors by the divisor ``T - 1`` and
    the loadings by ``T``, so its ``Omega`` is ``(T - 1) / T`` times the one
    here.

    Examples
    --------
    >>> import numpy as np, statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> H = np.repeat(np.eye(2), 3, axis=0)
    >>> x = rng.normal(size=(300, 2)) @ H.T + 0.5 * rng.normal(size=(300, 6))
    >>> fit = sp.constrained_factor(x, H, n_factors=2)
    >>> bool(fit.explained_unconstrained - fit.explained < 0.01)
    True

    References
    ----------
    [@tsai2010constrained], [@tsay2014multivariate]
    """
    who = "constrained_factor"
    X, names, index = _panel(data, variables, who)
    T, N = X.shape
    if isinstance(constraints, pd.DataFrame):
        absent = [v for v in names if v not in constraints.index]
        if absent:
            raise MethodIncompatibility(
                f"sp.{who}: constraints has no row for {absent[:5]}.",
                recovery_hint="Index it by the names of the series.",
            )
        labels = [str(c) for c in constraints.columns]
        H = constraints.loc[names].to_numpy(dtype=float)
    else:
        H = np.asarray(constraints, dtype=float)
        H = H[:, None] if H.ndim == 1 else H
        labels = [f"h{j + 1}" for j in range(H.shape[1])]
    m = H.shape[1]
    if H.shape[0] != N or m > N or _matrix_rank(H) < m:
        raise MethodIncompatibility(
            f"sp.{who}: constraints must be {N} x m of full column rank, got "
            f"shape {H.shape} and rank {_matrix_rank(H)}.",
            recovery_hint="One row per series; drop redundant columns.",
        )
    r = int(n_factors)
    if isinstance(n_factors, bool) or r != n_factors or not 1 <= r <= m:
        raise MethodIncompatibility(
            f"sp.{who}: n_factors must be from 1 to {m}, got {n_factors!r}.",
            recovery_hint="Add constraint columns to allow more factors.",
        )
    if T <= N:
        raise DataInsufficient(
            f"sp.{who}: {T} periods for {N} series; the noise covariance "
            "needs T > N.",
            recovery_hint="Use sp.asymptotic_pca for short wide panels.",
        )
    X = X - X.mean(axis=0)
    if standardize:
        sd = np.sqrt(np.mean(X**2, axis=0))
        if sd.min() <= 1e-12 * max(sd.max(), 1.0):
            raise MethodIncompatibility(
                f"sp.{who}: series {names[int(sd.argmin())]!r} is constant.",
                recovery_hint="Drop it.",
            )
        X = X / sd
    HtH = H.T @ H
    w, v = np.linalg.eigh(HtH)
    root = v @ np.diag(1.0 / np.sqrt(w)) @ v.T
    YH = X @ H @ root
    d, vec = np.linalg.eigh(YH.T @ YH / T)
    d, vec = d[::-1], vec[:, ::-1]
    F = YH @ vec[:, :r] / np.sqrt(d[:r])
    omega = np.linalg.solve(HtH, H.T @ X.T @ F) / T
    load, F = _fix_signs(H @ omega, F)
    omega = np.linalg.solve(HtH, H.T @ load)
    S = X.T @ X / T
    total = float(np.trace(S))
    pca = np.linalg.eigvalsh(S)[::-1]
    return ConstrainedFactorResult(
        omega=_table(omega, labels),
        loadings=_table(load, names),
        factors=_table(F, index),
        noise_cov=pd.DataFrame(S - load @ load.T, index=names, columns=names),
        eigenvalues=d,
        explained=float(np.sum(load**2)) / total,
        explained_unconstrained=float(pca[:r].sum()) / total,
        n_obs=T,
    )
