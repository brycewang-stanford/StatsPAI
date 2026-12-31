"""Order identification for vector ARMA models: extended cross-correlation
matrices, Kronecker indices and scalar component models."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..core._linalg import lstsq as _lstsq
from ..exceptions import AssumptionWarning, DataInsufficient, MethodIncompatibility
from .mts_tests import _acf

__all__ = [
    "eccm",
    "ECCMResult",
    "kronecker_index",
    "KroneckerResult",
    "scm_order",
    "SCMResult",
]


def _series(
    data: Any, variables: Optional[Sequence[str]], who: str
) -> Tuple[np.ndarray, List[str]]:
    from .varma import _prepare

    try:
        values, names, _ = _prepare(data, variables, "raise")
    except (MethodIncompatibility, DataInsufficient) as err:
        raise type(err)(
            str(err).split("\n")[0].replace("sp.varma", f"sp.{who}"),
            recovery_hint=err.recovery_hint,
        ) from err
    return values, names


def _int(value: Any, name: str, who: str, low: int) -> int:
    if isinstance(value, bool) or int(value) != value or value < low:
        raise MethodIncompatibility(
            f"sp.{who}: {name} must be an integer of at least {low}, got {value!r}.",
            recovery_hint=f"e.g. {name}={max(low, 3)}.",
        )
    return int(value)


def _level(alpha: float, who: str) -> float:
    if not 0.0 < float(alpha) < 1.0:
        raise MethodIncompatibility(
            f"sp.{who}: alpha must be in (0, 1), got {alpha!r}.",
            recovery_hint="alpha=0.05.",
        )
    return float(alpha)


# ------------------------------------------------- extended cross correlations
@dataclass
class ECCMResult(ResultProtocolMixin):
    """Two-way table of :func:`statspai.eccm`.

    Attributes
    ----------
    pvalues : pandas.DataFrame
        p-values, autoregressive order in the rows and moving-average order
        in the columns.
    order : tuple of int
        ``(p, q)`` with the smallest ``p + q`` (then the smallest ``p``)
        whose p-value exceeds ``alpha``; ``None`` if there is none.
    correlations : dict
        ``{(p, q): matrix}``, the lag-``(q + 1)`` cross-correlation matrix
        of the series with its estimated AR(p) part removed.

    Examples
    --------
    >>> import numpy as np, statspai as sp
    >>> e = np.random.default_rng(0).normal(size=(401, 2))
    >>> sp.eccm(e[1:] + 0.6 * e[:-1], max_ar=2, max_ma=3).order
    (0, 1)
    """

    pvalues: pd.DataFrame
    order: Optional[Tuple[int, int]]
    correlations: Dict[Tuple[int, int], np.ndarray] = field(repr=False)
    ar_coefs: Dict[Tuple[int, int], np.ndarray] = field(repr=False)
    test: str = "tail"
    alpha: float = 0.05
    n_obs: int = 0

    _citation_keys: ClassVar[Tuple[str, ...]] = ("tsay2014multivariate",)

    def summary(self) -> str:
        what = (
            "lags q + 1 and beyond jointly zero"
            if self.test == "tail"
            else "lag q + 1 alone zero"
        )
        return "\n".join(
            [
                f"Extended cross-correlation matrices, p-values ({what})",
                "Rows: AR order.  Columns: MA order.",
                self.pvalues.to_string(float_format=lambda v: f"{v:.4f}"),
                f"Smallest order above {self.alpha}: {self.order}",
            ]
        )


def _tail_pvalues(x: np.ndarray, lags: int) -> Tuple[np.ndarray, np.ndarray]:
    """p-values that the cross-correlations at lags ``j, ..., lags`` vanish,
    ``j = 1 .. lags``, and the cross-correlation matrices."""
    T, k = x.shape
    d = x - x.mean(axis=0)
    g0 = d.T @ d / (T - 1)
    inv = np.linalg.inv(g0)
    sd = np.sqrt(np.diag(g0))
    terms = np.empty(lags)
    rho = np.empty((lags, k, k))
    for lag in range(1, lags + 1):
        g = d[lag:].T @ d[:-lag] / (T - 1)
        rho[lag - 1] = g / np.outer(sd, sd)
        terms[lag - 1] = T * T * np.trace(g.T @ inv @ g @ inv) / (T - lag)
    tail = np.cumsum(terms[::-1])[::-1]
    df = k * k * np.arange(lags, 0, -1)
    return np.asarray(stats.chi2.sf(tail, df)), rho


def _single_pvalues(x: np.ndarray, lags: int) -> Tuple[np.ndarray, np.ndarray]:
    """The same for each lag on its own."""
    T, k = x.shape
    d = x - x.mean(axis=0)
    g0 = d.T @ d / (T - 1)
    inv = np.linalg.inv(g0)
    sd = np.sqrt(np.diag(g0))
    out = np.empty(lags)
    rho = np.empty((lags, k, k))
    for lag in range(1, lags + 1):
        g = d[lag:].T @ d[:-lag] / T
        rho[lag - 1] = g / np.outer(sd, sd)
        out[lag - 1] = T * T / (T - lag) * np.trace(g.T @ inv @ g @ inv)
    return np.asarray(stats.chi2.sf(out, k * k)), rho


def eccm(
    data: Any,
    variables: Optional[Sequence[str]] = None,
    *,
    max_ar: int = 5,
    max_ma: int = 6,
    demean: bool = True,
    test: str = "tail",
    alpha: float = 0.05,
) -> ECCMResult:
    """Extended cross-correlation matrices of Tiao and Tsay: a two-way table
    that shows the orders of a vector ARMA model (R ``MTS::Eccm``).

    For every autoregressive order ``p`` the AR coefficients are estimated
    consistently whatever the moving-average order, by iterated regressions
    that add lagged residuals. The series with that AR part removed is then
    a moving average if ``p`` is large enough, and its cross-correlations
    vanish beyond its order. The table of p-values shows a triangle of large
    values whose corner is ``(p, q)``.

    Parameters
    ----------
    data : DataFrame or array
        The series in time order, differenced if needed.
    variables : sequence of str, optional
    max_ar, max_ma : int, default 5 and 6
        Largest orders in the table.
    demean : bool, default True
        Subtract the sample means first; the regressions have no constant.
        ``MTS::Eccm`` does not unless ``include.mean=TRUE``.
    test : {'tail', 'single'}, default 'tail'
        ``'tail'``: the cross-correlations at lags ``q + 1, ..., max_ma +
        1`` are jointly zero (``rev=TRUE``). ``'single'``: the one at lag
        ``q + 1`` (``rev=FALSE``).
    alpha : float, default 0.05
        Level used for ``order``.

    Returns
    -------
    ECCMResult

    Notes
    -----
    The p-values are guides, not a formal test: the AR part is estimated,
    and the statistic of ``'single'`` ignores the moving average below lag
    ``q + 1``. Compare the candidates by :func:`statspai.varma`.

    Examples
    --------
    >>> import numpy as np, statspai as sp
    >>> e = np.random.default_rng(0).normal(size=(401, 2))
    >>> table = sp.eccm(e[1:] + 0.6 * e[:-1], max_ar=2, max_ma=3)
    >>> table.pvalues.shape
    (3, 4)
    >>> bool(table.pvalues.loc[0, 0] < 0.01 < table.pvalues.loc[0, 1])
    True

    References
    ----------
    [@tsay2014multivariate]
    """
    z, names = _series(data, variables, "eccm")
    P, Q = _int(max_ar, "max_ar", "eccm", 0), _int(max_ma, "max_ma", "eccm", 0)
    alpha = _level(alpha, "eccm")
    if test not in ("tail", "single"):
        raise MethodIncompatibility(
            f"sp.eccm: test must be 'tail' or 'single', got {test!r}.",
            recovery_hint="Use the default 'tail'.",
        )
    T, k = z.shape
    if T - P - 2 * Q - 2 <= k * (P + Q + 1):
        raise DataInsufficient(
            f"sp.eccm: {T} observations are too few for max_ar={P} and "
            f"max_ma={Q} with {k} series.",
            recovery_hint="Lower max_ar or max_ma.",
        )
    if demean:
        z = z - z.mean(axis=0)
    law = _tail_pvalues if test == "tail" else _single_pvalues
    H = Q + 1
    table = np.empty((P + 1, Q + 1))
    corr: Dict[Tuple[int, int], np.ndarray] = {}
    coefs: Dict[Tuple[int, int], np.ndarray] = {}
    pv, rho = law(z, H)
    table[0] = pv
    for q in range(Q + 1):
        corr[(0, q)] = rho[q]
    for p in range(1, P + 1):
        lags = np.hstack([z[p - j : T - j] for j in range(1, p + 1)])
        y = z[p:]
        b = _lstsq(lags, y, rcond=None)[0]
        e = y - lags @ b
        coefs[(p, 0)] = b.T
        # test='single' looks at lag q + 1 and needs no more
        pv, rho = law(e, H if test == "tail" else 1)
        table[p, 0], corr[(p, 0)] = pv[0], rho[0]
        extra = np.empty((e.shape[0], 0))
        for q in range(1, Q + 1):
            # residuals of the last step one period back, older ones one more
            extra = np.hstack([extra[:-1], e[:-1]])
            y, lags = y[1:], lags[1:]
            X = np.hstack([lags, extra])
            b = _lstsq(X, y, rcond=None)[0]
            w = y - lags @ b[: k * p]
            e = y - X @ b
            coefs[(p, q)] = b[: k * p].T
            pv, rho = law(w, H if test == "tail" else q + 1)
            table[p, q], corr[(p, q)] = pv[q], rho[q]
    ok = [
        (p + q, p, q) for p in range(P + 1) for q in range(Q + 1) if table[p, q] > alpha
    ]
    best = min(ok) if ok else None
    return ECCMResult(
        pvalues=pd.DataFrame(
            table,
            index=pd.RangeIndex(P + 1, name="p"),
            columns=pd.RangeIndex(Q + 1, name="q"),
        ),
        order=(best[1], best[2]) if best else None,
        correlations=corr,
        ar_coefs=coefs,
        test=test,
        alpha=alpha,
        n_obs=T,
    )


# ------------------------------------------------------ canonical correlations
def _cancor(
    x: np.ndarray, y: np.ndarray, who: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Canonical correlations (decreasing) and the weights of both sides."""
    xc, yc = x - x.mean(axis=0), y - y.mean(axis=0)
    qx, rx = np.linalg.qr(xc)
    qy, ry = np.linalg.qr(yc)
    for r in (rx, ry):
        d = np.abs(np.diag(r))
        if d.min() <= 1e-10 * d.max():
            raise MethodIncompatibility(
                f"sp.{who}: the lagged series are linearly dependent.",
                recovery_hint="Drop a redundant series.",
            )
    u, s, vt = np.linalg.svd(qx.T @ qy, full_matrices=False)
    return (
        np.clip(s, 0.0, 1.0 - 1e-15),
        np.linalg.solve(rx, u),
        np.linalg.solve(ry, vt.T),
    )


def _ma_inflation(x: np.ndarray, y: np.ndarray, lags: int) -> float:
    """``1 + 2 sum_{v<=lags} rho_x(v) rho_y(v)``: the variance of a zero
    canonical correlation between two moving averages."""
    if lags < 1:
        return 1.0
    return float(1.0 + 2.0 * np.sum(_acf(x, lags) * _acf(y, lags)))


@dataclass
class KroneckerResult(ResultProtocolMixin):
    """Kronecker indices found by :func:`statspai.kronecker_index`.

    Attributes
    ----------
    index : list of int
        One index per series; pass it as ``sp.varma(..., kronecker=)``.
    tests : pandas.DataFrame
        One row per canonical-correlation test: ``h``, ``variable``,
        ``canonical_r2`` (the smallest squared correlation), ``inflation``,
        ``statistic``, ``df`` and ``pvalue``.

    Examples
    --------
    >>> import numpy as np, statspai as sp
    >>> e = np.random.default_rng(0).normal(size=(401, 2))
    >>> y = e[1:] + e[:-1] @ np.array([[0.7, 0.0], [0.5, 0.0]])
    >>> sp.kronecker_index(y, lags=3).index
    [1, 0]
    """

    index: List[int]
    tests: pd.DataFrame
    variables: List[str]
    lags: int
    alpha: float
    n_obs: int

    _citation_keys: ClassVar[Tuple[str, ...]] = ("tsay2014multivariate",)

    def summary(self) -> str:
        pairs = ", ".join(f"{v}: {i}" for v, i in zip(self.variables, self.index))
        return "\n".join(
            [
                f"Kronecker indices at level {self.alpha}: {pairs}",
                f"Past vector: {self.lags} lags.  N obs: {self.n_obs}",
                self.tests.to_string(float_format=lambda v: f"{v:.4f}"),
            ]
        )


def kronecker_index(
    data: Any,
    variables: Optional[Sequence[str]] = None,
    *,
    lags: Optional[int] = None,
    alpha: float = 0.05,
) -> KroneckerResult:
    """Kronecker indices of a vector time series by canonical correlation
    analysis between the future and the past (R ``MTS::Kronid``).

    The index of component ``i`` is the smallest ``h`` for which ``z_{i,t+h}``
    adds nothing that the past predicts to the components already in the
    future vector. The indices determine the echelon form, a VARMA model
    without redundant coefficients: ``sp.varma(data, kronecker=index)``.

    Parameters
    ----------
    data : DataFrame or array
        Stationary series in time order.
    variables : sequence of str, optional
        Their order matters for which component an index belongs to.
    lags : int, optional
        Lags in the past vector; default ``floor(ln T) + 1``. ``MTS`` uses 5.
        Tsay suggests the order of a VAR chosen by an information criterion.
    alpha : float, default 0.05
        Level of each test that the smallest canonical correlation is zero.

    Returns
    -------
    KroneckerResult

    Raises
    ------
    DataInsufficient
        When the series is too short for the past vector, or the search runs
        out of lags without finding every index.

    Notes
    -----
    The statistic is ``-(n - 1 - (d_p + d_f - 1) / 2) ln(1 - r^2 / s)`` with
    ``r`` the smallest canonical correlation, ``s`` its variance inflation
    under a moving average of order ``h`` (1 at ``h = 0``), and ``d_p - d_f +
    1`` degrees of freedom, ``d_p`` and ``d_f`` being the dimensions of the
    past and the future vector. The tests are sequential, so the overall
    level is not ``alpha``.

    Examples
    --------
    >>> import numpy as np, statspai as sp
    >>> e = np.random.default_rng(0).normal(size=(401, 2))
    >>> y = e[1:] + e[:-1] @ np.array([[0.7, 0.0], [0.5, 0.0]])
    >>> sp.kronecker_index(y, lags=3).index
    [1, 0]

    References
    ----------
    [@tsay2014multivariate]
    """
    z, names = _series(data, variables, "kronecker_index")
    T, k = z.shape
    L = (
        int(np.floor(np.log(T))) + 1
        if lags is None
        else _int(lags, "lags", "kronecker_index", 1)
    )
    alpha = _level(alpha, "kronecker_index")
    if T - 2 * L <= k * L + k + 10:
        raise DataInsufficient(
            f"sp.kronecker_index: {T} observations are too few for {L} lags "
            f"of {k} series.",
            recovery_hint="Lower lags=.",
        )
    past = np.hstack([z[L - j : T - j] for j in range(1, L + 1)])
    index = [-1] * k
    future: List[Tuple[int, int]] = []  # (h, component) kept in the future
    rows = []
    h = 0
    while min(index) < 0:
        n = T - L - h
        if len(future) + k + 1 >= k * L or n <= k * L + 10:
            raise DataInsufficient(
                f"sp.kronecker_index: no index found for "
                f"{[names[i] for i in range(k) if index[i] < 0]} up to h={h}.",
                recovery_hint="Raise lags= (the past vector must be longer "
                "than the future one), or difference the series: a unit root "
                "keeps the correlations away from zero.",
            )
        for i in range(k):
            if index[i] >= 0:
                continue
            F = np.column_stack([z[L + g : L + g + n, j] for g, j in future + [(h, i)]])
            X = past[:n]
            r, wx, wf = _cancor(X, F, "kronecker_index")
            d_f, d_p = F.shape[1], X.shape[1]
            infl = _ma_inflation(F @ wf[:, -1], X @ wx[:, -1], h)
            r2 = float(r[-1] ** 2)
            df = d_p - d_f + 1
            stat = -(T - 1 - 0.5 * (d_p + d_f - 1)) * np.log(
                max(1.0 - r2 / infl, 1e-300)
            )
            pv = float(stats.chi2.sf(stat, df))
            rows.append((h, names[i], r2, infl, float(stat), df, pv))
            if pv > alpha:
                index[i] = h
            else:
                future.append((h, i))
        h += 1
    return KroneckerResult(
        index=index,
        tests=pd.DataFrame(
            rows,
            columns=[
                "h",
                "variable",
                "canonical_r2",
                "inflation",
                "statistic",
                "df",
                "pvalue",
            ],
        ),
        variables=names,
        lags=L,
        alpha=alpha,
        n_obs=T,
    )


# ---------------------------------------------------- scalar component models
@dataclass
class SCMResult(ResultProtocolMixin):
    """Scalar components found by :func:`statspai.scm_order`.

    Attributes
    ----------
    orders : list of (int, int)
        Orders ``(p_i, q_i)``, for ``sp.varma(..., scm=)``.
    transformation : pandas.DataFrame
        Row ``i``: the combination of the series that follows component
        ``i``, scaled to unit length over all its coefficients.
    pivots : list of str
        Series to normalise on, for ``sp.varma(..., scm_pivots=)``: the
        assignment with the largest product of weights.
    counts : pandas.DataFrame
        Number of zero canonical correlations for each ``(p, q)``.
    increments : pandas.DataFrame
        Diagonal differences of ``counts`` (at most ``K``); ``K`` appears
        from the overall order on.
    tests : pandas.DataFrame
        The sequential tests behind ``counts``.

    Examples
    --------
    >>> import numpy as np, statspai as sp
    >>> e = np.random.default_rng(0).normal(size=(501, 2))
    >>> y = e[1:] + e[:-1] @ np.array([[0.8, 0.0], [0.0, 0.0]])
    >>> sp.scm_order(y, max_ar=1, max_ma=1).orders
    [(0, 0), (0, 1)]
    """

    orders: List[Tuple[int, int]]
    transformation: pd.DataFrame
    pivots: List[str]
    counts: pd.DataFrame
    increments: pd.DataFrame
    tests: pd.DataFrame = field(repr=False)
    alpha: float = 0.05
    n_obs: int = 0
    complete: bool = True

    _citation_keys: ClassVar[Tuple[str, ...]] = ("tiao1989model",)

    def summary(self) -> str:
        return "\n".join(
            [
                "Scalar component models",
                f"Orders (p, q): {self.orders}"
                + ("" if self.complete else "  (incomplete)"),
                "Transformation (rows are components)",
                self.transformation.to_string(float_format=lambda v: f"{v:.3f}"),
                "Number of zero canonical correlations (rows p, columns q)",
                self.counts.to_string(),
                "Diagonal differences",
                self.increments.to_string(),
            ]
        )


def _scm_cell(
    z: np.ndarray, m: int, j: int, h: int, alpha: float
) -> Tuple[int, np.ndarray, List[Tuple[Any, ...]]]:
    """Zero canonical correlations between ``(z_t, ..., z_{t-m})`` and the
    ``m + h + 1`` values that end at ``t - j - 1``: count, weight vectors
    (the least correlated first) and the tests."""
    T, k = z.shape
    t0 = m + j + h + 1
    Y = np.hstack([z[t0 - i : T - i] for i in range(m + 1)])
    P = np.hstack([z[t0 - j - 1 - i : T - j - 1 - i] for i in range(m + h + 1)])
    r, wy, wp = _cancor(Y, P, "scm_order")
    r2 = r**2
    d = Y.shape[1]
    infl = np.ones(d)
    cut = stats.norm.ppf(1.0 - alpha / 2.0) ** 2 / T
    for c in range(d):
        if r2[c] <= cut:
            infl[c] = _ma_inflation(Y @ wy[:, c], P @ wp[:, c], j)
    stat, count = 0.0, 0
    rows = []
    for s in range(1, min(d, (j + 1) * k) + 1):
        ratio = r2[d - s] / infl[d - s]
        if ratio >= 1.0:
            ratio = 0.999
        stat -= (T - m - j) * np.log(1.0 - ratio)
        df = s * (s + h * k)
        pv = float(stats.chi2.sf(stat, df))
        rows.append((m, j, s, float(r2[d - s]), float(infl[d - s]), stat, df, pv))
        count += pv >= alpha
    W = wy[:, ::-1][:, :count]
    return count, W / np.linalg.norm(W, axis=0), rows


def _explained(found: List[Tuple[int, int, np.ndarray]], m: int, j: int, k: int) -> Any:
    """Weight vectors at order ``(m, j)`` that follow from the components
    already found: each one and its lags."""
    out = []
    for mi, ji, w in found:
        for shift in range(min(m - mi, j - ji) + 1):
            v = np.zeros((m + 1) * k)
            v[shift * k : shift * k + w.size] = w
            out.append(v)
    return np.array(out).T if out else np.empty(((m + 1) * k, 0))


def scm_order(
    data: Any,
    variables: Optional[Sequence[str]] = None,
    *,
    max_ar: int = 3,
    max_ma: int = 3,
    h: int = 0,
    alpha: float = 0.05,
) -> SCMResult:
    """Scalar component models of a vector time series (Tiao and Tsay):
    orders and transformation (R ``MTS::SCMid`` and ``MTS::SCMid2``).

    A combination ``v' z_t`` is a scalar component of order ``(p, q)`` when,
    after a linear function of ``p`` lags of ``z`` is removed, it is
    uncorrelated with everything up to ``t - q - 1``. Such combinations show
    up as zero canonical correlations between ``(z_t, ..., z_{t-m})`` and
    ``(z_{t-j-1}, ..., z_{t-j-1-m-h})``. ``K`` independent components of low
    order give a parsimonious VARMA: ``sp.varma(data, scm=orders,
    scm_pivots=pivots)``.

    Parameters
    ----------
    data : DataFrame or array
        Stationary series in time order.
    variables : sequence of str, optional
    max_ar, max_ma : int, default 3
        Largest ``p`` and ``q`` searched.
    h : int, default 0
        Extra lags in the past vector.
    alpha : float, default 0.05
        Level of the tests.

    Returns
    -------
    SCMResult

    Notes
    -----
    The search visits ``(p, q)`` by increasing ``p + q`` and, at equal
    sums, decreasing ``p``. At each order the components that follow from
    those already found are removed, by the principal angles between the two
    sets of weight vectors. ``MTS::SCMid2`` removes them by a canonical
    correlation that centres the weight vectors, so the transformation can
    differ slightly once a first component has been found. A component is
    kept only if its contemporaneous weights are linearly independent of the
    earlier ones.

    Examples
    --------
    >>> import numpy as np, statspai as sp
    >>> e = np.random.default_rng(0).normal(size=(501, 2))
    >>> y = e[1:] + e[:-1] @ np.array([[0.8, 0.0], [0.0, 0.0]])
    >>> found = sp.scm_order(y, max_ar=1, max_ma=1)
    >>> found.orders
    [(0, 0), (0, 1)]
    >>> found.counts.to_numpy().tolist()
    [[1, 2], [1, 3]]

    References
    ----------
    [@tiao1989model], [@tsay2014multivariate]
    """
    z, names = _series(data, variables, "scm_order")
    P = _int(max_ar, "max_ar", "scm_order", 0)
    Q = _int(max_ma, "max_ma", "scm_order", 0)
    h = _int(h, "h", "scm_order", 0)
    alpha = _level(alpha, "scm_order")
    T, k = z.shape
    if T - P - Q - h - 1 <= k * (2 * P + h + 2) + 10:
        raise DataInsufficient(
            f"sp.scm_order: {T} observations are too few for max_ar={P} with "
            f"{k} series.",
            recovery_hint="Lower max_ar or max_ma.",
        )
    counts = np.zeros((P + 1, Q + 1), dtype=int)
    cells = {}
    rows: List[Tuple[Any, ...]] = []
    for m in range(P + 1):
        for j in range(Q + 1):
            counts[m, j], cells[(m, j)], tests = _scm_cell(z, m, j, h, alpha)
            rows += tests
    diag = counts.copy()
    for m in range(1, P + 1):
        for j in range(1, Q + 1):
            diag[m, j] = min(counts[m, j] - counts[m - 1, j - 1], k)

    found: List[Tuple[int, int, np.ndarray]] = []
    for total in range(P + Q + 1):
        for m in range(total, -1, -1):
            j = total - m
            if m > P or j > Q or len(found) == k:
                continue
            W = cells[(m, j)]
            old = _explained(found, m, j, k)
            new = W.shape[1] - old.shape[1]
            if new <= 0:
                continue
            if old.shape[1]:
                # directions of span(W) at the largest angle to span(old)
                Qw = np.linalg.qr(W)[0]
                Qo = np.linalg.qr(old)[0]
                _, _, vt = np.linalg.svd(Qo.T @ Qw)
                W = Qw @ vt[::-1].T[:, :new]
            for c in range(new):
                if len(found) == k:
                    break
                top = np.array([w[:k] for _, _, w in found] + [W[:k, c]])
                top = top / np.linalg.norm(top, axis=1, keepdims=True)
                if np.linalg.svd(top, compute_uv=False).min() > 1e-3:
                    found.append((m, j, W[:, c]))
    complete = len(found) == k
    if not complete:
        warnings.warn(
            f"sp.scm_order: {len(found)} of {k} components found up to order "
            f"({P}, {Q}); raise max_ar / max_ma.",
            AssumptionWarning,
            stacklevel=2,
        )
    Tm = np.array([w[:k] for _, _, w in found]).reshape(len(found), k)
    pivots: List[str] = []
    if complete:
        from scipy.optimize import linear_sum_assignment

        scaled = np.abs(Tm) / np.linalg.norm(Tm, axis=1, keepdims=True)
        _, col = linear_sum_assignment(-np.log(np.maximum(scaled, 1e-12)))
        pivots = [names[c] for c in col]
    ar, ma = pd.RangeIndex(P + 1, name="p"), pd.RangeIndex(Q + 1, name="q")
    return SCMResult(
        orders=[(m, j) for m, j, _ in found],
        transformation=pd.DataFrame(
            Tm, index=[f"component {i + 1}" for i in range(len(found))], columns=names
        ),
        pivots=pivots,
        counts=pd.DataFrame(counts, index=ar, columns=ma),
        increments=pd.DataFrame(diag, index=ar, columns=ma),
        tests=pd.DataFrame(
            rows,
            columns=[
                "p",
                "q",
                "zeros",
                "canonical_r2",
                "inflation",
                "statistic",
                "df",
                "pvalue",
            ],
        ),
        alpha=alpha,
        n_obs=T,
        complete=complete,
    )
