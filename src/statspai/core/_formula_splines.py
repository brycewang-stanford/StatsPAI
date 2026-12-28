"""R's ``poly()``, ``ns()``, ``bs()`` and ``scale()`` as patsy stateful transforms.

Both are memorised on the data the model is fitted from: the
orthogonal-polynomial recurrence coefficients of ``poly(x, 3)`` and the
knots of ``ns(x, df=4)`` come from every row on which ``x`` is observed,
before rows missing another variable are dropped (R evaluates the basis in
``model.frame`` before ``na.omit``, and the coefficients agree with R's
``lm`` only this way). ``predict(newdata)`` and ``sp.margins`` evaluate
the same basis on new rows (R's ``predict.poly`` and
``makepredictcall.ns``): the result keeps what the fit memorised (the
recurrence coefficients ``alpha`` / ``norm2``, the knots), see
:meth:`_Poly.fit_state`, so the data it was fitted on need not survive.
Column names follow patsy's convention for a
multi-column term, counted from 0: ``poly(x, 3)[0]`` is R's
``poly(x, 3)1``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from patsy import stateful_transform
from patsy.mgcv_cubic_splines import CC, CR, TE
from patsy.splines import BS

__all__ = ["poly", "ns", "scale", "center", "standardize", "bs", "cr", "cc", "te"]


def _finite(chunks: List[np.ndarray]) -> np.ndarray:
    x = np.concatenate(chunks) if chunks else np.empty(0)
    finite: np.ndarray = x[np.isfinite(x)]
    return finite


def _as_frame(values: np.ndarray, x: Any) -> Any:
    index = getattr(x, "index", None)
    if index is not None:
        return pd.DataFrame(values, index=index)
    return values


def _fitted_attributes(obj: Any, done: bool) -> Dict[str, Any]:
    """``obj``'s attributes, less the estimation rows once the state
    read off them (``done``) has been computed: a result keeps the state,
    not a copy of the data."""
    state = {k: v for k, v in vars(obj).items() if k != "_chunks"}
    if done:
        state.pop("_x_fit", None)
    return state


def _check_int(name: str, value: Any, low: int) -> int:
    from ..exceptions import MethodIncompatibility

    if isinstance(value, bool) or not float(value).is_integer() or value < low:
        raise MethodIncompatibility(
            f"{name} must be an integer of at least {low}; got {value!r}.",
            recovery_hint=f"Pass {name}={low} or more.",
        )
    return int(value)


class _Poly:
    """``poly(x, degree=1, raw=False)``: R's orthogonal polynomials.

    ``raw=False`` gives the columns of R's ``poly(x, degree)``: the
    polynomials of degree 1 ... ``degree`` orthonormal on the estimation
    sample (each column has mean zero and unit length). ``raw=True`` gives
    ``x, x**2, ...``. The fit spans the same space either way.
    """

    def __init__(self) -> None:
        self._chunks: List[np.ndarray] = []
        self._alpha: Optional[np.ndarray] = None
        self._norm2: Optional[np.ndarray] = None
        self._raw = False

    def memorize_chunk(self, x: Any, degree: int = 1, raw: bool = False) -> None:
        self._chunks.append(np.asarray(x, dtype=float).ravel())

    def memorize_finish(self) -> None:
        self._x_fit = _finite(self._chunks)
        self._chunks = []

    def fit_state(self) -> Dict[str, Any]:
        """What :meth:`transform` reads once fitted: ``alpha`` and
        ``norm2`` (R's ``attr(, "coefs")``), without the estimation rows."""
        return _fitted_attributes(self, done=self._alpha is not None or self._raw)

    def _coefficients(self, degree: int) -> None:
        from ..exceptions import DataInsufficient

        x = self._x_fit
        if len(np.unique(x)) <= degree:
            raise DataInsufficient(
                f"poly(): degree {degree} needs more than {degree} distinct "
                f"values of x; the estimation sample has {len(np.unique(x))}.",
                recovery_hint="Lower the degree.",
            )
        # R stats::poly: QR of the centred Vandermonde matrix; Q diag(R)
        # does not depend on the signs the factorisation picks
        xbar = float(np.mean(x))
        xc = x - xbar
        X = np.vander(xc, degree + 1, increasing=True)
        q, r = np.linalg.qr(X)
        Z = q * np.diag(r)
        norm2 = np.sum(Z**2, axis=0)
        alpha = (np.sum(xc[:, None] * Z**2, axis=0) / norm2 + xbar)[:degree]
        self._alpha = alpha
        self._norm2 = np.concatenate([[1.0], norm2])

    def transform(self, x: Any, degree: int = 1, raw: bool = False) -> Any:
        degree = _check_int("poly(): degree", degree, 1)
        xv = np.asarray(x, dtype=float).ravel()
        if raw:
            self._raw = True
            return _as_frame(np.column_stack([xv**j for j in range(1, degree + 1)]), x)
        if self._alpha is None or len(self._alpha) != degree:
            self._coefficients(degree)
        alpha, norm2 = self._alpha, self._norm2
        assert alpha is not None and norm2 is not None
        # R predict.poly: the three-term recurrence of the fitted family
        Z = np.ones((len(xv), degree + 1))
        Z[:, 1] = xv - alpha[0]
        for i in range(1, degree):
            Z[:, i + 1] = (xv - alpha[i]) * Z[:, i] - (norm2[i + 1] / norm2[i]) * Z[
                :, i - 1
            ]
        Z = Z / np.sqrt(norm2[1:])
        return _as_frame(Z[:, 1:], x)


class _NS:
    """``ns(x, df=None, knots=None, intercept=False, lower_bound=None,
    upper_bound=None)``: R's natural cubic spline basis (``splines::ns``).

    Interior knots at the quantiles of ``x`` (``df - 1 - intercept`` of
    them, R's type-7 quantiles) unless ``knots`` are given; boundary knots
    at the range of ``x``. Beyond the boundary the basis is linear.
    """

    def __init__(self) -> None:
        self._chunks: List[np.ndarray] = []
        self._fitted: Optional[tuple] = None

    def memorize_chunk(self, x: Any, *args: Any, **kwargs: Any) -> None:
        self._chunks.append(np.asarray(x, dtype=float).ravel())

    def memorize_finish(self) -> None:
        self._x_fit = _finite(self._chunks)
        self._chunks = []

    def fit_state(self) -> Dict[str, Any]:
        """What :meth:`transform` reads once fitted: the boundary and
        interior knots, without the estimation rows."""
        return _fitted_attributes(self, done=self._fitted is not None)

    def _setup(
        self,
        df: Optional[int],
        knots: Optional[Sequence[float]],
        intercept: bool,
        lower_bound: Optional[float],
        upper_bound: Optional[float],
    ) -> tuple:
        from ..exceptions import MethodIncompatibility

        x = self._x_fit
        lo = float(np.min(x)) if lower_bound is None else float(lower_bound)
        hi = float(np.max(x)) if upper_bound is None else float(upper_bound)
        if knots is None:
            if df is None:
                raise MethodIncompatibility(
                    "ns() needs df= or knots=.",
                    recovery_hint="For example ns(x, df=4).",
                )
            n_inner = _check_int("ns(): df", df, 1) - 1 - int(bool(intercept))
            if n_inner < 0:
                raise MethodIncompatibility(
                    f"ns(): df={df} is too small with intercept={intercept}.",
                    recovery_hint="Raise df.",
                )
            inside = x[(x >= lo) & (x <= hi)]
            probs = np.linspace(0.0, 1.0, n_inner + 2)[1:-1]
            inner = np.quantile(inside, probs) if n_inner else np.empty(0)
        else:
            inner = np.sort(np.asarray(knots, dtype=float))
        return lo, hi, inner, bool(intercept)

    def transform(
        self,
        x: Any,
        df: Optional[int] = None,
        knots: Optional[Sequence[float]] = None,
        intercept: bool = False,
        lower_bound: Optional[float] = None,
        upper_bound: Optional[float] = None,
    ) -> Any:
        from scipy.interpolate import BSpline

        if self._fitted is None:
            self._fitted = self._setup(df, knots, intercept, lower_bound, upper_bound)
        lo, hi, inner, icpt = self._fitted
        t = np.concatenate([[lo] * 4, inner, [hi] * 4])
        nb = len(t) - 4
        spl = BSpline(t, np.eye(nb), 3, extrapolate=True)
        d1 = spl.derivative(1)
        xv = np.asarray(x, dtype=float).ravel()
        basis: np.ndarray = np.full((len(xv), nb), np.nan)
        ok = np.isfinite(xv)
        mid = ok & (xv >= lo) & (xv <= hi)
        basis[mid] = spl(xv[mid])
        for side, pivot in ((ok & (xv < lo), lo), (ok & (xv > hi), hi)):
            if side.any():
                # R: linear continuation from the boundary knot
                basis[side] = spl(pivot)[None, :] + np.outer(
                    xv[side] - pivot, d1(pivot)
                )
        const = spl.derivative(2)(np.array([lo, hi]))
        if not icpt:
            basis = basis[:, 1:]
            const = const[:, 1:]
        q, _ = np.linalg.qr(const.T, mode="complete")
        return _as_frame(basis @ q[:, 2:], x)


class _Scale:
    """``scale(x, center=True, rescale=True, ddof=1)``: R's ``scale``.

    The mean and the standard deviation (divisor ``n - 1``) of the rows on
    which ``x`` is observed. patsy's own ``scale`` divides by ``n`` and
    returns nothing but missing values once ``x`` has one.
    """

    _rescale = True

    def __init__(self) -> None:
        self._chunks: List[np.ndarray] = []
        self._mean: Optional[float] = None
        self._sum2 = float("nan")
        self._n = 0

    def memorize_chunk(self, x: Any, *args: Any, **kwargs: Any) -> None:
        self._chunks.append(np.asarray(x, dtype=float).ravel())

    def memorize_finish(self) -> None:
        x = _finite(self._chunks)
        self._chunks = []
        self._n = len(x)
        self._mean = float(np.mean(x)) if len(x) else float("nan")
        self._sum2 = float(np.sum((x - self._mean) ** 2))

    def fit_state(self) -> Dict[str, Any]:
        """The mean, the sum of squares about it and the number of rows."""
        return _fitted_attributes(self, done=True)

    def transform(
        self, x: Any, center: bool = True, rescale: bool = True, ddof: int = 1
    ) -> Any:
        if not center and rescale:
            from ..exceptions import MethodIncompatibility

            raise MethodIncompatibility(
                "scale(center=False) divides by the root mean square in R and "
                "by the standard deviation in patsy.",
                recovery_hint="Write I(x / x.std()) or I(x / np.sqrt(...)).",
            )
        out = np.asarray(x, dtype=float)
        if center:
            out = out - self._mean
        if rescale and self._rescale:
            out = out / np.sqrt(self._sum2 / (self._n - ddof))
        index = getattr(x, "index", None)
        if index is None:
            return out
        return pd.Series(out, index=index) if out.ndim == 1 else _as_frame(out, x)


class _Center(_Scale):
    """``center(x)``: ``x`` less the mean of the rows on which it is observed."""

    _rescale = False


class _Standardize(_Scale):
    """patsy's ``standardize(x)``: :class:`_Scale` with the divisor ``n``."""

    def transform(
        self, x: Any, center: bool = True, rescale: bool = True, ddof: int = 0
    ) -> Any:
        return super().transform(x, center=center, rescale=rescale, ddof=ddof)


def _observed(args: Sequence[Any]) -> np.ndarray:
    """Rows on which every argument is observed."""
    ok: Optional[np.ndarray] = None
    for arg in args:
        values = np.asarray(arg, dtype=float)
        here = np.isfinite(values.reshape(len(values), -1)).all(axis=1)
        ok = here if ok is None else ok & here
    return np.ones(0, dtype=bool) if ok is None else ok


class _ObservedRows:
    """A patsy smooth that reads its knots off the observed rows.

    patsy takes the quantiles and the range of ``x`` with the missing values in it,
    so one missing value left no usable knot. R's ``bs`` sets them aside and returns
    a row of ``NA``; the model then drops the row.
    """

    _smooths = 1  # leading arguments that are data (te() takes any number)

    def _data(self, args: Sequence[Any]) -> Sequence[Any]:
        return args if self._smooths < 0 else args[: self._smooths]

    def memorize_chunk(self, *args: Any, **kwargs: Any) -> None:
        data = self._data(args)
        ok = _observed(data)
        if len(ok) and not ok.all():
            data = [np.asarray(a, dtype=float)[ok] for a in data]
        rest = args[len(data) :]
        super().memorize_chunk(*data, *rest, **kwargs)  # type: ignore[misc]

    def transform(self, *args: Any, **kwargs: Any) -> Any:
        data = self._data(args)
        rest = args[len(data) :]
        ok = _observed(data)
        build = super().transform  # type: ignore[misc]
        if ok.all() or not ok.any():
            return build(*data, *rest, **kwargs)
        inside = build(*[np.asarray(a, dtype=float)[ok] for a in data], *rest, **kwargs)
        values = np.asarray(inside, dtype=float)
        out = np.full((len(ok),) + values.shape[1:], np.nan)
        out[ok] = values
        return _as_frame(out, data[0])


class _BS(_ObservedRows, BS):
    """R's ``bs(x, df=, knots=, degree=)``: patsy's basis on the observed rows."""


class _CR(_ObservedRows, CR):
    """patsy's ``cr()`` on the observed rows."""


class _CC(_ObservedRows, CC):
    """patsy's ``cc()`` on the observed rows."""


class _TE(_ObservedRows, TE):
    """patsy's ``te()`` on the rows where every smooth is observed."""

    _smooths = -1


poly = stateful_transform(_Poly)
ns = stateful_transform(_NS)
scale = stateful_transform(_Scale)
center = stateful_transform(_Center)
standardize = stateful_transform(_Standardize)
bs = stateful_transform(_BS)
cr = stateful_transform(_CR)
cc = stateful_transform(_CC)
te = stateful_transform(_TE)
