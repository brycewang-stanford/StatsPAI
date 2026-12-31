"""The heavy parts of scipy, loaded when a computation first needs them.

``import scipy.stats`` takes 0.4 s, more than numpy and pandas together, and
most fits need three numbers from it: a p-value, a critical value and an F
tail. Inside the package, write ::

    from .._deferred import stats          # not: from scipy import stats
    from .._deferred import minimize       # not: from scipy.optimize import ...

``stats.norm``, ``stats.t``, ``stats.chi2``, ``stats.f`` and ``stats.ncx2``
answer the calls that come up in most fits from ``scipy.special``, with the functions
``scipy.stats`` itself evaluates, so the numbers are the same to the last bit
(``tests/test_startup_and_small_fits.py`` holds them against each other). A
call with ``loc=`` / ``scale=``, an unusual argument, and every other name are
passed on to ``scipy.stats``. The other names below only postpone the import.

``scipy.special`` and ``scipy.linalg`` are cheap and always needed; import
them directly.
"""

from __future__ import annotations

import importlib
import math
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

import numpy as np
from scipy import special

__all__ = [
    "stats",
    "norm",
    "t",
    "chi2",
    "f",
    "ncf",
    "rankdata",
    "optimize",
    "minimize",
    "minimize_scalar",
    "linprog",
    "brentq",
    "nnls",
    "integrate",
    "interpolate",
    "BSpline",
    "CubicSpline",
    "sparse",
    "csgraph",
    "issparse",
    "lsqr",
    "splu",
    "connected_components",
    "spatial",
    "cKDTree",
    "cdist",
    "pdist",
    "squareform",
    "signal",
    "ndimage",
    "fft",
]

_ROOT_2PI = math.sqrt(2 * math.pi)
_LOG_ROOT_2PI = math.log(_ROOT_2PI)


def _restore(name: str) -> Any:
    return globals()[name]


class _Deferred:
    """Stands for a module or an object of scipy until an attribute is read."""

    def __init__(self, name: str, module: str, attr: Optional[str] = None) -> None:
        self.__dict__["_where"] = (name, module, attr)

    def _real(self) -> Any:
        _, module, attr = self.__dict__["_where"]
        target = importlib.import_module(module)
        return target if attr is None else getattr(target, attr)

    def __getattr__(self, name: str) -> Any:
        # special names decide protocols (pickle, copy, numpy); they are not
        # a reason to import anything, and are never found here
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return getattr(self._real(), name)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._real()(*args, **kwargs)

    def __reduce__(self) -> Tuple[Any, Tuple[str]]:
        return _restore, (self.__dict__["_where"][0],)

    def __repr__(self) -> str:
        _, module, attr = self.__dict__["_where"]
        return f"<deferred {module}{'.' + attr if attr else ''}>"


def _plain(x: Any) -> Optional[np.ndarray]:
    """``x`` as float64, or None when scipy.stats should look at it."""
    arr = np.asarray(x)
    if arr.dtype != np.float64 and arr.dtype.kind not in "iub":
        return None
    return arr.astype(np.float64, copy=False)


class _Norm(_Deferred):
    """``scipy.stats.norm``."""

    def _one(self, method: str, fn: Any, x: Any, loc: Any, scale: Any) -> Any:
        if loc is None and scale is None:
            z = _plain(x)
            if z is not None:
                return fn(z)
        kwargs: Dict[str, Any] = {}
        if loc is not None:
            kwargs["loc"] = loc
        if scale is not None:
            kwargs["scale"] = scale
        return getattr(self._real(), method)(x, **kwargs)

    def cdf(self, x: Any, loc: Any = None, scale: Any = None) -> Any:
        return self._one("cdf", special.ndtr, x, loc, scale)

    def sf(self, x: Any, loc: Any = None, scale: Any = None) -> Any:
        return self._one("sf", lambda z: special.ndtr(-z), x, loc, scale)

    def ppf(self, q: Any, loc: Any = None, scale: Any = None) -> Any:
        return self._one("ppf", lambda p: special.ndtri(p) + 0.0, q, loc, scale)

    def isf(self, q: Any, loc: Any = None, scale: Any = None) -> Any:
        return self._one("isf", lambda p: -special.ndtri(p) + 0.0, q, loc, scale)

    def pdf(self, x: Any, loc: Any = None, scale: Any = None) -> Any:
        return self._one(
            "pdf", lambda z: np.exp(-(z**2) / 2.0) / _ROOT_2PI, x, loc, scale
        )

    def logpdf(self, x: Any, loc: Any = None, scale: Any = None) -> Any:
        return self._one(
            "logpdf", lambda z: -(z**2) / 2.0 - _LOG_ROOT_2PI, x, loc, scale
        )

    def logcdf(self, x: Any, loc: Any = None, scale: Any = None) -> Any:
        return self._one("logcdf", special.log_ndtr, x, loc, scale)

    def logsf(self, x: Any, loc: Any = None, scale: Any = None) -> Any:
        return self._one("logsf", lambda z: special.log_ndtr(-z), x, loc, scale)


class _Tailed(_Deferred):
    """A distribution with degrees of freedom.

    Answered here: finite statistics, probabilities strictly between 0 and 1,
    and positive degrees of freedom. The edges are left to ``scipy.stats``,
    whose special functions treat them differently from one release to the next.
    """

    def _pass_on(self, method: str, x: Any, df: Tuple[Any, ...], kwargs: Any) -> Any:
        return getattr(self._real(), method)(x, *df, **kwargs)

    def _tail(
        self, method: str, fn: Any, x: Any, df: Tuple[Any, ...], kwargs: Any
    ) -> Any:
        z = None if kwargs else _plain(x)
        nu = [_plain(d) for d in df]
        if z is None or np.isinf(z).any() or not all(map(_positive, nu)):
            return self._pass_on(method, x, df, kwargs)
        return fn(*nu, z)

    def _quantile(
        self, method: str, fn: Any, q: Any, df: Tuple[Any, ...], kwargs: Any
    ) -> Any:
        p = None if kwargs else _plain(q)
        nu = [_plain(d) for d in df]
        if p is None or not np.all((p > 0) & (p < 1)) or not all(map(_positive, nu)):
            return self._pass_on(method, q, df, kwargs)
        return fn(*nu, p) + 0.0


def _positive(df: Optional[np.ndarray]) -> bool:
    return df is not None and bool(np.all((df > 0) & np.isfinite(df)))


#: Whether this scipy's t distribution takes ``df = inf``, the normal limit
#: every z-based p-value in the package asks for.
_T_HAS_LIMIT = not np.isnan(special.stdtr(np.inf, 1.0) + special.stdtrit(np.inf, 0.9))


class _StudentT(_Tailed):
    """``scipy.stats.t``."""

    def sf(self, x: Any, df: Any, **kwargs: Any) -> Any:
        z = None if kwargs else _plain(x)
        if z is not None and _T_HAS_LIMIT and _is_infinite(df):
            return special.stdtr(np.inf, -z)
        return self._tail("sf", lambda nu, v: special.stdtr(nu, -v), x, (df,), kwargs)

    def cdf(self, x: Any, df: Any, **kwargs: Any) -> Any:
        return self._tail("cdf", special.stdtr, x, (df,), kwargs)

    def ppf(self, q: Any, df: Any, **kwargs: Any) -> Any:
        p = None if kwargs else _plain(q)
        if p is not None and _T_HAS_LIMIT and _is_infinite(df):
            if np.all((p > 0) & (p < 1)):
                return special.stdtrit(np.inf, p) + 0.0
        return self._quantile("ppf", special.stdtrit, q, (df,), kwargs)


def _is_infinite(df: Any) -> bool:
    return isinstance(df, (float, np.floating)) and df == np.inf


class _ChiSquare(_Tailed):
    """``scipy.stats.chi2``."""

    def sf(self, x: Any, df: Any, **kwargs: Any) -> Any:
        return self._tail("sf", _from_zero(special.chdtrc), x, (df,), kwargs)

    def cdf(self, x: Any, df: Any, **kwargs: Any) -> Any:
        return self._tail("cdf", _from_zero(special.chdtr), x, (df,), kwargs)

    def ppf(self, q: Any, df: Any, **kwargs: Any) -> Any:
        return self._quantile(
            "ppf", lambda nu, p: 2 * special.gammaincinv(nu / 2, p), q, (df,), kwargs
        )


#: The tail ``scipy.stats.ncx2`` evaluates; private, so it may be absent.
_NCX2_SF = getattr(special._ufuncs, "_ncx2_sf", None)


class _NoncentralChiSquare(_Tailed):
    """``scipy.stats.ncx2`` for a positive noncentrality."""

    def sf(self, x: Any, df: Any, nc: Any, **kwargs: Any) -> Any:
        if _NCX2_SF is None:
            return self._pass_on("sf", x, (df, nc), kwargs)
        return self._tail(
            "sf",
            _from_zero(lambda nu, lam, v: _NCX2_SF(v, nu, lam)),
            x,
            (df, nc),
            kwargs,
        )

    def ppf(self, q: Any, df: Any, nc: Any, **kwargs: Any) -> Any:
        return self._quantile(
            "ppf",
            lambda nu, lam, p: special.chndtrix(p, nu, lam),
            q,
            (df, nc),
            kwargs,
        )


class _FisherF(_Tailed):
    """``scipy.stats.f``."""

    def sf(self, x: Any, dfn: Any, dfd: Any, **kwargs: Any) -> Any:
        return self._tail("sf", _from_zero(special.fdtrc), x, (dfn, dfd), kwargs)

    def cdf(self, x: Any, dfn: Any, dfd: Any, **kwargs: Any) -> Any:
        return self._tail("cdf", _from_zero(special.fdtr), x, (dfn, dfd), kwargs)

    def ppf(self, q: Any, dfn: Any, dfd: Any, **kwargs: Any) -> Any:
        return self._quantile("ppf", special.fdtri, q, (dfn, dfd), kwargs)


def _from_zero(fn: Any) -> Any:
    """``fn(*df, x)`` with a negative ``x`` read as the lower end, zero."""

    def at(*args: Any) -> Any:
        return fn(*args[:-1], np.where(args[-1] < 0, 0.0, args[-1]))

    return at


class _Stats(_Deferred):
    """``scipy.stats``, with five distributions that need no import."""

    def __init__(self) -> None:
        super().__init__("stats", "scipy.stats")
        self.__dict__["norm"] = _Norm("norm", "scipy.stats", "norm")
        self.__dict__["t"] = _StudentT("t", "scipy.stats", "t")
        self.__dict__["chi2"] = _ChiSquare("chi2", "scipy.stats", "chi2")
        self.__dict__["f"] = _FisherF("f", "scipy.stats", "f")
        self.__dict__["ncx2"] = _NoncentralChiSquare("ncx2", "scipy.stats", "ncx2")


if TYPE_CHECKING:
    from scipy import (
        fft,
        integrate,
        interpolate,
        ndimage,
        optimize,
        signal,
        sparse,
        spatial,
        stats,
    )
    from scipy.interpolate import BSpline, CubicSpline
    from scipy.optimize import brentq, linprog, minimize, minimize_scalar, nnls
    from scipy.sparse import csgraph, issparse
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import lsqr, splu
    from scipy.spatial import cKDTree
    from scipy.spatial.distance import cdist, pdist, squareform
    from scipy.stats import chi2, f, ncf, norm, rankdata, t
else:
    stats = _Stats()
    norm, t, chi2, f = stats.norm, stats.t, stats.chi2, stats.f
    for _name in (
        "optimize",
        "integrate",
        "interpolate",
        "sparse",
        "spatial",
        "signal",
        "ndimage",
        "fft",
    ):
        globals()[_name] = _Deferred(_name, f"scipy.{_name}")
    for _module, _names in {
        "scipy.stats": ("ncf", "rankdata"),
        "scipy.optimize": ("minimize", "minimize_scalar", "linprog", "brentq", "nnls"),
        "scipy.interpolate": ("BSpline", "CubicSpline"),
        "scipy.sparse": ("csgraph", "issparse"),
        "scipy.sparse.csgraph": ("connected_components",),
        "scipy.sparse.linalg": ("lsqr", "splu"),
        "scipy.spatial": ("cKDTree",),
        "scipy.spatial.distance": ("cdist", "pdist", "squareform"),
    }.items():
        for _name in _names:
            globals()[_name] = _Deferred(_name, _module, _name)
    del _name, _module, _names
