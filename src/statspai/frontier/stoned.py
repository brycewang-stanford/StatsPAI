"""Convex regression and StoNED frontiers: ``sp.cnls`` and ``sp.stoned``."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import optimize
from scipy.stats import norm

from .._result_serialize import ResultProtocolMixin
from ..core._call_record import records_call
from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import (
    AssumptionWarning,
    ConvergenceFailure,
    DataInsufficient,
    MethodIncompatibility,
)
from ._cnls import cnls_qp
from ._dea_data import columns_of, quantities
from ._dea_lp import CONVEX, check_rts

__all__ = ["cnls", "stoned", "CNLSResult", "StonedResult"]

_C = float(np.sqrt(2.0 / np.pi))


@dataclass
class CNLSResult(ResultProtocolMixin):
    """Shape-constrained regression from :func:`cnls`.

    Attributes
    ----------
    fitted, residuals : pd.Series
        Residuals are ``y - fitted`` or, with multiplicative errors,
        ``log(y / fitted)``.
    coefficients : pd.DataFrame
        Intercept and slopes of the hyperplane at each observation. The
        fitted values are unique, the hyperplanes at the kinks are not.
    ssr : float

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"x": [1., 2., 3., 4.], "y": [1., 3., 3.5, 3.6]})
    >>> isinstance(sp.cnls(df, "y", "x"), sp.CNLSResult)
    True
    """

    fitted: pd.Series
    residuals: pd.Series
    coefficients: pd.DataFrame
    ssr: float
    shape: str
    rts: str
    error: str
    y_name: str
    x_names: List[str]
    info: Dict[str, Any] = field(default_factory=dict)

    _citation_keys = ("kuosmanen2012stochastic",)

    def predict(self, newdata: pd.DataFrame) -> pd.Series:
        """Envelope of the fitted hyperplanes at new inputs.

        The minimum of the hyperplanes of a concave fit, the maximum of a
        convex one. Outside the range of the data this extrapolates the
        nearest hyperplane, which the data do not determine.
        """
        X = quantities(newdata, self.x_names, "x", "predict")
        B = self.coefficients.to_numpy(dtype=float)
        planes = B[:, 0][None, :] + X @ B[:, 1:].T
        value = planes.min(axis=1) if self.shape == "concave" else planes.max(axis=1)
        return pd.Series(value, index=newdata.index, name="prediction")

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """One row per observation: fit, residual, intercept and slopes."""
        out = self.coefficients.copy()
        out.insert(0, "residual", self.residuals)
        out.insert(0, "fitted", self.fitted)
        return out.reset_index(names="unit")

    def summary(self) -> str:
        slopes = self.coefficients[self.x_names]
        planes = len(np.unique(np.round(slopes.to_numpy(), 6), axis=0))
        lines = [
            "Convex nonparametric least squares",
            "=" * 60,
            f"Dependent variable: {self.y_name}",
            f"Shape             : increasing, {self.shape}, {self.rts}",
            f"Errors            : {self.error}",
            f"Observations      : {len(self.fitted)}",
            f"Distinct slopes   : {planes}",
            f"Residual SS       : {self.ssr:.6g}",
            "",
            "Mean slopes:",
        ]
        lines += [f"  {v:<16}{slopes[v].mean(): .5g}" for v in self.x_names]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


@dataclass
class StonedResult(ResultProtocolMixin):
    """Semiparametric frontier from :func:`stoned`.

    Attributes
    ----------
    efficiency : pd.Series
        Between 0 and 1.
    inefficiency : pd.Series
        ``E[u | residual]``.
    frontier : pd.Series
        Fitted curve shifted by the mean inefficiency.
    sigma_u, sigma_v : float
    fit : CNLSResult
        The shape-constrained regression of the first stage.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> x = rng.uniform(1, 10, 25)
    >>> u, v = np.abs(rng.normal(0, 0.3, 25)), rng.normal(0, 0.05, 25)
    >>> df = pd.DataFrame({"x": x, "y": x**0.5 * np.exp(v - u)})
    >>> res = sp.stoned(df, "y", "x", error="multiplicative")
    >>> isinstance(res, sp.StonedResult)
    True
    """

    efficiency: pd.Series
    inefficiency: pd.Series
    frontier: pd.Series
    sigma_u: float
    sigma_v: float
    fit: CNLSResult
    method: str
    cost: bool
    info: Dict[str, Any] = field(default_factory=dict)

    _citation_keys = ("kuosmanen2012stochastic",)

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """One row per unit."""
        return pd.DataFrame(
            {
                "fitted": self.fit.fitted,
                "frontier": self.frontier,
                "inefficiency": self.inefficiency,
                "efficiency": self.efficiency,
            }
        ).reset_index(names="unit")

    def summary(self) -> str:
        e = self.efficiency
        kind = "cost" if self.cost else "production"
        how = {"mm": "moments", "psl": "pseudolikelihood"}[self.method]
        return "\n".join(
            [
                f"StoNED {kind} frontier",
                "=" * 60,
                f"Observations : {len(e)}",
                f"Technology   : {self.fit.rts}, {self.fit.error} errors",
                f"Second stage : {how}",
                f"sigma_u      : {self.sigma_u:.5g}",
                f"sigma_v      : {self.sigma_v:.5g}",
                f"Efficiency   : min {e.min():.4f}  mean {e.mean():.4f}  "
                f"max {e.max():.4f}",
            ]
        )

    def __repr__(self) -> str:
        return self.summary()


def _fit_log(
    y: np.ndarray, X: np.ndarray, concave: bool, rts: str, maxiter: int = 100
) -> Tuple[np.ndarray, np.ndarray, int]:
    """``min sum (log y - log f)^2`` by Newton steps on quadratic programs.

    With ``r = log(y / f)`` the second derivative of ``r^2 / 2`` in ``f`` is
    ``(1 + r) / f^2``; it is kept positive by cutting ``1 + r`` at 0.2.
    """
    p, b, _ = cnls_qp(y, X, concave, rts, weights=1.0 / y**2)
    floor = 1e-8 * float(y.min())
    p = np.maximum(p, floor)
    ssr = float(np.sum(np.log(y / p) ** 2))
    for it in range(1, maxiter + 1):
        r = np.log(y / p)
        curve = np.maximum(1.0 + r, 0.2)
        q, c, _ = cnls_qp(p * (1.0 + r / curve), X, concave, rts, curve / p**2)
        # decrease in the criterion that the local model promises
        promise = float(np.sum(2.0 * r * (q - p) / p - curve * ((q - p) / p) ** 2))
        if promise <= 1e-13 * ssr:
            return p, b, it
        step = 1.0
        while True:
            # the constraint set is convex, so mixtures stay feasible
            trial = p + step * (q - p)
            if np.all(trial > floor):
                new = float(np.sum(np.log(y / trial) ** 2))
                if new <= ssr:
                    break
            step *= 0.5
            if step < 1e-8:
                return p, b, it
        b = b + step * (c - b)
        p, ssr = trial, new
        if promise <= 1e-10 * ssr:
            return p, b, it
    raise ConvergenceFailure(
        f"cnls: the multiplicative fit did not converge in {maxiter} steps.",
        recovery_hint="Use criterion='relative' or additive errors.",
        diagnostics={"iterations": maxiter},
    )


@records_call("cnls")
def cnls(
    data: pd.DataFrame,
    y: str,
    x: Union[str, Sequence[str]],
    *,
    shape: Literal["concave", "convex"] = "concave",
    rts: Literal["vrs", "crs", "drs", "irs"] = "vrs",
    error: Literal["additive", "multiplicative"] = "additive",
    criterion: Literal["log", "relative"] = "log",
) -> CNLSResult:
    """Convex nonparametric least squares: an increasing concave or convex curve.

    Fits the function that minimises the sum of squared residuals among all
    increasing concave (or convex) functions of ``x``. There is no
    functional form and no bandwidth: the fit is piecewise linear with as
    many pieces as the data ask for.

    Parameters
    ----------
    data : pd.DataFrame
        One row per observation; rows with missing values are refused.
    y : str
        Dependent variable (positive with multiplicative errors).
    x : str or list of str
        Nonnegative regressors.
    shape : {"concave", "convex"}, default "concave"
        ``"concave"`` for a production function, ``"convex"`` for a cost
        function.
    rts : {"vrs", "crs", "drs", "irs"}, default "vrs"
        Returns to scale: restriction on the intercept of every hyperplane.
        ``"vrs"`` none, ``"crs"`` zero, ``"drs"`` nonnegative for a
        production function and nonpositive for a cost function, ``"irs"``
        the reverse.
    error : {"additive", "multiplicative"}, default "additive"
        ``y = f(x) + e`` or ``y = f(x) exp(e)``.
    criterion : {"log", "relative"}, default "log"
        Multiplicative errors only. ``"log"`` minimises ``sum log(y / f)^2``.
        ``"relative"`` minimises ``sum (f / y - 1)^2``, a quadratic
        approximation that ``Benchmarking::stoned`` uses.

    Returns
    -------
    CNLSResult
        ``fitted``, ``residuals``, ``coefficients``, ``ssr`` and
        ``predict()``.

    Examples
    --------
    >>> import pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"x": [1., 2., 3., 4., 5.],
    ...                    "y": [1., 3., 3., 4., 4.2]})
    >>> res = sp.cnls(df, "y", "x")
    >>> res.fitted.round(3).tolist()
    [1.0, 2.833, 3.333, 3.833, 4.2]

    See Also
    --------
    stoned : the same fit with inefficiency separated from noise.

    References
    ----------
    [@kuosmanen2012stochastic], [@hildreth1954point].
    """
    fn = "sp.cnls"
    if shape not in ("concave", "convex"):
        raise MethodIncompatibility(
            f"{fn}: shape must be 'concave' or 'convex'; got {shape!r}.",
            recovery_hint="Production functions are concave, cost functions convex.",
        )
    rts = check_rts(rts, fn, CONVEX)  # type: ignore[assignment]
    if error not in ("additive", "multiplicative") or criterion not in (
        "log",
        "relative",
    ):
        raise MethodIncompatibility(
            f"{fn}: error must be 'additive' or 'multiplicative' and criterion "
            f"'log' or 'relative'; got {error!r}, {criterion!r}.",
            recovery_hint="Use error='multiplicative' for residuals in logs.",
        )
    xs = columns_of(x, "x", fn)
    if y in xs:
        raise MethodIncompatibility(
            f"{fn}: {y!r} is on both sides.", recovery_hint="Drop it from x."
        )
    multi = error == "multiplicative"
    X = quantities(data, xs, "x", fn)
    yv = quantities(data, [y], "y", fn, positive=multi)[:, 0]
    n, m = X.shape
    if n < m + 2:
        raise DataInsufficient(
            f"{fn}: {n} observations for {m} regressors.",
            recovery_hint="Use more observations.",
        )
    if rts == "crs" and np.any(X.sum(axis=1) <= 0):
        raise MethodIncompatibility(
            f"{fn}: rts='crs' forces the curve through the origin, and a row has "
            "only zeros in x.",
            recovery_hint="Drop it or use rts='vrs'.",
        )
    if _matrix_rank(X / np.maximum(X.max(axis=0), 1e-300)) < m or np.any(
        np.ptp(X, axis=0) == 0
    ):
        warnings.warn(
            f"{fn}: the regressors are collinear or constant; the fitted values are "
            "unaffected but the slopes are not identified.",
            AssumptionWarning,
            stacklevel=3,
        )
    concave = shape == "concave"
    if not multi:
        p, b, it = cnls_qp(yv, X, concave, rts)
        res = yv - p
    elif criterion == "relative":
        p, b, it = cnls_qp(yv, X, concave, rts, weights=1.0 / yv**2)
        if np.any(p <= 0):
            raise ConvergenceFailure(
                f"{fn}: the approximation gives a nonpositive fitted value.",
                recovery_hint="Use criterion='log'.",
            )
        res = np.log(yv / p)
    else:
        p, b, it = _fit_log(yv, X, concave, rts)
        res = np.log(yv / p)
    intercept = p - np.einsum("ij,ij->i", X, b)
    if rts == "crs":
        intercept = np.zeros(n)
    coefs = pd.DataFrame(
        np.column_stack([intercept, b]), index=data.index, columns=["const"] + xs
    )
    return CNLSResult(
        fitted=pd.Series(p, index=data.index, name="fitted"),
        residuals=pd.Series(res, index=data.index, name="residual"),
        coefficients=coefs,
        ssr=float(res @ res),
        shape=shape,
        rts=str(rts),
        error=error,
        y_name=y,
        x_names=xs,
        info={"iterations": it, "criterion": criterion if multi else "additive"},
    )


def _moments(e: np.ndarray, fn: str) -> Tuple[float, float]:
    """``(sigma_u, sigma_v)`` from residual moments; ``e`` is ``v - u``."""
    d = e - e.mean()
    m2, m3 = float(np.mean(d**2)), float(np.mean(d**3))
    su = float(np.cbrt(m3 / (_C * (1.0 - 4.0 / np.pi))))
    if su <= 0:
        warnings.warn(
            f"{fn}: the residuals are skewed against inefficiency; sigma_u is set "
            "to zero and every unit is efficient. The model cannot separate "
            "inefficiency from noise in these data.",
            AssumptionWarning,
            stacklevel=4,
        )
        return 0.0, float(np.sqrt(m2))
    rest = m2 - (1.0 - 2.0 / np.pi) * su**2
    if rest <= 0:
        warnings.warn(
            f"{fn}: the skewness implies more variance from inefficiency than the "
            "residuals have; sigma_v is set to zero.",
            AssumptionWarning,
            stacklevel=4,
        )
        rest = 0.0
    return su, float(np.sqrt(rest))


def _pseudolikelihood(e: np.ndarray, fn: str) -> Tuple[float, float]:
    """Profile likelihood in ``lambda = sigma_u / sigma_v``."""
    n, m2 = e.size, float(np.mean(e**2))

    def sigma(lam: float) -> float:
        return float(np.sqrt(m2 / (1.0 - 2.0 * lam**2 / (np.pi * (1.0 + lam**2)))))

    def negative(t: float) -> float:
        lam = float(np.exp(t))
        s = sigma(lam)
        eps = e - _C * lam * s / np.sqrt(1.0 + lam**2)
        return float(
            n * np.log(s)
            - norm.logcdf(-eps * lam / s).sum()
            + 0.5 * np.sum(eps**2) / s**2
        )

    grid = np.linspace(-6.0, 6.0, 97)
    vals = np.array([negative(t) for t in grid])
    j = int(np.argmin(vals))
    if j in (0, grid.size - 1) and vals[j] <= vals.min():
        lam = float(np.exp(grid[j]))
        what = (
            "no inefficiency (sigma_u near zero)"
            if j == 0
            else "no noise (sigma_v near zero)"
        )
        warnings.warn(
            f"{fn}: the pseudolikelihood increases towards {what}.",
            AssumptionWarning,
            stacklevel=4,
        )
    else:
        opt = optimize.minimize_scalar(
            negative,
            bounds=(grid[j - 1], grid[j + 1]),
            method="bounded",
            options={"xatol": 1e-10},
        )
        lam = float(np.exp(opt.x))
    s = sigma(lam)
    root = np.sqrt(1.0 + lam**2)
    return s * lam / root, s / root


def _conditional_mean(u_side: np.ndarray, su: float, sv: float) -> np.ndarray:
    """``E[u | u + noise = u_side]`` for half-normal ``u``."""
    if su == 0:
        return np.zeros_like(u_side)
    if sv == 0:
        return np.asarray(np.maximum(u_side, 0.0))
    total = su**2 + sv**2
    mu = u_side * su**2 / total
    s = su * sv / np.sqrt(total)
    z = mu / s
    return np.asarray(mu + s * np.exp(norm.logpdf(z) - norm.logcdf(z)))


@records_call("stoned")
def stoned(
    data: pd.DataFrame,
    y: str,
    x: Union[str, Sequence[str]],
    *,
    cost: bool = False,
    rts: Literal["vrs", "crs", "drs", "irs"] = "vrs",
    error: Literal["additive", "multiplicative"] = "additive",
    method: Literal["mm", "psl"] = "mm",
    criterion: Literal["log", "relative"] = "log",
) -> StonedResult:
    """Stochastic nonsmooth envelopment of data: a frontier with noise but no form.

    ``sp.dea`` needs no functional form but treats all distance from the
    frontier as inefficiency; ``sp.frontier`` allows noise but needs a
    functional form. StoNED takes the curve from a shape-constrained
    regression (:func:`cnls`) and splits its residual into normal noise and
    half-normal inefficiency.

    Parameters
    ----------
    data : pd.DataFrame
        One row per unit, quantities in levels.
    y : str
        Output, or total cost with ``cost=True``.
    x : str or list of str
        Inputs, or outputs with ``cost=True``.
    cost : bool, default False
        Estimate a convex cost function; inefficiency then raises ``y``.
    rts : {"vrs", "crs", "drs", "irs"}, default "vrs"
        Returns to scale, as in :func:`cnls`.
    error : {"additive", "multiplicative"}, default "additive"
        ``y = f(x) + v - u`` or ``y = f(x) exp(v - u)`` (``+ u`` for cost).
        Multiplicative errors let the spread grow with size.
    method : {"mm", "psl"}, default "mm"
        How the variances are found: from the second and third moment of the
        residuals, or by pseudolikelihood.
    criterion : {"log", "relative"}, default "log"
        Multiplicative errors: least squares in logs, or the approximation
        of ``Benchmarking::stoned``.

    Returns
    -------
    StonedResult
        ``efficiency``, ``inefficiency``, ``frontier``, ``sigma_u``,
        ``sigma_v`` and the first stage ``fit``.

    Notes
    -----
    Efficiency is ``exp(-E[u | e])`` with multiplicative errors; with
    additive errors ``(f - E[u | e]) / f`` for production and ``f / (f +
    E[u | e])`` for cost, at the frontier ``f``. The conditional mean is that
    of Jondrow et al., as in ``sp.frontier``. There are no standard errors:
    the second stage ignores the uncertainty of the first.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> x = rng.uniform(1, 10, 30)
    >>> u, v = np.abs(rng.normal(0, 0.3, 30)), rng.normal(0, 0.05, 30)
    >>> df = pd.DataFrame({"x": x, "y": x**0.5 * np.exp(v - u)})
    >>> res = sp.stoned(df, "y", "x", error="multiplicative")
    >>> bool(0.1 < res.sigma_u < 0.5), bool(res.efficiency.between(0, 1).all())
    (True, True)

    See Also
    --------
    dea : frontier without noise.
    frontier : parametric stochastic frontier.

    References
    ----------
    [@kuosmanen2012stochastic], [@fan1996semiparametric],
    [@jondrow1982estimation].
    """
    fn = "sp.stoned"
    if method not in ("mm", "psl"):
        raise MethodIncompatibility(
            f"{fn}: method must be 'mm' or 'psl'; got {method!r}.",
            recovery_hint="'mm' uses moments, 'psl' the pseudolikelihood.",
        )
    fit = cnls(
        data,
        y,
        x,
        shape="convex" if cost else "concave",
        rts=rts,
        error=error,
        criterion=criterion,
    )
    side = -1.0 if cost else 1.0
    e = side * fit.residuals.to_numpy(dtype=float)  # v - u up to its mean
    if float(np.std(e)) <= 1e-10 * max(float(np.abs(fit.fitted).mean()), 1e-300):
        raise DataInsufficient(
            f"{fn}: the curve passes through every observation, so there is no "
            "residual to split.",
            recovery_hint="Use more units or fewer inputs.",
        )
    su, sv = (_moments if method == "mm" else _pseudolikelihood)(e, fn)
    mean_u = _C * su
    u = _conditional_mean(mean_u - e, su, sv)
    p = fit.fitted.to_numpy(dtype=float)
    if error == "multiplicative":
        front = p * np.exp(side * mean_u)
        eff = np.exp(-u)
    else:
        front = p + side * mean_u
        with np.errstate(divide="ignore", invalid="ignore"):
            eff = front / (front + u) if cost else (front - u) / front
        if np.any(front <= 0) or np.any(eff < 0):
            warnings.warn(
                f"{fn}: additive inefficiency exceeds the frontier for some units; "
                "their efficiency is not between 0 and 1.",
                AssumptionWarning,
                stacklevel=3,
            )
    idx = data.index
    return StonedResult(
        efficiency=pd.Series(eff, index=idx, name="efficiency"),
        inefficiency=pd.Series(u, index=idx, name="inefficiency"),
        frontier=pd.Series(front, index=idx, name="frontier"),
        sigma_u=float(su),
        sigma_v=float(sv),
        fit=fit,
        method=method,
        cost=bool(cost),
    )
