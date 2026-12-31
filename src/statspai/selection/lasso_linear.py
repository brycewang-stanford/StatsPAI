"""The lasso with the conventions of Stata's official ``lasso linear``.

Penalty on standardised regressors, unpenalised regressors, Stata's grid and
its early stop, ``lassoselect``, and the plug-in penalty with
heteroskedastic loadings. The manual ([LASSO] lasso) gives the objective,
the grid and the formulas of the plug-in penalty; the starting residuals and
the degrees-of-freedom factor of the loadings were found by comparing
outputs with Stata 18 and are marked where they are used.

:func:`statspai.rlasso` is the other plug-in lasso of the package (R ``hdm``
and the community command ``rlasso`` of lassopack). Its loadings and its
iteration differ, so the two select different penalties on the same data.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import norm
from .._frame_input import accepts_frames
from .._input_validation import check_columns
from .._result_serialize import ResultProtocolMixin
from ..core._call_record import records_call
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..core._validate import require_numeric_columns
from ..exceptions import (
    ColumnNotFound,
    ConvergenceWarning,
    DataInsufficient,
    MethodIncompatibility,
    StatsPAIWarning,
)

__all__ = ["lasso_linear", "LassoLinearResult"]

_SELECTIONS = ("plugin", "bic", "none")
_PLUGIN_C = 1.1
_PLUGIN_START = 5  # regressors of the first-step least squares
_PLUGIN_MAX_ITER = 15
_STOP = 1e-5  # Stata's stop(): relative gain in the deviance ratio
_DUPLICATE = 1e-10  # 1 - r^2 below which two columns are the same column


@dataclass
class LassoLinearResult(ResultProtocolMixin):
    """Fit returned by :func:`statspai.lasso_linear`.

    Attributes
    ----------
    params : pandas.Series
        Penalised coefficients of the selected regressors on the scale of
        the data, the unpenalised ones first, ``Intercept`` last (Stata
        ``e(b)``). Empty apart from the unpenalised block when nothing is
        selected.
    params_post : pandas.Series
        Least squares on the same regressors (``e(b_postselection)``).
    params_standardized : pandas.Series
        Penalised coefficients per standard deviation of each regressor
        (``e(b_standardized)``, without the zero constant).
    penalty : float or None
        The selected ``lambda``; ``None`` with ``selection="none"``.
    selected : list of str
        Penalised regressors with a non-zero coefficient.
    path : pandas.DataFrame
        One row per penalty: ``lambda``, ``nonzero`` (unpenalised regressors
        included), ``r2``, ``bic``.
    loadings : pandas.Series
        Penalty loading of each penalised regressor at the selected penalty.
    omitted : list of str
        Constant and duplicated columns left out.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> d = pd.DataFrame(rng.normal(size=(200, 6)), columns=list("abcdef"))
    >>> d["y"] = d.a - d.b + rng.normal(size=200)
    >>> fit = sp.lasso_linear(d, "y", list("abcdef"))
    >>> isinstance(fit, sp.LassoLinearResult), fit.selected
    (True, ['a', 'b'])
    >>> fit.predict(d.head(2), post=True).shape
    (2,)
    """

    _citation_keys = ("belloni2012sparse",)

    params: pd.Series
    params_post: pd.Series
    params_standardized: pd.Series
    penalty: Optional[float]
    selected: List[str]
    path: pd.DataFrame
    loadings: pd.Series
    selection: str
    y: str
    x: List[str]
    unpenalized: List[str]
    omitted: List[str]
    n_obs: int
    n_iter: int
    model_info: Dict[str, Any] = field(default_factory=dict)
    _fits: Any = field(default=None, repr=False)

    def select(
        self, lambda_: Optional[float] = None, id: Optional[int] = None
    ) -> "LassoLinearResult":
        """The fit at another penalty of the grid, as Stata's
        ``lassoselect``: the grid value nearest to ``lambda_``, or the
        ``id``-th one (counted from 1)."""
        if (lambda_ is None) == (id is None):
            raise MethodIncompatibility(
                "lasso_linear: select() needs lambda_= or id=, not both.",
                recovery_hint="Use fit.select(lambda_=0.1) or fit.select(id=12).",
            )
        grid = self.path["lambda"].to_numpy()
        if id is not None:
            if not 1 <= int(id) <= len(grid):
                raise MethodIncompatibility(
                    f"lasso_linear: id must lie between 1 and {len(grid)}.",
                    recovery_hint="The ids are the rows of fit.path.",
                )
            i = int(id) - 1
        else:
            lam = float(lambda_)  # type: ignore[arg-type]
            lo, hi = grid.min() * (1 - 1e-9), grid.max() * (1 + 1e-9)
            if not lo <= lam <= hi:
                raise MethodIncompatibility(
                    f"lasso_linear: lambda = {lam:g} lies outside the fitted "
                    f"grid [{grid.min():.6g}, {grid.max():.6g}].",
                    recovery_hint="Refit with lambda_=[...] covering it.",
                )
            i = int(np.argmin(np.abs(grid - lam)))
        return self._fits.result(i, "lassoselect")  # type: ignore[no-any-return]

    @accepts_frames
    def predict(self, data: pd.DataFrame, post: bool = False) -> np.ndarray:
        """Fitted values from the penalised coefficients, or from the
        post-selection ones with ``post=True``."""
        b = self.params_post if post else self.params
        names = [c for c in b.index if c != "Intercept"]
        missing = [c for c in names if c not in data.columns]
        if missing:
            raise ColumnNotFound.from_missing(
                missing, list(data.columns), context="lasso_linear predict()"
            )
        xb = data[names].to_numpy(dtype=float) @ b[names].to_numpy()
        return np.asarray(xb + b["Intercept"], dtype=float)

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """Selected regressors with the three sets of coefficients."""
        out = pd.DataFrame(
            {
                "estimate": self.params,
                "post_estimate": self.params_post,
                "standardized": self.params_standardized,
            }
        )
        out = out.loc[self.params.index]
        out.index.name = "term"
        return out.reset_index()

    def summary(self) -> str:
        how = {
            "plugin": f"plug-in, {self.model_info.get('vce', '')}",
            "bic": "Bayesian information criterion",
            "none": "none (end of the grid shown)",
            "lassoselect": "chosen on the grid",
            "given": "given",
        }[self.selection]
        lam = float("nan") if self.penalty is None else self.penalty
        lines = [
            "Lasso linear model (conventions of Stata's lasso linear)",
            "-" * 62,
            f"Outcome: {self.y}   Observations: {self.n_obs}   "
            f"Covariates: {len(self.x) + len(self.unpenalized)}",
            f"Selection: {how}",
            f"Lambda: {lam:.7g}   Selected: {len(self.selected)} of "
            f"{len(self.x)} penalised",
            "",
            self.tidy().set_index("term").round(6).to_string(),
            "-" * 62,
            "No standard errors: the coefficients are for prediction. For a "
            "treatment effect after selection use sp.rlasso_effect or sp.dml.",
        ]
        return "\n".join(lines)


def _partial(A: np.ndarray, Z: np.ndarray) -> np.ndarray:
    return np.asarray(A - Z @ _lstsq(Z, A, rcond=None)[0])


def _drop_duplicates(
    X: np.ndarray, x: Sequence[str], Z: np.ndarray, z: Sequence[str]
) -> Tuple[List[int], List[str]]:
    """Positions of the columns of ``X`` to keep, and the names left out:
    constants, and columns proportional (up to a constant) to an earlier or
    an unpenalised one. Linear combinations of several columns stay, as they
    do in Stata."""
    out: List[str] = []
    cand = []
    for j in range(X.shape[1]):
        rms = np.sqrt(np.mean(X[:, j] ** 2))
        if X[:, j].std() <= 1e-10 * rms:
            out.append(x[j])
        else:
            cand.append(j)
    S = X[:, cand] - X[:, cand].mean(axis=0)
    S /= np.sqrt((S**2).sum(axis=0))
    R = np.abs(S.T @ S)
    drop = np.zeros(len(cand), dtype=bool)
    if Z.shape[1]:
        F = Z - Z.mean(axis=0)
        F /= np.sqrt((F**2).sum(axis=0))
        drop |= (1.0 - np.abs(S.T @ F) ** 2 < _DUPLICATE).any(axis=1)
    for a in range(len(cand)):
        if drop[a]:
            continue
        later = 1.0 - R[a, a + 1 :] ** 2 < _DUPLICATE
        drop[a + 1 :] |= later
    keep = [j for j, d in zip(cand, drop) if not d]
    out += [x[j] for j, d in zip(cand, drop) if d]
    return keep, [c for c in x if c in set(out)]


class _Problem:
    """The partialled-out problem on one sample."""

    def __init__(
        self, df: pd.DataFrame, y: str, x: List[str], z: List[str], tol: float
    ) -> None:
        self.yname, self.zname, self.tol = y, z, tol
        self.y = df[y].to_numpy(dtype=float)
        self.n = len(self.y)
        raw = df[x].to_numpy(dtype=float)
        self.Zraw = df[z].to_numpy(dtype=float).reshape(self.n, len(z))
        for j, c in enumerate(z):
            if np.ptp(self.Zraw[:, j]) == 0:
                raise MethodIncompatibility(
                    f"lasso_linear: unpenalised regressor {c!r} is constant.",
                    recovery_hint="Drop it; the model has an intercept.",
                )
        keep, self.omitted = _drop_duplicates(raw, x, self.Zraw, z)
        if not keep:
            raise DataInsufficient(
                "lasso_linear: no penalised regressor varies.",
                recovery_hint="Check the columns given in x.",
            )
        self.x = [x[j] for j in keep]
        self.Xraw = raw[:, keep]
        self.p, self.q = len(keep), len(z)
        self.mean, self.sd = self.Xraw.mean(axis=0), self.Xraw.std(axis=0)
        self.Xs = (self.Xraw - self.mean) / self.sd
        self.Z = np.column_stack([np.ones(self.n), self.Zraw])
        if _matrix_rank(self.Z) < self.q + 1 or self.n <= self.q + 2:
            raise MethodIncompatibility(
                "lasso_linear: the unpenalised regressors are collinear or "
                "as many as the rows.",
                recovery_hint="Drop the redundant ones.",
            )
        self.Xp = _partial(self.Xs, self.Z)
        self.yp = _partial(self.y, self.Z)
        if float(self.yp @ self.yp) <= 1e-20 * max(float(self.y @ self.y), 1e-300):
            raise DataInsufficient(
                "lasso_linear: the outcome does not vary once the unpenalised "
                "regressors are partialled out.",
                recovery_hint="There is nothing left to fit.",
            )
        self.G = np.asfortranarray(self.Xp.T @ self.Xp / self.n)
        self.G = np.ascontiguousarray((self.G + self.G.T) / 2)
        self.c = self.Xp.T @ self.yp / self.n
        # Loadings of one are rescaled to add up to the number of
        # regressors, the unpenalised ones included (found from outputs:
        # with 3 unpenalised and 40 penalised regressors Stata's first-order
        # conditions hold with 43/40). The plug-in loadings are not.
        self.unit = np.full(self.p, (self.p + self.q) / self.p)
        self.converged = True

    def lasso(self, lam: float, psi: np.ndarray, b: np.ndarray) -> np.ndarray:
        from ._gram_cd import gram_lasso

        b = b.copy()
        grad = self.c - self.G @ b
        scale = float(np.mean(self.yp**2))
        it = gram_lasso(
            self.G, grad, b, lam * psi, np.zeros(self.p), self.tol * scale, 100_000
        )
        self.converged = self.converged and it > 0
        return self._solve_support(b, lam * psi)

    def _solve_support(self, b: np.ndarray, pen: np.ndarray) -> np.ndarray:
        """The exact solution when ``b`` has its support and signs, else ``b``.

        Coordinate descent stops 1e-8 short of it. With the support and the
        signs known the first-order conditions are linear.
        """
        on = np.flatnonzero(b)
        if on.size == 0 or on.size >= self.n:
            return b
        G = self.G[np.ix_(on, on)]
        sign = np.sign(b[on])
        rhs = self.c[on] - pen[on] * sign
        try:
            L = np.linalg.cholesky(G)
        except np.linalg.LinAlgError:
            return b
        if np.min(np.diag(L) ** 2 / np.diag(G)) < 1e-10:
            return b
        new = np.linalg.solve(L.T, np.linalg.solve(L, rhs))
        new += np.linalg.solve(L.T, np.linalg.solve(L, rhs - G @ new))
        out = np.zeros_like(b)
        out[on] = new
        slack = np.abs(self.c - self.G @ out) - pen
        slack[on] = 0.0
        if np.any(np.sign(new) != sign) or np.max(slack) > 1e-9 * np.max(pen):
            return b
        return out

    def post_residuals(self, support: np.ndarray) -> np.ndarray:
        if support.size == 0:
            return self.yp
        return _partial(self.yp, self.Xp[:, support])

    def criteria(self, b: np.ndarray) -> Tuple[int, float, float]:
        u = self.yp - self.Xp @ b
        rss = float(u @ u)
        tss = float(np.sum((self.y - self.y.mean()) ** 2))
        k = int(np.count_nonzero(b)) + self.q
        ll = -0.5 * self.n * (np.log(2 * np.pi * rss / self.n) + 1.0)
        return k, 1.0 - rss / tss, float(-2.0 * ll + (k + 1) * np.log(self.n))

    def grid(self, n_lambda: int, ratio: Optional[float]) -> np.ndarray:
        top = float(np.max(np.abs(self.c) / self.unit))
        if ratio is None:
            ratio = 1e-4 if self.n > self.p + self.q else 1e-2
        return np.geomspace(top, ratio * top, int(n_lambda))

    def plugin(self, homoskedastic: bool) -> Tuple[float, np.ndarray, np.ndarray, int]:
        """``(lambda, loadings, coefficients, iterations)``."""
        n, p, q = self.n, self.p, self.q
        gamma = 0.1 / np.log(max(n, p))
        lam0 = _PLUGIN_C / np.sqrt(n) * float(norm.ppf(1.0 - gamma / (2.0 * p)))
        # Starting residuals: least squares on the regressors most
        # correlated with the outcome, the unpenalised ones left out.
        yc = self.y - self.y.mean()
        k = min(_PLUGIN_START, p, n - 2)
        top = np.argsort(-np.abs(self.Xs.T @ yc), kind="stable")[:k]
        u = _partial(yc, np.column_stack([np.ones(n), self.Xs[:, top]]))
        s = k
        b = np.zeros(p)
        old: Optional[np.ndarray] = None
        seen = []
        lam, psi = lam0, self.unit
        for it in range(1, _PLUGIN_MAX_ITER + 1):
            dof = np.sqrt(n / (n - s)) if n > s else 1.0
            if homoskedastic:
                lam = lam0 * float(np.sqrt(np.mean(u**2))) * dof
            else:
                w = self.Xs**2 * (u**2)[:, None]
                psi = np.sqrt(np.mean(w, axis=0)) * dof
            b = self.lasso(lam, psi, b)
            support = np.flatnonzero(b)
            seen.append(int(support.size))
            if old is not None and np.array_equal(old, support):
                return lam, psi, b, it
            old = support
            if support.size + q >= n - 1:
                raise DataInsufficient(
                    "lasso_linear: the plug-in lasso kept as many regressors "
                    "as there are rows.",
                    recovery_hint="Use selection='bic' or drop regressors.",
                )
            u = self.post_residuals(support)
            s = int(support.size) + q
        warnings.warn(
            f"lasso_linear: the plug-in penalty did not settle in "
            f"{_PLUGIN_MAX_ITER} iterations (numbers selected: {seen[-4:]}); "
            "the last fit is reported. Stata stops a cycle after a number of "
            "steps it does not document, so the selected set may be the other "
            "one of the cycle there.",
            ConvergenceWarning,
            stacklevel=4,
        )
        return lam, psi, b, _PLUGIN_MAX_ITER


@dataclass
class _Fits:
    """Everything needed to report the fit at any penalty of the grid."""

    prob: _Problem
    lambdas: np.ndarray
    coefs: np.ndarray
    psi: np.ndarray
    path: pd.DataFrame
    n_iter: int
    info: Dict[str, Any]

    def result(self, i: int, selection: str, chosen: bool = True) -> LassoLinearResult:
        pr, b = self.prob, self.coefs[i]
        sup = np.flatnonzero(b)
        names = [pr.x[j] for j in sup]
        raw = b[sup] / pr.sd[sup]
        fitted = pr.Xraw[:, sup] @ raw
        left = _lstsq(pr.Z, pr.y - fitted, rcond=None)[0]
        order = [*pr.zname, *names, "Intercept"]
        A = np.column_stack([pr.Zraw, pr.Xraw[:, sup], np.ones(pr.n)])
        shift = A[:, :-1].mean(axis=0)
        Ac = A[:, :-1] - shift
        post = _lstsq(Ac, pr.y - pr.y.mean(), rcond=None)[0]
        std = np.r_[left[1:] * pr.Zraw.std(axis=0), b[sup]]
        return LassoLinearResult(
            params=pd.Series(np.r_[left[1:], raw, left[0]], index=order),
            params_post=pd.Series(np.r_[post, pr.y.mean() - post @ shift], index=order),
            params_standardized=pd.Series(std, index=order[:-1], dtype=float),
            penalty=float(self.lambdas[i]) if chosen else None,
            selected=names,
            path=self.path,
            loadings=pd.Series(self.psi, index=pr.x),
            selection=selection,
            y=pr.yname,
            x=list(pr.x),
            unpenalized=list(pr.zname),
            omitted=list(pr.omitted),
            n_obs=pr.n,
            n_iter=self.n_iter,
            model_info=dict(self.info),
            _fits=self,
        )


@records_call("lasso_linear")
def lasso_linear(
    data: pd.DataFrame,
    y: str,
    x: Sequence[str],
    *,
    unpenalized: Optional[Sequence[str]] = None,
    selection: str = "plugin",
    vce: str = "robust",
    lambda_: Union[None, float, Sequence[float]] = None,
    n_lambda: int = 100,
    lambda_min_ratio: Optional[float] = None,
    stop: float = _STOP,
    tol: float = 1e-18,
) -> LassoLinearResult:
    """Lasso for a linear model, with the conventions of Stata's ``lasso``.

    Minimises ``RSS / (2 n) + lambda * sum_j kappa_j |b_j|`` over
    regressors scaled to unit standard deviation (divisor ``n``), with an
    intercept and any ``unpenalized`` regressors left out of the penalty.
    The penalty is the plug-in one, the one with the smallest BIC, or any
    value of Stata's grid (``lasso linear, selection(none)`` followed by
    ``lassoselect``).

    Parameters
    ----------
    data : pandas.DataFrame
        Rows with a missing value in the columns used are dropped.
    y : str
        Outcome.
    x : sequence of str
        Penalised regressors, in their own units.
    unpenalized : sequence of str, optional
        Regressors always in the model (Stata: the list in parentheses).
    selection : {'plugin', 'bic', 'none'}, default 'plugin'
        ``'plugin'`` takes the penalty from a formula and iterates its
        loadings; ``'bic'`` searches the grid; ``'none'`` fits the grid and
        leaves the choice to ``fit.select(lambda_=...)``, reporting the last
        penalty meanwhile. Cross-validation is in :func:`statspai.glmnet`.
    vce : {'robust', 'iid'}, default 'robust'
        Errors assumed by the plug-in formula: ``'robust'`` is Stata's
        ``selection(plugin, heteroskedastic)`` (its default), ``'iid'`` is
        ``selection(plugin, homoskedastic)``. Cluster loadings are not
        available here; :func:`statspai.rlasso` has them.
    lambda_ : float or sequence of float, optional
        Penalties to fit instead of the grid. A single value is fitted
        exactly and selected.
    n_lambda : int, default 100
        Length of the grid.
    lambda_min_ratio : float, optional
        Smallest over largest penalty of the grid: ``1e-4`` with more rows
        than regressors, else ``1e-2``.
    stop : float, default 1e-5
        The grid ends early once the deviance ratio rises by less than this,
        relative to its level (Stata's ``stop()``); 0 fits the whole grid.
    tol : float, default 1e-18
        Convergence threshold of coordinate descent: the largest squared
        change of a standardised coefficient over the variance of the
        outcome.

    Returns
    -------
    LassoLinearResult

    Notes
    -----
    **Plug-in penalty.** With ``p`` penalised regressors (after constants
    and duplicates are dropped) and ``gamma = 0.1 / ln(max(n, p))``,
    ``lambda = 1.1 / sqrt(n) * invnormal(1 - gamma / (2 p))``, and the
    loading of regressor ``j`` is ``sqrt(mean(x_j^2 e^2) * n / (n - s))``
    with ``x_j`` standardised, ``e`` the post-selection least-squares
    residuals and ``s`` the number of regressors in that fit, unpenalised
    ones included and the constant not. Under ``vce='iid'`` the loadings are
    equal and ``lambda`` is multiplied by the residual standard deviation
    with the same degrees of freedom. The first residuals come from least
    squares on the five penalised regressors most correlated with the
    outcome. The loop ends when the selected set repeats.

    The formula of ``lambda`` is in the Stata manual; the starting
    regression, the factor ``n / (n - s)`` and the stopping rule are not, and
    were identified from outputs of Stata 18. On the designs of the test
    suite the penalty agrees to 1e-15 and the coefficients to 1e-6. When the
    selected set alternates between two sets, Stata stops after an odd number
    of steps that it does not document; 15 is used here and a warning says
    so.

    **Grid.** Log-spaced from the smallest penalty that drops every
    penalised regressor. With unpenalised regressors the equal loadings add
    up to the number of all regressors, as in Stata.

    **Duplicates.** Columns proportional to another one are left out, the
    first in the order of ``x`` being kept. Stata drops one of the two as
    well, not always the later one; the fit is the same.

    ``vce='robust'`` describes the errors the penalty allows for. No
    standard errors are computed for a selected model: use
    :func:`statspai.rlasso_effect` or :func:`statspai.dml` for an effect.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> x = [f"x{j}" for j in range(20)]
    >>> d = pd.DataFrame(rng.normal(size=(150, 20)), columns=x)
    >>> d["y"] = 1 + d.x0 - 0.8 * d.x5 + rng.normal(size=150)
    >>> fit = sp.lasso_linear(d, "y", x)                   # selection(plugin)
    >>> fit.selected
    ['x0', 'x5']
    >>> path = sp.lasso_linear(d, "y", x, selection="none")
    >>> near = path.select(lambda_=0.2)                    # lassoselect lambda = .2
    >>> abs(near.penalty - 0.2) < 0.02
    True

    References
    ----------
    [@belloni2012sparse], [@tibshirani1996regression]
    """
    if selection not in _SELECTIONS:
        raise MethodIncompatibility(
            f"lasso_linear: selection must be one of {list(_SELECTIONS)}, "
            f"got {selection!r}.",
            recovery_hint="Cross-validation is sp.glmnet(data, y, x, rule='min').",
        )
    if vce not in ("robust", "iid"):
        raise MethodIncompatibility(
            f"lasso_linear: vce must be 'robust' or 'iid', got {vce!r}.",
            recovery_hint="Cluster loadings are in sp.rlasso(cluster=...).",
        )
    x = [x] if isinstance(x, str) else list(x)
    z = (
        []
        if unpenalized is None
        else [unpenalized] if isinstance(unpenalized, str) else list(unpenalized)
    )
    if not x:
        raise MethodIncompatibility(
            "lasso_linear: at least one penalised regressor is required."
        )
    check_columns(
        data, {"y": y, "x": x, "unpenalized": z or None}, function="lasso_linear"
    )
    x = [c for c in dict.fromkeys(x) if c not in z]
    cols = [y, *z, *x]
    require_numeric_columns(data, cols, function="lasso_linear", argument="y / x")
    df = data[cols].apply(pd.to_numeric, errors="coerce")
    df = df[np.isfinite(df.to_numpy(dtype=float)).all(axis=1)]
    if len(df) < 5:
        raise DataInsufficient("lasso_linear: fewer than five complete rows.")
    prob = _Problem(df, y, x, z, float(tol))
    if prob.omitted:
        warnings.warn(
            f"lasso_linear: {prob.omitted} left out (constant, or proportional "
            "to another regressor).",
            StatsPAIWarning,
            stacklevel=2,
        )
    info: Dict[str, Any] = {"n_dropped_rows": int(len(data) - len(df))}

    def table(lams: np.ndarray, coefs: np.ndarray) -> pd.DataFrame:
        rows = [prob.criteria(b) for b in coefs]
        return pd.DataFrame(
            {
                "lambda": lams,
                "nonzero": [r[0] for r in rows],
                "r2": [r[1] for r in rows],
                "bic": [r[2] for r in rows],
            },
            index=pd.RangeIndex(1, len(rows) + 1, name="id"),
        )

    n_iter = 0
    psi = prob.unit
    index, how, chosen = 0, selection, True
    if selection == "plugin":
        if lambda_ is not None:
            raise MethodIncompatibility(
                "lasso_linear: lambda_ is not used by selection='plugin'.",
                recovery_hint="Pass selection='none' with lambda_.",
            )
        lam, psi, b, n_iter = prob.plugin(vce == "iid")
        info["vce"] = "heteroskedastic" if vce == "robust" else "homoskedastic"
        lams, B = np.array([lam]), b[None, :]
    else:
        single = lambda_ is not None and np.ndim(lambda_) == 0
        if lambda_ is None:
            grid = prob.grid(n_lambda, lambda_min_ratio)
        else:
            grid = np.sort(np.atleast_1d(np.asarray(lambda_, dtype=float)))[::-1]
            if not (np.isfinite(grid).all() and (grid > 0).all()):
                raise MethodIncompatibility(
                    "lasso_linear: lambda_ must be positive.",
                    recovery_hint="A penalty of zero is sp.regress.",
                )
        rows: List[np.ndarray] = []
        b = np.zeros(prob.p)
        last = -np.inf
        for lam in grid:
            b = prob.lasso(float(lam), psi, b)
            rows.append(b)
            # the gain is measured after the unpenalised regressors
            r2 = prob.criteria(b)[1]
            if lambda_ is None and r2 > 0 and np.isfinite(last):
                if r2 - last < stop * r2 and np.count_nonzero(b):
                    break
            last = r2
        lams, B = grid[: len(rows)], np.array(rows)
        if selection == "bic":
            index = int(np.argmin([prob.criteria(b)[2] for b in B]))
        else:
            index = len(B) - 1
            how, chosen = ("given", True) if single else ("none", False)
    if not prob.converged:
        warnings.warn(
            "lasso_linear: coordinate descent reached its iteration cap at "
            "some penalty; raise tol or lambda_min_ratio.",
            ConvergenceWarning,
            stacklevel=2,
        )
    fits = _Fits(prob, lams, B, psi, table(lams, B), n_iter, info)
    result = fits.result(index, how, chosen)
    from ..output._lineage import attach_provenance

    attach_provenance(
        result,
        function="sp.selection.lasso_linear",
        params={"y": y, "x": x, "selection": selection, "vce": vce},
        data=data,
    )
    return result
