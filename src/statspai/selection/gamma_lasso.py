"""Gamma lasso: a path of concave penalties fitted as a sequence of lassos.

Taddy's (2017) one-step estimator paths, the method of the R package
``gamlr``. Written from the paper and the package documentation; ``gamlr``
is GPL and its source was not read. Two conventions the documentation leaves
open (the dispersion in the degrees of freedom of a Gaussian fit, and the
score that enters them once a coefficient is in the model) were found by
comparing outputs and are stated in the Notes of :func:`gamma_lasso`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy import sparse

from .._frame_input import accepts_frames
from .._input_validation import check_columns, offset_rule
from .._result_serialize import ResultProtocolMixin
from ..core._label_guard import refuses_label_columns
from ..exceptions import (
    ColumnNotFound,
    ConvergenceWarning,
    DataInsufficient,
    MethodIncompatibility,
)
from ._gamma_path import gamma_path
from ._sparse_glm import (
    FAMILIES,
    deviance,
    is_matrix,
    mean_response,
    read_frame,
    read_matrix,
)

__all__ = ["gamma_lasso", "GammaLassoResult"]

_SELECT = ("aicc", "aic", "bic", "min", "1se")


def predictor_matrix(data: Any, x: Sequence[str], function: str) -> Any:
    """The columns ``x`` of a frame, or the matrix itself, as a matrix."""
    if is_matrix(data):
        if data.shape[1] != len(x):
            raise MethodIncompatibility(
                f"{function}: the matrix has {data.shape[1]} columns, the fit "
                f"{len(x)}.",
                recovery_hint="Pass the predictors of the fit, in its order.",
            )
        return data
    absent = [c for c in x if c not in data.columns]
    if absent:
        raise ColumnNotFound.from_missing(
            absent, list(data.columns), context=f"{function} predict()"
        )
    part = data[list(x)]
    if len(x) and all(isinstance(t, pd.SparseDtype) for t in part.dtypes):
        return part.sparse.to_coo().tocsr()
    return part.to_numpy(dtype=float)


@dataclass
class GammaLassoResult(ResultProtocolMixin):
    """Fit returned by :func:`statspai.gamma_lasso`.

    Attributes
    ----------
    params : pandas.Series
        Coefficients at the selected penalty, in the units of the data.
    intercept : float
    penalty : float
        The selected ``lambda`` (the expected L1 penalty).
    path : pandas.DataFrame
        One row per penalty: ``lambda``, ``df`` (degrees of freedom, the
        intercept included), ``nonzero``, ``deviance``, ``aicc``, ``aic``,
        ``bic`` (up to the same constant), and ``cvm`` / ``cvsd`` after
        cross-validation.
    coefficients : pandas.DataFrame
        The path of the coefficients, ``intercept`` first.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> d = pd.DataFrame(rng.normal(size=(200, 4)), columns=list("abcd"))
    >>> d["y"] = 2 * d.a - d.b + rng.normal(size=200)
    >>> fit = sp.gamma_lasso(d, "y", list("abcd"), gamma=1)
    >>> isinstance(fit, sp.GammaLassoResult)
    True
    >>> fit.predict(d.head(2)).shape
    (2,)
    """

    _citation_keys = ("taddy2017onestep",)

    params: pd.Series
    intercept: float
    penalty: float
    path: pd.DataFrame
    coefficients: pd.DataFrame
    family: str
    gamma: float
    select: str
    x: List[str]
    n_obs: int
    model_info: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_nonzero(self) -> int:
        return int(np.count_nonzero(self.params.to_numpy()))

    def _row(self, select: Union[None, str, int]) -> int:
        if select is None:
            return int(self.model_info["selected"])
        if isinstance(select, (int, np.integer)):
            if not 1 <= int(select) <= len(self.path):
                raise MethodIncompatibility(
                    f"gamma_lasso: segment {select} is not on the path of "
                    f"{len(self.path)} penalties (counted from 1).",
                )
            return int(select) - 1
        return choose(self.path, str(select))

    def coef(self, select: Union[None, str, int] = None) -> pd.Series:
        """Coefficients, ``intercept`` first, at the selected penalty, at the
        one another rule picks (``'aicc'``, ``'aic'``, ``'bic'``, ``'min'``,
        ``'1se'``), or at a segment of the path counted from 1."""
        return self.coefficients.iloc[self._row(select)].rename(None)

    @accepts_frames
    def predict(
        self,
        data: Any,
        select: Union[None, str, int] = None,
        type: str = "response",
        offset: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        """Predictions for a DataFrame or a (sparse) matrix of predictors:
        the mean, or the linear index with ``type='link'``. ``offset`` is
        added to the index (a fit with an offset does not add its own)."""
        if type not in ("response", "link"):
            raise MethodIncompatibility(
                "gamma_lasso: type must be 'response' or 'link'."
            )
        b = self.coef(select).to_numpy()
        M = predictor_matrix(data, self.x, "gamma_lasso")
        eta = b[0] + np.asarray(M @ b[1:]).ravel()
        if offset is not None:
            eta = eta + np.asarray(offset, dtype=float)
        return eta if type == "link" else mean_response(eta, self.family)

    def summary(self) -> str:
        i = int(self.model_info["selected"])
        kind = "lasso" if self.gamma == 0 else f"gamma lasso (gamma = {self.gamma:g})"
        shown = self.params[self.params != 0]
        shown = shown.reindex(shown.abs().sort_values(ascending=False).index)
        lines = [
            f"{kind}, {self.family}",
            "-" * 56,
            f"Observations      : {self.n_obs}",
            f"Predictors        : {len(self.x)}",
            f"Selected penalty  : {self.penalty:.6g}  "
            f"({self.select}, segment {i + 1} of {len(self.path)})",
            f"Degrees of freedom: {float(self.path['df'].iloc[i]):.4g}",
            f"Non-zero          : {self.n_nonzero}",
            f"Intercept         : {self.intercept:.6g}",
            "",
            shown.head(20).round(6).to_string(),
        ]
        if len(shown) > 20:
            lines.append(f"... and {len(shown) - 20} more")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def plot(self, ax: Any = None) -> Any:
        """Coefficient paths against the log penalty."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(6, 4))
        ll = np.log(self.path["lambda"].to_numpy())
        B = self.coefficients.iloc[:, 1:]
        used = B.columns[(B != 0).any().to_numpy()]
        ax.plot(ll, B[used].to_numpy(), linewidth=1)
        ax.axvline(np.log(self.penalty), color="grey", linestyle="--", linewidth=1)
        ax.set_xlabel("log penalty")
        ax.set_ylabel("coefficient")
        return ax


def choose(path: pd.DataFrame, select: str) -> int:
    """Row of the path that a selection rule picks."""
    key = select.replace("cv.", "").replace("lambda.", "")
    if key not in _SELECT:
        raise MethodIncompatibility(
            f"gamma_lasso: select must be one of {list(_SELECT)}, got {select!r}.",
            recovery_hint="'aicc' is the default of R gamlr.",
        )
    if key in ("min", "1se"):
        if "cvm" not in path:
            raise MethodIncompatibility(
                f"gamma_lasso: select={select!r} needs cross-validation.",
                recovery_hint="Fit with select='min' or select='1se'.",
            )
        cvm = path["cvm"].to_numpy()
        i = int(np.argmin(cvm))
        if key == "min":
            return i
        return int(np.flatnonzero(cvm <= cvm[i] + path["cvsd"].to_numpy()[i])[0])
    return int(np.argmin(path[key].to_numpy()))


def _column_mask(names: List[str], free: Any, argument: str) -> np.ndarray:
    want = [free] if isinstance(free, str) else list(free)
    unknown = [c for c in want if c not in names]
    if unknown:
        raise ColumnNotFound.from_missing(
            unknown, names, context=f"gamma_lasso {argument}"
        )
    return np.isin(np.asarray(names, dtype=object), want)


@refuses_label_columns("x")
@offset_rule("gamma_lasso", offsets=("offset",), rows=("y", "foldid"))
def gamma_lasso(
    data: Any,
    y: Any,
    x: Optional[Sequence[str]] = None,
    *,
    gamma: float = 0.0,
    family: str = "gaussian",
    select: str = "aicc",
    lambda_: Union[None, float, Sequence[float]] = None,
    n_lambda: int = 100,
    lambda_min_ratio: float = 0.01,
    free: Optional[Sequence[str]] = None,
    penalty_factor: Optional[Sequence[float]] = None,
    standardize: bool = True,
    offset: Union[None, str, Sequence[float]] = None,
    n_folds: int = 5,
    foldid: Union[None, str, Sequence[int]] = None,
    seed: Optional[int] = None,
    tol: float = 1e-10,
    max_iter: int = 100_000,
) -> GammaLassoResult:
    """Gamma lasso: a regularisation path with diminishing bias.

    Along a decreasing path of penalties, each fit is a lasso whose weights
    come from the previous one: a predictor that already has a large
    coefficient is penalised less, so strong signals are shrunk little and
    weak ones still drop out. ``gamma = 0`` is the lasso. R equivalent:
    ``gamlr::gamlr`` and ``gamlr::cv.gamlr``.

    Parameters
    ----------
    data : pandas.DataFrame, numpy array or scipy sparse matrix
        With a DataFrame, rows with a missing value are dropped and sparse
        columns are kept sparse. With a matrix (one column per predictor)
        pass the outcome as a vector.
    y : str or array
        Outcome: a column name with a DataFrame, a vector with a matrix. For
        ``family='binomial'`` values in ``[0, 1]``, for ``'poisson'``
        non-negative counts.
    x : sequence of str, optional
        Predictors. Required with a DataFrame; with a matrix the names of
        its columns (default ``x0, x1, ...``).
    gamma : float, default 0
        Concavity of the penalty. 0 is the lasso; 1 to 10 are common.
    family : {'gaussian', 'binomial', 'poisson'}, default 'gaussian'
    select : {'aicc', 'aic', 'bic', 'min', '1se'}, default 'aicc'
        Rule for the reported penalty: the corrected AIC, AIC, BIC, the
        smallest cross-validated deviance, or the largest penalty within one
        standard error of it. The last two run ``n_folds``-fold
        cross-validation.
    lambda_ : float or sequence of float, optional
        Penalties to fit instead of the default path. With ``gamma > 0`` the
        fit at a penalty depends on the penalties before it.
    n_lambda : int, default 100
    lambda_min_ratio : float, default 0.01
        Last over first penalty of the default path.
    free : sequence of str, optional
        Predictors that are not penalised.
    penalty_factor : sequence of float, optional
        Multiplier of the penalty of each predictor (``gamlr`` ``varweight``),
        used as given.
    standardize : bool, default True
        Multiply the penalty of each predictor by its standard deviation
        (divisor ``n``).
    offset : str or array, optional
        Known term of the linear index (a column or a vector).
    n_folds : int, default 5
    foldid : str or sequence of int, optional
        Fold of each row. Without it folds are drawn with ``seed``.
    seed : int, optional
    tol : float, default 1e-10
        Convergence threshold, on the change of the linear index in standard
        deviations. ``gamlr`` stops at ``1e-7`` of the null deviance.
    max_iter : int, default 100000

    Returns
    -------
    GammaLassoResult

    Notes
    -----
    Fit ``t`` minimises ``-loglik / n + lambda_t sum_j w_j s_j |b_j|`` with
    ``s_j`` the standard deviation of predictor ``j`` and
    ``w_j = 1 / (1 + gamma |b_j|)`` at the coefficient of fit ``t - 1``, in
    the units of the data. Rescaling a predictor therefore changes the fit
    when ``gamma > 0``, as it does in ``gamlr``.

    **Degrees of freedom.** For the lasso the number of non-zero
    coefficients plus one. For ``gamma > 0``, one plus the sum over
    predictors of the probability that a Gamma variable with shape
    ``n lambda / (gamma phi)`` and scale ``gamma`` is below
    ``n |g_j| / (s_j phi)``, where ``g_j`` is the score of the predictor the
    last time its coefficient was zero and ``phi`` is ``RSS / n`` for a
    Gaussian outcome and 1 otherwise. Free predictors count one each.

    **Information criteria.** ``aicc = -2 log L + 2 d n / (n - d - 1)`` with
    ``d`` those degrees of freedom [@hurvich1989regression]; ``-2 log L`` is
    ``n log(RSS / n)`` for a Gaussian outcome and the deviance otherwise.

    **Cross-validation.** Every fold is fitted on the penalties of the full
    sample; ``cvm`` is the average over folds of the mean deviance of the
    left-out rows and ``cvsd`` the standard deviation over the ``K`` folds
    divided by ``sqrt(K - 1)``, as in ``gamlr``.

    For the lasso with the conventions of ``glmnet`` use
    :func:`statspai.glmnet`.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> x = [f"x{j}" for j in range(30)]
    >>> d = pd.DataFrame(rng.normal(size=(300, 30)), columns=x)
    >>> d["y"] = 2 * d.x0 - d.x1 + rng.normal(size=300)
    >>> lasso = sp.gamma_lasso(d, "y", x)
    >>> concave = sp.gamma_lasso(d, "y", x, gamma=5)
    >>> concave.n_nonzero <= lasso.n_nonzero
    True
    >>> bool(abs(concave.params["x0"] - 2) < 0.2)
    True

    References
    ----------
    [@taddy2017onestep], [@hurvich1989regression]
    """
    if family not in FAMILIES:
        raise MethodIncompatibility(
            f"gamma_lasso: family must be one of {list(FAMILIES)}, got {family!r}.",
            recovery_hint="Use sp.dmr for a multinomial outcome.",
        )
    if select not in _SELECT:
        raise MethodIncompatibility(
            f"gamma_lasso: select must be one of {list(_SELECT)}, got {select!r}.",
            recovery_hint="'aicc' is the default of R gamlr.",
        )
    if not (np.isfinite(gamma) and gamma >= 0):
        raise MethodIncompatibility("gamma_lasso: gamma must be non-negative.")

    def vector(value: Any, what: str) -> np.ndarray:
        """A per-row argument: a column name or a vector over all rows."""
        raw = data[value].to_numpy() if isinstance(value, str) else np.asarray(value)
        if raw.ndim != 1 or len(raw) != len(keep):
            raise MethodIncompatibility(
                f"gamma_lasso: {what} needs one value per row ({len(keep)}).",
                recovery_hint="Pass a column name or an aligned vector.",
            )
        return np.asarray(raw[keep])

    if is_matrix(data):
        d, yv, keep = read_matrix(data, y, x, "gamma_lasso")
    else:
        if x is None:
            raise MethodIncompatibility(
                "gamma_lasso: x (the predictor names) is required with a " "DataFrame.",
                recovery_hint="Pass x=[...].",
            )
        x = [x] if isinstance(x, str) else list(x)
        extra = [c for c in (offset, foldid) if isinstance(c, str)]
        check_columns(data, {"y": y, "x": x}, function="gamma_lasso")
        if extra:
            check_columns(data, {"offset / foldid": extra}, function="gamma_lasso")
        d, keep = read_frame(data, [y, *x, *extra], x, "gamma_lasso")
        yv = data.loc[keep, y].to_numpy(dtype=float)
    _check_outcome(yv, family)
    off = None if offset is None else vector(offset, "offset").astype(float)
    if penalty_factor is None:
        pf = np.ones(d.p)
    else:
        pf = np.asarray(penalty_factor, dtype=float).ravel()
        if len(pf) != d.p or not np.isfinite(pf).all() or (pf < 0).any():
            raise MethodIncompatibility(
                f"gamma_lasso: penalty_factor needs {d.p} finite non-negative "
                "values.",
                recovery_hint="One multiplier per predictor, in the order of x.",
            )
    if free is not None:
        pf = np.where(_column_mask(d.names, free, "free"), 0.0, pf)
    grid = None
    if lambda_ is not None:
        grid = np.sort(np.atleast_1d(np.asarray(lambda_, dtype=float)))[::-1]
        if not np.isfinite(grid).all() or (grid < 0).any():
            raise MethodIncompatibility("gamma_lasso: lambda_ must be non-negative.")

    def path_of(design: Any, yy: np.ndarray, oo: Any, lams: Any) -> Any:
        return gamma_path(
            design,
            yy,
            family,
            float(gamma),
            pf,
            lambdas=lams,
            n_lambda=n_lambda,
            ratio=float(lambda_min_ratio),
            standardize=standardize,
            offset=oo,
            tol=tol,
            max_iter=max_iter,
        )

    fit = path_of(d, yv, off, grid)
    table = pd.DataFrame(
        {
            "lambda": fit.lambdas,
            "df": fit.df,
            "nonzero": (fit.beta != 0).sum(axis=1),
            "deviance": fit.deviance,
            **{k: fit.criterion(k) for k in ("aicc", "aic", "bic")},
        },
        index=pd.RangeIndex(1, len(fit.lambdas) + 1, name="segment"),
    )
    converged = fit.converged
    if select in ("min", "1se"):
        if foldid is None:
            rng = np.random.default_rng(seed)
            folds = rng.permutation(np.arange(d.n) % int(n_folds))
        else:
            folds = pd.factorize(vector(foldid, "foldid"), sort=True)[0]
        K = int(folds.max()) + 1
        if K < 2:
            raise MethodIncompatibility(
                "gamma_lasso: cross-validation needs at least two folds."
            )
        err = np.empty((K, len(fit.lambdas)))
        for k in range(K):
            held = folds == k
            _check_outcome(yv[~held], family)
            part = path_of(
                d.rows(~held),
                yv[~held],
                None if off is None else off[~held],
                fit.lambdas,
            )
            converged = converged and part.converged
            rows = d.csc[np.flatnonzero(held)]
            for t in range(len(fit.lambdas)):
                eta = part.a0[t] + rows @ part.beta[t]
                if off is not None:
                    eta = eta + off[held]
                err[k, t] = deviance(yv[held], eta, family) / held.sum()
        table["cvm"] = err.mean(axis=0)
        table["cvsd"] = err.std(axis=0, ddof=1) / np.sqrt(K - 1)
    if not converged:
        warnings.warn(
            "gamma_lasso: coordinate descent did not converge at some penalty; "
            "raise max_iter or lambda_min_ratio.",
            ConvergenceWarning,
            stacklevel=2,
        )
    i = choose(table, select)
    coefs = pd.DataFrame(
        np.column_stack([fit.a0, fit.beta]),
        columns=["intercept", *d.names],
        index=table.index,
    )
    result = GammaLassoResult(
        params=pd.Series(fit.beta[i], index=d.names),
        intercept=float(fit.a0[i]),
        penalty=float(fit.lambdas[i]),
        path=table,
        coefficients=coefs,
        family=family,
        gamma=float(gamma),
        select=select,
        x=list(d.names),
        n_obs=int(d.n),
        model_info={
            "selected": i,
            "converged": bool(converged),
            "penalty_factor": pf,
            "standardize": bool(standardize),
            "sparse": bool(sparse.issparse(data)),
        },
    )
    if isinstance(data, pd.DataFrame):
        from ..output._lineage import attach_provenance

        attach_provenance(
            result,
            function="sp.selection.gamma_lasso",
            params={"y": y, "family": family, "gamma": gamma, "select": select},
            data=data,
        )
    return result


def _check_outcome(y: np.ndarray, family: str) -> None:
    if family == "binomial" and ((y < 0) | (y > 1)).any():
        raise MethodIncompatibility(
            "gamma_lasso: a binomial outcome must lie in [0, 1].",
            recovery_hint="Recode the outcome to 0/1.",
        )
    if family == "poisson" and (y < 0).any():
        raise MethodIncompatibility("gamma_lasso: a Poisson outcome is negative.")
    if len(y) < 3 or np.ptp(y) == 0:
        raise DataInsufficient(
            "gamma_lasso: the outcome does not vary (in the sample or in a "
            "training fold).",
            recovery_hint="There is nothing to fit.",
        )
