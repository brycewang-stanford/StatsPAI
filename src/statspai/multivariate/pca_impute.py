"""``sp.pca_impute``: missing cells filled in from a low-rank approximation
(matrix completion by iterated principal components)."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._input_validation import check_columns
from .._result_serialize import ResultProtocolMixin
from ..exceptions import ConvergenceWarning, DataInsufficient, MethodIncompatibility

__all__ = ["pca_impute", "PCAImputeResult"]


def _low_rank(
    Z: np.ndarray, rank: int, penalty: float, recenter: bool = False
) -> Tuple[np.ndarray, float]:
    """Best approximation of ``Z`` of at most ``rank`` with its singular
    values reduced by ``penalty``, and their sum; with ``recenter`` plus a
    mean per column."""
    if recenter:
        mean = Z.mean(axis=0)
        M, nuclear = _low_rank(Z - mean, rank, penalty)
        return M + mean, nuclear
    tall = Z.shape[0] >= Z.shape[1]
    G = Z.T @ Z if tall else Z @ Z.T
    value, vector = np.linalg.eigh(G)
    d = np.sqrt(np.maximum(value[::-1][:rank], 0.0))
    V = vector[:, ::-1][:, :rank]
    keep = np.maximum(d - penalty, 0.0)
    factor = np.divide(keep, d, out=np.zeros_like(d), where=d > 0)
    out = ((Z @ V) * factor) @ V.T if tall else (V * factor) @ (V.T @ Z)
    return out, float(keep.sum())


def _complete(
    Z: np.ndarray,
    seen: np.ndarray,
    rank: int,
    penalty: float,
    tol: float,
    max_iter: int,
    recenter: bool,
) -> Tuple[np.ndarray, int, bool, float]:
    """Iterates between the low-rank fit and the missing cells, with squared
    extrapolation when that lowers the objective."""
    gap = ~seen
    X = np.where(seen, Z, 0.0)
    target = X[seen]
    size = max(float(target @ target), 1e-300)

    def once(v: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray]:
        X[gap] = v
        M, nuclear = _low_rank(X, rank, penalty, recenter)
        r = M[seen] - target
        return M[gap], 0.5 * float(r @ r) + penalty * nuclear, M

    v = np.zeros(int(gap.sum()))
    v1, loss, M = once(v)
    for it in range(1, max_iter + 1):
        v2, loss1, M = once(v1)
        step = v2 - v1
        if float(step @ step) <= tol**2 * size:
            return M, it, True, loss1
        first = v1 - v
        second = step - first
        bend = float(second @ second)
        a = np.sqrt(float(first @ first) / bend) if bend > 0 else 1.0
        if a > 1.0:
            jump = v + 2 * a * first + a**2 * second
            w, loss2, M2 = once(jump)
            if np.isfinite(loss2) and loss2 <= loss1:
                v, v1, loss, M = jump, w, loss2, M2
                continue
        v, v1, loss = v1, v2, loss1
    return M, max_iter, False, loss


@dataclass(repr=False)
class PCAImputeResult(ResultProtocolMixin):
    """Result of :func:`statspai.pca_impute`.

    Attributes
    ----------
    completed : pandas.DataFrame
        The variables with the missing cells filled in. Observed cells are
        not changed.
    n_components : int
        Rank of the approximation.
    loadings, scores : pandas.DataFrame
        Components of the approximation, on the standardised scale.
    cv : pandas.DataFrame or None
        Held-out error of each setting tried.
    n_imputed : int
        Cells filled in.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> f = np.linspace(-1, 1, 30)
    >>> d = pd.DataFrame({"a": f, "b": 2 * f + 1, "c": -f})
    >>> d.loc[3, "b"] = np.nan
    >>> fit = sp.pca_impute(d, n_components=1, recenter=True)
    >>> bool(abs(fit.completed.loc[3, "b"] - (2 * f[3] + 1)) < 1e-4)
    True
    """

    _citation_keys = ("troyanskaya2001missing", "mazumder2010spectral")

    completed: pd.DataFrame
    fitted: pd.DataFrame
    n_components: int
    penalty: float
    loadings: pd.DataFrame
    scores: pd.DataFrame
    cv: Optional[pd.DataFrame]
    n_obs: int
    n_imputed: int
    converged: bool
    n_iter: int
    objective: float
    missing: pd.Series
    model_info: Dict[str, Any] = field(default_factory=dict)

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """The loadings, or the cross-validation table when there is one."""
        return self.loadings if self.cv is None else self.cv

    def summary(self) -> str:
        cells = self.n_obs * len(self.completed.columns)
        lines = [
            "Matrix completion by principal components",
            "-" * 60,
            f"Rows              : {self.n_obs}",
            f"Variables         : {len(self.completed.columns)}",
            f"Cells imputed     : {self.n_imputed} ({self.n_imputed / cells:.1%})",
            f"Components        : {self.n_components}",
            f"Penalty           : {self.penalty:g}",
            f"Iterations        : {self.n_iter}",
        ]
        if self.cv is not None:
            table = self.cv.to_string(index=False, float_format=lambda v: f"{v:.5g}")
            lines += ["", "Error on held-out cells (standardised units)", table]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


def pca_impute(
    data: Any,
    variables: Optional[Sequence[str]] = None,
    *,
    n_components: Union[int, Sequence[int]] = 2,
    penalty: Union[float, Sequence[float]] = 0.0,
    center: bool = True,
    scale: bool = True,
    recenter: bool = False,
    n_folds: int = 5,
    tol: float = 1e-8,
    max_iter: int = 2000,
    seed: Optional[int] = 0,
) -> PCAImputeResult:
    """Fill in missing values by iterated principal components.

    Starts from the column means, computes the leading components of the
    completed table, replaces the missing cells by their approximation, and
    repeats until nothing moves [@troyanskaya2001missing]. With a positive
    ``penalty`` the singular values are shrunk as well, the soft-impute
    algorithm of [@mazumder2010spectral]. R equivalent:
    ``softImpute::softImpute(type = "svd")``.

    Parameters
    ----------
    data : pandas.DataFrame
    variables : sequence of str, optional
        Numeric columns to use; by default all numeric columns.
    n_components : int or sequence of int, default 2
        Rank of the approximation. From several values the one with the
        smallest error on held-out cells is used.
    penalty : float or sequence of float, default 0
        Amount taken off every singular value (``lambda`` in ``softImpute``),
        in the units of the standardised table. Several values are compared
        in the same way.
    center, scale : bool, default True
        Subtract the mean of the observed values of each column and divide by
        their standard deviation (divisor ``n - 1``) first. ``softImpute``
        does neither unless the table went through ``biScale``.
    recenter : bool, default False
        Estimate the column means again from the completed table at every
        step instead of keeping those of the observed cells. The fit is then
        a mean per column plus components, estimated together, as in
        ``missMDA::imputePCA(method = "EM")``; better when many cells are missing.
    n_folds : int, default 5
        Parts into which the observed cells are divided to compare settings.
    tol : float, default 1e-8
        Stop when the imputed cells move by less than this relative to the
        norm of the observed ones. The comparison of settings stops at
        ``1e-5``.
    max_iter : int, default 2000
    seed : int, default 0
        Draws the folds.

    Returns
    -------
    PCAImputeResult
        ``completed`` holds the filled table.

    Notes
    -----
    The minimised function is half the sum of squared errors over the
    observed cells plus ``penalty`` times the sum of the singular values of
    the approximation. Without a penalty there can be several local minima;
    the one reached from the column means is reported.

    This is a single imputation: the filled cells carry no noise. Use it to
    predict the cells or to compute components, not to run a regression as if
    they had been observed, which would give standard errors that are too
    small. A cell that is missing because of its own value (top incomes, for
    instance) is not recovered by this or any method that uses the observed
    cells only.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> F = rng.normal(size=(60, 2)) @ rng.normal(size=(2, 6))
    >>> full = pd.DataFrame(F, columns=list("abcdef"))
    >>> holes = full.mask(rng.random(F.shape) < 0.1)
    >>> fit = sp.pca_impute(holes, n_components=[1, 2, 3], recenter=True)
    >>> fit.n_components >= 2
    True
    >>> bool(np.abs(fit.completed - full).to_numpy().max() < 0.05)
    True

    References
    ----------
    [@troyanskaya2001missing], [@mazumder2010spectral]
    """
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            "pca_impute: data must be a DataFrame.",
            recovery_hint="Pass pd.DataFrame(values, columns=names).",
        )
    if variables is None:
        names = [c for c in data.columns if pd.api.types.is_numeric_dtype(data[c])]
    else:
        names = [variables] if isinstance(variables, str) else list(variables)
        check_columns(data, {"variables": names}, function="pca_impute")
        text = [c for c in names if not pd.api.types.is_numeric_dtype(data[c])]
        if text:
            raise MethodIncompatibility(
                f"pca_impute: {text[:5]} are not numeric.",
                recovery_hint="Turn categories into 0/1 columns first.",
            )
    if len(names) < 2:
        raise MethodIncompatibility("pca_impute: at least two numeric columns.")
    X = data[names].to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(X).any():
        raise MethodIncompatibility("pca_impute: the data hold infinite values.")
    seen = ~np.isnan(X)
    n, p = X.shape
    ranks = sorted({int(k) for k in np.atleast_1d(np.asarray(n_components))})
    lambdas = sorted({float(v) for v in np.atleast_1d(np.asarray(penalty))})
    if ranks[0] < 1 or ranks[-1] >= min(n, p):
        raise MethodIncompatibility(
            f"pca_impute: n_components must lie between 1 and {min(n, p) - 1}, got "
            f"{ranks}.",
            recovery_hint="With as many components as variables every filling fits.",
        )
    if not lambdas[0] >= 0:
        raise MethodIncompatibility("pca_impute: penalty must not be negative.")
    if not 2 <= int(n_folds):
        raise MethodIncompatibility("pca_impute: n_folds must be at least 2.")

    def solve(
        use: np.ndarray, rank: int, lam: float, stop: float = tol
    ) -> Tuple[Any, ...]:
        count = use.sum(axis=0)
        if count.min() < 2:
            bad = [names[j] for j in np.flatnonzero(count < 2)]
            raise DataInsufficient(
                f"pca_impute: fewer than two observed values in {bad[:5]}.",
                recovery_hint="Leave those columns out of variables=.",
            )
        W = np.where(use, X, 0.0)
        mean = W.sum(axis=0) / count if center else np.zeros(p)
        dev = np.where(use, X - mean, 0.0)
        sd = np.ones(p)
        if scale:
            own = W.sum(axis=0) / count
            spread = np.where(use, X - own, 0.0)
            sd = np.sqrt((spread**2).sum(axis=0) / (count - 1))
            size = np.sqrt((W**2).sum(axis=0) / count)
            flat = ~(sd > 1e-12 * size)
            if flat.any():
                bad = [names[j] for j in np.flatnonzero(flat)]
                raise MethodIncompatibility(
                    f"pca_impute: {bad[:5]} do not vary.",
                    recovery_hint="Leave them out, or pass scale=False.",
                )
        out = _complete(dev / sd, use, rank, lam, stop, int(max_iter), recenter)
        return out, mean, sd

    table = None
    settings = [(k, lam) for lam in lambdas for k in ranks]
    if len(settings) > 1:
        rng = np.random.default_rng(seed)
        cells = np.flatnonzero(seen.ravel())
        fold = np.full(seen.size, -1)
        fold[rng.permutation(cells)] = np.arange(len(cells)) % int(n_folds)
        fold = fold.reshape(seen.shape)
        spread = np.nanstd(X, axis=0, ddof=1) if scale else np.ones(p)
        loss = np.zeros(len(settings))
        for f in range(int(n_folds)):
            out = fold == f
            for i, (k, lam) in enumerate(settings):
                (M, _, _, _), mean, sd = solve(seen & ~out, k, lam, max(tol, 1e-5))
                error = ((X - (mean + M * sd)) / spread)[out]
                loss[i] += float(error @ error)
        table = pd.DataFrame(
            {
                "n_components": [s[0] for s in settings],
                "penalty": [s[1] for s in settings],
                "cv_error": loss / len(cells),
            }
        )
        settings = [settings[int(loss.argmin())]]
    k, lam = settings[0]
    (M, it, done, objective), mean, sd = solve(seen, k, lam)
    if not done:
        warnings.warn(
            f"pca_impute: no convergence in {max_iter} iterations.",
            ConvergenceWarning,
            stacklevel=2,
        )
    fitted = mean + M * sd
    core = M - M.mean(axis=0) if recenter else M
    U, d, Vt = np.linalg.svd(core, full_matrices=False)
    U, d, Vt = U[:, :k], d[:k], Vt[:k]
    sign = np.where(Vt[np.arange(k), np.abs(Vt).argmax(axis=1)] < 0, -1.0, 1.0)
    labels = [f"PC{j + 1}" for j in range(k)]
    index: Any = data.index
    columns: List[Any] = names
    return PCAImputeResult(
        completed=pd.DataFrame(np.where(seen, X, fitted), index=index, columns=columns),
        fitted=pd.DataFrame(fitted, index=index, columns=columns),
        n_components=k,
        penalty=lam,
        loadings=pd.DataFrame(Vt.T * sign, index=names, columns=labels),
        scores=pd.DataFrame(U * d * sign, index=index, columns=labels),
        cv=table,
        n_obs=n,
        n_imputed=int((~seen).sum()),
        converged=done,
        n_iter=it,
        objective=objective,
        missing=pd.Series((~seen).sum(axis=0), index=names, name="missing"),
        model_info={
            "center": center,
            "scale": scale,
            "recenter": recenter,
            "seed": seed,
        },
    )
