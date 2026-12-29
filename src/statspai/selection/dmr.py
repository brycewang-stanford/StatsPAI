"""Distributed multinomial regression and the MNIR projection.

Taddy (2015) replaces a multinomial logit with many categories (the words of
a vocabulary, say) by one Poisson regression per category, with the log of
the row total as a fixed offset; each is a gamma-lasso path with its own
penalty. R equivalents: ``distrom::dmr`` and ``textir::srproj``. Written
from the papers and the package documentation.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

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
from ._glmnet_multinomial import probabilities
from ._sparse_glm import Design, is_matrix, matrix_names, read_frame

__all__ = ["dmr", "DMRResult"]

_SELECT = ("aicc", "aic", "bic")


@dataclass
class DMRResult(ResultProtocolMixin):
    """Fit returned by :func:`statspai.dmr`.

    Attributes
    ----------
    params : pandas.DataFrame
        Coefficients, one row per category and one column per covariate.
    intercept : pandas.Series
        One per category.
    penalty : pandas.Series
        Penalty selected for each category.
    df : pandas.Series
        Degrees of freedom of each category's fit.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> v = rng.normal(size=80)
    >>> P = np.exp(np.outer(v, [0.0, 1.0, -1.0])); P /= P.sum(1, keepdims=True)
    >>> C = np.array([rng.multinomial(30, p) for p in P])
    >>> d = pd.DataFrame(C, columns=["tax", "war", "jobs"]).assign(gop=v)
    >>> fit = sp.dmr(d, ["tax", "war", "jobs"], ["gop"])
    >>> fit.params.shape
    (3, 1)
    >>> fit.project(d).columns.tolist()
    ['gop', 'm']
    """

    _citation_keys = ("taddy2015distributed", "taddy2013multinomial")

    params: pd.DataFrame
    intercept: pd.Series
    penalty: pd.Series
    df: pd.Series
    gamma: float
    select: str
    x: List[str]
    categories: List[Any]
    n_obs: int
    n_cells: int
    model_info: Dict[str, Any] = field(default_factory=dict)

    def coef(self) -> pd.DataFrame:
        """Intercepts and coefficients, one row per category."""
        return pd.concat([self.intercept.rename("intercept"), self.params], axis=1)

    @accepts_frames
    def predict(self, data: Any, type: str = "response") -> Any:
        """For new covariates: multinomial probabilities of the categories
        (``type='response'``), linear indices (``'link'``) or the most
        likely category (``'class'``)."""
        from .gamma_lasso import predictor_matrix

        if type not in ("response", "link", "class"):
            raise MethodIncompatibility(
                "dmr: type must be 'response', 'link' or 'class'."
            )
        M = predictor_matrix(data, self.x, "dmr")
        eta = self.intercept.to_numpy() + np.asarray(M @ self.params.to_numpy().T)
        if type == "class":
            return np.asarray(self.categories)[eta.argmax(axis=1)]
        out = eta if type == "link" else probabilities(eta)
        index = data.index if isinstance(data, pd.DataFrame) else None
        return pd.DataFrame(out, columns=self.categories, index=index)

    def project(self, counts: Any, x: Optional[Sequence[str]] = None) -> pd.DataFrame:
        """The sufficient-reduction scores of multinomial inverse regression:
        ``z_i = C_i' b_j / m_i`` for each covariate ``j`` (or those in ``x``)
        and the row total ``m`` (``textir::srproj``). ``counts`` is a
        DataFrame holding the categories as columns, or a matrix of counts in
        their order. Regress a covariate on its ``z`` and ``m`` to predict it
        from the counts. A row without counts has ``z = 0``."""
        names = list(self.x) if x is None else [x] if isinstance(x, str) else list(x)
        unknown = [c for c in names if c not in self.x]
        if unknown:
            raise ColumnNotFound.from_missing(unknown, self.x, context="dmr project()")
        index = None
        if isinstance(counts, pd.DataFrame):
            absent = [c for c in self.categories if c not in counts.columns]
            if absent:
                raise ColumnNotFound.from_missing(
                    absent, list(counts.columns), context="dmr project()"
                )
            index = counts.index
            C: Any = counts[self.categories].to_numpy(dtype=float)
        else:
            C = counts if sparse.issparse(counts) else np.asarray(counts, dtype=float)
        if C.shape[1] != len(self.categories):
            raise MethodIncompatibility(
                f"dmr: counts has {C.shape[1]} columns, the fit has "
                f"{len(self.categories)} categories.",
                recovery_hint="Pass the categories of the fit, in its order.",
            )
        m = np.asarray(C.sum(axis=1), dtype=float).ravel()
        Z = np.asarray(C @ self.params[names].to_numpy())
        Z = Z / np.where(m > 0, m, 1.0)[:, None]
        return pd.DataFrame(Z, columns=names, index=index).assign(m=m)

    def summary(self) -> str:
        nz = (self.params != 0).sum()
        lines = [
            f"Distributed multinomial regression (gamma = {self.gamma:g})",
            "-" * 56,
            f"Observations      : {self.n_obs}"
            + (f" in {self.n_cells} cells" if self.n_cells != self.n_obs else ""),
            f"Categories        : {len(self.categories)}",
            f"Penalty selection : {self.select}, one per category",
            "",
            "Covariate: categories with a non-zero coefficient, extremes",
        ]
        for c in self.x[:20]:
            b = self.params[c].sort_values()
            ends = ""
            if nz[c]:
                ends = f"  low {b.index[0]} ({b.iloc[0]:.3g})"
                ends += f", high {b.index[-1]} ({b.iloc[-1]:.3g})"
            lines.append(f"  {c}: {int(nz[c])}{ends}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


def _read_counts(
    data: Any, counts: Any, function: str
) -> Tuple[Any, List[Any], Optional[List[str]]]:
    """``(count matrix over all rows, category labels, columns read)``."""
    if isinstance(counts, str):
        check_columns(data, {"counts": counts}, function=function)
        col = data[counts]
        if pd.api.types.is_float_dtype(col) and col.nunique() > 100:
            raise MethodIncompatibility(
                f"{function}: {counts!r} looks continuous; counts must be the "
                "columns of counts or one categorical column.",
            )
        codes, labels = pd.factorize(col, sort=True)
        if isinstance(col.dtype, pd.CategoricalDtype):
            used = col.cat.remove_unused_categories()
            codes, labels = used.cat.codes.to_numpy(), used.cat.categories
        ok = codes >= 0
        M = sparse.csc_matrix(
            (np.ones(ok.sum()), (np.flatnonzero(ok), codes[ok])),
            shape=(len(col), len(labels)),
        )
        return M, list(labels), [counts]
    if isinstance(counts, pd.DataFrame):
        if all(isinstance(t, pd.SparseDtype) for t in counts.dtypes):
            return counts.sparse.to_coo().tocsc(), list(counts.columns), None
        return counts.to_numpy(dtype=float), list(counts.columns), None
    if sparse.issparse(counts) or isinstance(counts, np.ndarray):
        return counts, list(range(counts.shape[1])), None
    names = list(counts)
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            f"{function}: with a matrix of covariates, counts must be a matrix too."
        )
    check_columns(data, {"counts": names}, function=function)
    text = [c for c in names if not pd.api.types.is_numeric_dtype(data[c])]
    if text:
        raise MethodIncompatibility(
            f"{function}: {text[:5]} do not hold numbers.",
            recovery_hint="Pass counts='column' for one categorical column.",
        )
    return data[names].to_numpy(dtype=float), names, names


def _collapse(d: Design, C: Any, bins: int) -> Tuple[Design, Any]:
    """Add up the counts of rows whose covariates fall in the same quantile
    bins; the covariates of a cell are the means of its rows."""
    V = d.csc.toarray()
    keys = np.empty(V.shape, dtype=np.int64)
    for j in range(V.shape[1]):
        levels, code = np.unique(V[:, j], return_inverse=True)
        edges = np.unique(np.quantile(V[:, j], np.linspace(0, 1, int(bins) + 1)))
        if len(levels) > bins and len(edges) > 2:
            # right-closed intervals, the first one closed on both sides
            code = np.searchsorted(edges[1:-1], V[:, j], side="left")
        keys[:, j] = code
    _, cell = np.unique(keys, axis=0, return_inverse=True)
    cell = np.asarray(cell).ravel()
    size = np.bincount(cell).astype(float)
    S = sparse.csr_matrix(
        (np.ones(len(cell)), (cell, np.arange(len(cell)))),
        shape=(len(size), len(cell)),
    )
    return Design((S @ V) / size[:, None], d.names), sparse.csc_matrix(S @ C)


@refuses_label_columns("x")
@offset_rule("dmr", offsets=("offset",), rows=("counts",))
def dmr(
    data: Any,
    counts: Any,
    x: Optional[Sequence[str]] = None,
    *,
    gamma: float = 0.0,
    select: str = "aicc",
    offset: Union[None, str, Sequence[float]] = None,
    bins: Optional[int] = None,
    n_lambda: int = 100,
    lambda_min_ratio: float = 0.01,
    free: Optional[Sequence[str]] = None,
    standardize: bool = True,
    tol: float = 1e-8,
    max_iter: int = 100_000,
) -> DMRResult:
    """Distributed multinomial regression: many categories, sparse effects.

    A multinomial logit for the counts ``C_i1 ... C_iK`` of ``K`` categories
    given covariates, estimated as ``K`` separate Poisson regressions with
    the log of the row total as offset [@taddy2015distributed]. Each is a
    gamma-lasso path with a penalty of its own, so the cost grows linearly
    with the number of categories and categories can be fitted apart. R
    equivalent: ``distrom::dmr``.

    Parameters
    ----------
    data : pandas.DataFrame, numpy array or scipy sparse matrix
        The covariates: a DataFrame with the columns ``x``, or a matrix.
    counts : list of str, str, or matrix
        The outcome: the count columns of ``data``, the name of one
        categorical column (each row then counts one), or a separate
        DataFrame or (sparse) matrix of counts with one row per row of
        ``data``.
    x : sequence of str, optional
        Covariates. Required with a DataFrame.
    gamma : float, default 0
        Concavity of the penalty, see :func:`statspai.gamma_lasso`.
    select : {'aicc', 'aic', 'bic'}, default 'aicc'
        Criterion that picks the penalty of each category.
    offset : str or array, optional
        Replaces the log row total as the fixed effect of each observation.
        Not combined with ``bins``.
    bins : int, optional
        Add up rows whose covariates fall in the same quantile bins (this
        many for each covariate) before fitting. Sums of multinomial counts
        with equal probabilities are multinomial, so little is lost, and the
        fit costs the number of cells.
    n_lambda : int, default 100
    lambda_min_ratio : float, default 0.01
    free : sequence of str, optional
        Covariates that are not penalised.
    standardize : bool, default True
    tol : float, default 1e-8
    max_iter : int, default 100000

    Returns
    -------
    DMRResult

    Notes
    -----
    The intercepts and coefficients are those of the Poisson regressions.
    Multinomial probabilities follow from them by normalising
    ``exp(a_k + x'b_k)`` across the categories; adding the same vector to all
    categories changes none of them. Because every category is penalised on
    its own, the estimates differ from a multinomial logit with one penalty
    (``sp.glmnet(family="multinomial")``).

    ``fit.project(counts)`` gives the projection of multinomial inverse
    regression [@taddy2013multinomial]: the part of the counts that carries
    the information about a covariate, for a low-dimensional regression of
    the covariate on the text.

    A category that never occurs, or a covariate that is constant, gets zero
    coefficients. Rows with a missing value or without any count are dropped.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> v = rng.normal(size=200)
    >>> B = np.array([0.0, 0.8, -0.8, 0.0])
    >>> P = np.exp(np.outer(v, B)); P /= P.sum(axis=1, keepdims=True)
    >>> words = ["the", "tax", "jobs", "and"]
    >>> d = pd.DataFrame([rng.multinomial(50, p) for p in P], columns=words)
    >>> fit = sp.dmr(d.assign(ideology=v), words, ["ideology"])
    >>> b = fit.params["ideology"]
    >>> bool(b["tax"] > 0.3 and b["jobs"] < -0.3)
    True

    References
    ----------
    [@taddy2015distributed], [@taddy2013multinomial], [@taddy2017onestep]
    """
    if select not in _SELECT:
        raise MethodIncompatibility(
            f"dmr: select must be one of {list(_SELECT)}, got {select!r}.",
            recovery_hint="'aicc' is the default of R distrom.",
        )
    if not (np.isfinite(gamma) and gamma >= 0):
        raise MethodIncompatibility("dmr: gamma must be non-negative.")
    if bins is not None and (int(bins) < 2 or offset is not None):
        raise MethodIncompatibility(
            "dmr: bins must be at least 2 and cannot be combined with offset.",
            recovery_hint="Drop one of the two.",
        )
    C, categories, used = _read_counts(data, counts, "dmr")
    if C.shape[0] != data.shape[0]:
        raise MethodIncompatibility(
            f"dmr: counts has {C.shape[0]} rows, the covariates " f"{data.shape[0]}.",
            recovery_hint="One row of counts per row of covariates.",
        )
    if is_matrix(data):
        d = Design(
            sparse.csc_matrix(data, dtype=float), matrix_names(data.shape[1], x, "dmr")
        )
        if not np.isfinite(d.values).all():
            raise MethodIncompatibility("dmr: the covariates hold missing values.")
        keep = np.ones(data.shape[0], dtype=bool)
    else:
        if x is None:
            raise MethodIncompatibility(
                "dmr: x (the covariate names) is required with a DataFrame.",
                recovery_hint="Pass x=[...].",
            )
        x = [x] if isinstance(x, str) else list(x)
        both = [c for c in x if used is not None and c in used]
        if both:
            raise MethodIncompatibility(f"dmr: {both} are both counts and covariates.")
        check_columns(data, {"x": x}, function="dmr")
        d, keep = read_frame(data, [*x, *(used or [])], x, "dmr")
    C = sparse.csc_matrix(C, dtype=float)
    if not np.isfinite(C.data).all() and used is None:
        raise MethodIncompatibility("dmr: the counts hold missing values.")
    C = C[np.flatnonzero(keep)]
    if (C.data < 0).any():
        raise MethodIncompatibility("dmr: counts must not be negative.")
    if free is not None:
        want = [free] if isinstance(free, str) else list(free)
        unknown = [c for c in want if c not in d.names]
        if unknown:
            raise ColumnNotFound.from_missing(unknown, d.names, context="dmr free")
        pf = np.where(np.isin(np.asarray(d.names, dtype=object), want), 0.0, 1.0)
    else:
        pf = np.ones(d.p)
    off: Optional[np.ndarray] = None
    if offset is not None:
        raw = data[offset] if isinstance(offset, str) else offset
        off = np.asarray(raw, dtype=float)
        if len(off) != len(keep):
            raise MethodIncompatibility("dmr: offset needs one value per row.")
        off = off[keep]
    total = np.asarray(C.sum(axis=1)).ravel()
    if off is None and (total <= 0).any():
        warnings.warn(
            f"dmr: {int((total <= 0).sum())} rows without any count dropped.",
            UserWarning,
            stacklevel=3,
        )
        live = np.flatnonzero(total > 0)
        C, d = C[live], Design(d.csc[live], d.names)
    n_obs = d.n
    if bins is not None:
        d, C = _collapse(d, C, int(bins))
    if d.n < 3:
        raise DataInsufficient("dmr: fewer than three rows (or cells) with counts.")
    if off is None:
        off = np.log(np.asarray(C.sum(axis=1)).ravel())

    K = len(categories)
    a0, B = np.full(K, -np.inf), np.zeros((K, d.p))
    lam, df = np.full(K, np.nan), np.full(K, np.nan)
    failed: List[Any] = []
    for k in range(K):
        y = np.asarray(C[:, [k]].todense()).ravel()
        if y.sum() <= 0:
            continue
        path = gamma_path(
            d,
            y,
            "poisson",
            float(gamma),
            pf,
            n_lambda=n_lambda,
            ratio=float(lambda_min_ratio),
            standardize=standardize,
            offset=off,
            tol=tol,
            max_iter=max_iter,
        )
        i = int(np.argmin(path.criterion(select)))
        a0[k], B[k], lam[k], df[k] = (
            path.a0[i],
            path.beta[i],
            path.lambdas[i],
            path.df[i],
        )
        if not path.converged:
            failed.append(categories[k])
    if failed:
        warnings.warn(
            f"dmr: the path of {len(failed)} categories did not converge at some "
            f"penalty (first: {failed[:3]}); raise max_iter or "
            "lambda_min_ratio.",
            ConvergenceWarning,
            stacklevel=3,
        )
    label = pd.Index(categories, name="category")
    result = DMRResult(
        params=pd.DataFrame(B, index=label, columns=d.names),
        intercept=pd.Series(a0, index=label),
        penalty=pd.Series(lam, index=label),
        df=pd.Series(df, index=label),
        gamma=float(gamma),
        select=select,
        x=list(d.names),
        categories=list(categories),
        n_obs=int(n_obs),
        n_cells=int(d.n),
        model_info={"converged": not failed, "bins": bins},
    )
    if isinstance(data, pd.DataFrame):
        from ..output._lineage import attach_provenance

        attach_provenance(
            result,
            function="sp.selection.dmr",
            params={"x": x, "gamma": gamma, "select": select, "bins": bins},
            data=data,
        )
    return result
