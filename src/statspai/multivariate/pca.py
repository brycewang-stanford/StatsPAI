"""Principal components of a set of variables.

The components are the eigenvectors of the correlation matrix (or, on
request, the covariance matrix) ordered by eigenvalue. The ``j``-th
eigenvalue is the variance of the ``j``-th component, so the eigenvalues
divided by their sum are the shares of total variance.
"""

from __future__ import annotations

from typing import Any, ClassVar, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = ["pca", "PCAResult"]


def _columns(
    data: pd.DataFrame,
    variables: Optional[Sequence[str]],
    who: str,
    more_rows_than_variables: bool = True,
) -> Tuple[List[str], pd.DataFrame]:
    """The analysis columns and their complete rows.

    Factor analysis needs a nonsingular correlation matrix and so more rows
    than variables; principal components need two rows only."""
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            f"sp.{who}: data must be a DataFrame.",
            recovery_hint="Pass the variables as columns of a DataFrame.",
        )
    if isinstance(variables, str):
        variables = [variables]  # one name, not its characters
    names = (
        [str(v) for v in variables]
        if variables is not None
        else [str(c) for c in data.select_dtypes("number").columns]
    )
    missing = [v for v in names if v not in data.columns]
    if missing:
        raise MethodIncompatibility(
            f"sp.{who}: {missing} are not columns of the data.",
            recovery_hint="Check the variable names.",
        )
    if len(names) < 2:
        raise MethodIncompatibility(
            f"sp.{who}: at least two variables are needed.",
            recovery_hint="List the variables to analyse.",
        )
    frame = data[names].apply(pd.to_numeric, errors="coerce").dropna()
    infinite = [v for v in names if np.isinf(frame[v].to_numpy(dtype=float)).any()]
    if infinite:
        raise MethodIncompatibility(
            f"sp.{who}: {infinite} hold infinite values, for which a "
            "correlation is not defined.",
            recovery_hint="Set them to missing (those rows are then dropped) "
            "or remove the rows.",
        )
    if more_rows_than_variables and len(frame) <= len(names):
        raise DataInsufficient(
            f"sp.{who}: {len(frame)} complete rows for {len(names)} variables.",
            recovery_hint="Use fewer variables or more observations.",
        )
    if len(frame) < 2:
        raise DataInsufficient(
            f"sp.{who}: {len(frame)} complete rows; a correlation needs two.",
            recovery_hint="Check the missing values of the variables.",
        )
    constant = [v for v in names if frame[v].std(ddof=1) == 0]
    if constant:
        raise MethodIncompatibility(
            f"sp.{who}: {constant} do not vary.",
            recovery_hint="Drop the constant variables.",
        )
    return names, frame


def _ordered_eigen(matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Eigenvalues in decreasing order; each eigenvector signed so that its
    elements sum to a positive number (Stata's convention)."""
    values, vectors = np.linalg.eigh(matrix)
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    signs = np.where(vectors.sum(axis=0) < 0, -1.0, 1.0)
    return values, vectors * signs


class PCAResult(ResultProtocolMixin):
    """Outcome of :func:`pca`.

    Attributes
    ----------
    eigenvalues : pandas.DataFrame
        One row per component: ``eigenvalue``, ``difference`` to the next,
        ``proportion`` of total variance and ``cumulative`` proportion.
    loadings : pandas.DataFrame
        The eigenvectors, variables in rows and retained components in
        columns. Each has unit length.
    unexplained : pandas.Series
        Share of each variable's variance not reproduced by the retained
        components (zero when all are kept).
    n_obs : int
        Complete rows used.
    matrix : {'correlation', 'covariance'}
        What was decomposed.
    rank : int
        Number of nonzero eigenvalues, at most ``min(n_obs - 1, number of
        variables)``. With more variables than observations the remaining
        eigenvalues are zero (set to exactly zero below a relative
        tolerance) and their eigenvectors are an arbitrary basis of the
        null space.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> f = rng.normal(size=300)
    >>> df = pd.DataFrame({f"x{j}": f + rng.normal(size=300) for j in range(3)})
    >>> res = sp.pca(df, n_components=1)
    >>> res.loadings.shape
    (3, 1)
    >>> bool((res.unexplained > 0).all())
    True
    """

    _citation_keys: ClassVar[Tuple[str, ...]] = ()

    def __init__(
        self,
        *,
        eigenvalues: pd.DataFrame,
        loadings: pd.DataFrame,
        unexplained: pd.Series,
        n_obs: int,
        matrix: str,
        means: pd.Series,
        scales: pd.Series,
        rank: Optional[int] = None,
        frame: Optional[pd.DataFrame] = None,
    ) -> None:
        self.method = f"Principal components / {matrix}"
        self.eigenvalues = eigenvalues
        self.loadings = loadings
        self.unexplained = unexplained
        self.n_obs = n_obs
        self.matrix = matrix
        self.n_components = loadings.shape[1]
        self.rank = int(rank) if rank is not None else int(len(eigenvalues))
        self._means = means
        self._scales = scales
        self._frame = frame

    def scores(self, data: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Component scores: the centred (and, for the correlation matrix,
        standardised) variables times the eigenvectors. The mean and
        standard deviation are those of the estimation sample. A row with
        a missing variable gets missing scores. Without ``data`` the scores
        are those of the estimation sample (its complete rows), as after
        Stata's ``predict``."""
        if data is None:
            if self._frame is None:
                raise MethodIncompatibility(
                    "PCAResult.scores: this result does not hold its "
                    "estimation sample.",
                    recovery_hint="Pass the data: scores(df).",
                )
            data = self._frame
        names = list(self.loadings.index)
        z = (data[names].astype(float) - self._means) / self._scales
        out = z.to_numpy() @ self.loadings.to_numpy()
        return pd.DataFrame(out, index=data.index, columns=self.loadings.columns)

    def summary(self) -> str:
        lines = [
            f"{self.method:<48}Number of obs   = {self.n_obs:>8,}",
            f"{'':<48}Number of comp. = {self.n_components:>8}",
            "",
            self.eigenvalues.to_string(float_format=lambda v: f"{v:.4f}"),
            "",
            "Principal components (eigenvectors)",
            self.loadings.assign(Unexplained=self.unexplained).to_string(
                float_format=lambda v: f"{v:.4f}"
            ),
        ]
        return "\n".join(lines)

    def plot(self, ax: Any = None) -> Any:
        """Scree plot: eigenvalues against component number."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(6, 4))
        values = self.eigenvalues["eigenvalue"].to_numpy()
        ax.plot(np.arange(1, values.size + 1), values, marker="o")
        ax.set_xlabel("Component")
        ax.set_ylabel("Eigenvalue")
        ax.set_title("Scree plot")
        return ax

    def __repr__(self) -> str:
        return self.summary()


def pca(
    data: pd.DataFrame,
    variables: Optional[Sequence[str]] = None,
    *,
    n_components: Optional[int] = None,
    min_eigenvalue: Optional[float] = None,
    covariance: bool = False,
) -> PCAResult:
    """Principal component analysis.

    Parameters
    ----------
    data : pandas.DataFrame
        The data. Rows with a missing value in any analysed variable are
        dropped.
    variables : list of str, optional
        Columns to analyse. Default: every numeric column.
    n_components : int, optional
        Keep this many components. Default: all.
    min_eigenvalue : float, optional
        Keep the components whose eigenvalue exceeds this (1 is the Kaiser
        rule for a correlation matrix). Ignored when ``n_components`` is
        given.
    covariance : bool, default False
        Decompose the covariance matrix instead of the correlation matrix.
        The components then depend on the units of the variables.

    Returns
    -------
    PCAResult
        ``eigenvalues`` (with shares of variance), ``loadings`` (unit-length
        eigenvectors), ``unexplained``, ``rank``, and ``scores(data)``
        (``scores()`` for the estimation sample).

    Notes
    -----
    More variables than observations are allowed: the matrix then has rank
    at most ``n - 1``, the eigenvalues past the rank are zero and the
    shares of variance are those of the first ``rank`` components, as in
    Stata's ``pca`` and scikit-learn's ``PCA``.

    An eigenvector is defined up to sign; here each is signed so that its
    elements sum to a positive number, which is what Stata's ``pca``
    prints. R's ``prcomp`` may show the opposite sign on some columns.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> f = rng.normal(size=500)
    >>> df = pd.DataFrame({f"x{j}": f + rng.normal(size=500) for j in range(4)})
    >>> res = sp.pca(df)
    >>> round(float(res.eigenvalues["proportion"].sum()), 12)
    1.0
    >>> res.scores(df).shape
    (500, 4)
    """
    names, frame = _columns(data, variables, "pca", more_rows_than_variables=False)
    p = len(names)
    x = frame.to_numpy(dtype=float)
    means = frame.mean()
    sd = frame.std(ddof=1)
    matrix = np.cov(x, rowvar=False) if covariance else np.corrcoef(x, rowvar=False)
    values, vectors = _ordered_eigen(matrix)
    # rounding leaves the eigenvalues of a singular matrix at +-1e-15 or so
    zero = max(p, len(frame)) * np.finfo(float).eps * max(float(values[0]), 1.0)
    values = np.where(values > zero, values, 0.0)
    rank = int(np.count_nonzero(values))

    if n_components is not None:
        whole = isinstance(n_components, (int, np.integer)) or (
            isinstance(n_components, float) and n_components.is_integer()
        )
        if not whole or isinstance(n_components, bool):
            raise MethodIncompatibility(
                f"sp.pca: n_components must be a whole number, got "
                f"{n_components!r}.",
                recovery_hint="Pass the number of components to keep, e.g. 2.",
            )
        keep = int(n_components)
        if not 1 <= keep <= p:
            raise MethodIncompatibility(
                f"sp.pca: n_components={n_components} is not between 1 and {p}.",
                recovery_hint="Ask for at most as many components as variables.",
            )
    elif min_eigenvalue is not None:
        keep = max(int((values > float(min_eigenvalue)).sum()), 1)
    else:
        keep = p

    labels = [f"Comp{j + 1}" for j in range(p)]
    total = values.sum()
    table = pd.DataFrame(
        {
            "eigenvalue": values,
            "difference": np.append(values[:-1] - values[1:], np.nan),
            "proportion": values / total,
            "cumulative": np.cumsum(values) / total,
        },
        index=labels,
    )
    loadings = pd.DataFrame(vectors[:, :keep], index=names, columns=labels[:keep])
    diagonal = np.diag(matrix)
    explained = (vectors[:, :keep] ** 2) @ values[:keep]
    unexplained = pd.Series(np.clip(1.0 - explained / diagonal, 0.0, None), index=names)
    scales = pd.Series(1.0, index=names) if covariance else sd
    return PCAResult(
        eigenvalues=table,
        loadings=loadings,
        unexplained=unexplained,
        n_obs=len(frame),
        matrix="covariance" if covariance else "correlation",
        means=means,
        scales=scales,
        rank=rank,
        frame=frame,
    )
