"""Orthogonal polynomials and orthogonalised variables (Stata ``orthpoly``
and ``orthog``)."""

from __future__ import annotations

import warnings
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._input_validation import check_columns, refuse_weights
from ..exceptions import AssumptionWarning, DataInsufficient, MethodIncompatibility

__all__ = ["orthpoly", "orthog"]


def _rows(
    data: pd.DataFrame, variables: List[str], weights: Optional[str], fn: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(X, w, ok)``: complete rows with positive weight; ``sum(w) = 1``."""
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            f"{fn}: data must be a pandas DataFrame.",
            recovery_hint="Pass the variables as columns of a DataFrame.",
        )
    roles = {v: v for v in variables}
    if weights is not None:
        roles["weights"] = weights
    check_columns(data, roles, function=fn)
    cols = [*variables] + ([weights] if weights is not None else [])
    text = [v for v in cols if not pd.api.types.is_numeric_dtype(data[v])]
    if text:
        raise MethodIncompatibility(
            f"{fn}: {text} are not numeric.", recovery_hint="Code them as numbers."
        )
    X = data[variables].to_numpy(dtype=float)
    ok = np.isfinite(X).all(axis=1)
    w = np.ones(len(data))
    if weights is not None:
        w = data[weights].to_numpy(dtype=float)
        refuse_weights(w, f"weights {weights!r}", fn)
        if np.isnan(w).any():
            warnings.warn(
                f"{fn}: {int(np.isnan(w).sum())} row(s) with a missing weight are "
                "left out; their new variables are missing.",
                AssumptionWarning,
                stacklevel=3,
            )
        ok &= np.isfinite(w) & (w > 0)
    if not ok.any():
        raise DataInsufficient(
            f"{fn}: no complete rows.", recovery_hint="Check the missing values."
        )
    return X[ok], w[ok] / w[ok].sum(), ok


def orthpoly(
    data: pd.DataFrame,
    variable: str,
    degree: int = 1,
    *,
    weights: Optional[str] = None,
    prefix: Optional[str] = None,
) -> pd.DataFrame:
    """Orthogonal polynomials of a variable (Stata ``orthpoly``).

    Parameters
    ----------
    data : pandas.DataFrame
    variable : str
        The variable; rows where it is missing get missing values.
    degree : int, default 1
        Highest degree. It must be below the number of distinct values.
    weights : str, optional
        Weights (frequency or analytic; only their ratios matter).
    prefix : str, optional
        Column-name stub; default ``variable + "_op"``.

    Returns
    -------
    pandas.DataFrame
        Columns ``<prefix>1 ... <prefix><degree>``, each with mean zero,
        mean square one and zero correlation with the others, and positive
        leading coefficient. ``.attrs['poly']`` is the matrix ``P`` of Stata's
        ``poly()``: row ``j`` holds the coefficients of column ``j`` on ``x,
        x^2, ...`` and the constant, so ``b @ P`` turns the coefficients of a
        regression on the orthogonal polynomials (constant last) into those
        on the powers of ``x``.

    Notes
    -----
    The polynomials are built by their three-term recurrence on the
    standardised variable, so that the columns stay orthogonal where powers
    of ``x`` are numerically collinear. Testing the column of degree ``j`` is
    a test of whether degree ``j`` adds to the lower ones.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"x": np.arange(1.0, 21.0)})
    >>> q = sp.orthpoly(df, "x", degree=3)
    >>> bool(np.allclose(q.T @ q / 20, np.eye(3)))
    True
    >>> q.attrs["poly"].index.tolist()
    ['deg1', 'deg2', 'deg3', '_cons']
    """
    fn = "sp.orthpoly"
    X, w, ok = _rows(data, [variable], weights, fn)
    x = X[:, 0]
    distinct = np.unique(x).size
    if isinstance(degree, bool) or int(degree) != degree or degree < 1:
        raise MethodIncompatibility(
            f"{fn}: degree must be a whole number of at least 1; got {degree!r}.",
            recovery_hint="degree=2 gives a linear and a quadratic column.",
        )
    degree = int(degree)
    if degree >= distinct:
        raise DataInsufficient(
            f"{fn}: {variable!r} has {distinct} distinct values; that many points "
            f"determine polynomials up to degree {distinct - 1}, not {degree}.",
            recovery_hint="Lower the degree.",
        )
    centre = float(w @ x)
    scale = float(np.sqrt(w @ (x - centre) ** 2))
    u = (x - centre) / scale
    # q[j] are the values, c[j] the coefficients in powers of u
    q = [np.ones_like(u)]
    c = [np.eye(1, degree + 1)[0]]
    for _ in range(degree):
        v, k = u * q[-1], np.roll(c[-1], 1)
        for _twice in range(2):
            for qj, cj in zip(q, c):
                a = float(w @ (v * qj))
                v, k = v - a * qj, k - a * cj
        norm = float(np.sqrt(w @ v**2))
        q.append(v / norm)
        c.append(k / norm)
    P = _powers_of_x(np.array(c), centre, scale)
    stub = prefix if prefix is not None else f"{variable}_op"
    out = np.full((len(data), degree), np.nan)
    out[ok] = np.column_stack(q[1:])
    frame = pd.DataFrame(
        out, index=data.index, columns=[f"{stub}{j}" for j in range(1, degree + 1)]
    )
    names = [f"deg{j}" for j in range(1, degree + 1)] + ["_cons"]
    last = np.r_[1 : degree + 1, 0]
    frame.attrs["poly"] = pd.DataFrame(
        P[np.ix_(last, last)], index=names, columns=names
    )
    return frame


def _powers_of_x(c: np.ndarray, centre: float, scale: float) -> np.ndarray:
    """Coefficients on ``((x - centre) / scale)^k`` turned into those on
    ``x^k``."""
    m = c.shape[1]
    line = np.array([-centre / scale, 1.0 / scale])
    T = np.zeros((m, m))  # row k: ((x - centre) / scale)^k in powers of x
    row = np.ones(1)
    for k in range(m):
        T[k, : k + 1] = row
        row = np.convolve(row, line)
    return np.asarray(c @ T)


def orthog(
    data: pd.DataFrame,
    variables: Union[str, Sequence[str]],
    *,
    weights: Optional[str] = None,
    prefix: str = "q",
) -> pd.DataFrame:
    """Orthogonalise variables in the order given (Stata ``orthog``).

    Parameters
    ----------
    data : pandas.DataFrame
    variables : str or list of str
        Variables; each is replaced by its part orthogonal to the constant
        and to those before it. Rows with a missing value get missing values.
    weights : str, optional
        Weights (frequency or analytic; only their ratios matter).
    prefix : str, default 'q'
        Column-name stub.

    Returns
    -------
    pandas.DataFrame
        Columns ``<prefix>1, <prefix>2, ...`` with mean zero, mean square one
        and zero correlations. ``.attrs['R']`` is the matrix of Stata's
        ``matrix()``: with a column of ones last in both, ``X = Q R``.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"a": rng.normal(size=50)})
    >>> df["b"] = df["a"] + rng.normal(size=50)
    >>> q = sp.orthog(df, ["a", "b"])
    >>> bool(abs(q["q1"] @ q["q2"]) < 1e-10)
    True
    """
    fn = "sp.orthog"
    names = [variables] if isinstance(variables, str) else list(variables)
    if not names or len(set(names)) != len(names):
        raise MethodIncompatibility(
            f"{fn}: variables must be one or more different columns; got {names}.",
            recovery_hint="Name each variable once.",
        )
    X, w, ok = _rows(data, names, weights, fn)
    k = len(names)
    Q = np.column_stack([np.ones(len(X)), X])
    root = np.sqrt(w)[:, None]
    q, R = np.linalg.qr(Q * root)
    sign = np.where(np.diag(R) < 0, -1.0, 1.0)
    q, R = q * sign, R * sign[:, None]
    size = np.sqrt(np.sum((Q * root) ** 2, axis=0))
    bad = [names[j - 1] for j in range(1, k + 1) if not R[j, j] > 1e-12 * size[j]]
    if bad:
        raise MethodIncompatibility(
            f"{fn}: {bad} are linear combinations of the constant and the variables "
            "before them.",
            recovery_hint="Drop them.",
        )
    out = np.full((len(data), k), np.nan)
    out[ok] = q[:, 1:] / root
    last = np.r_[1 : k + 1, 0]
    labels = [f"{prefix}{j}" for j in range(1, k + 1)]
    frame = pd.DataFrame(out, index=data.index, columns=labels)
    frame.attrs["R"] = pd.DataFrame(
        R[np.ix_(last, last)], index=[*labels, "_cons"], columns=[*names, "_cons"]
    )
    return frame
