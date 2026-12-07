"""Partial least squares regression for one outcome (PLS1).

The components are built one at a time: the weight vector is the
covariance of the (deflated) predictors with the outcome, the score is the
predictors times that weight, and both the predictors and the outcome are
deflated by their regression on the score. The coefficients of the fit
with ``a`` components are ``W (P'W)^{-1} q`` on the centred (and, by
default, standardised) predictors, written back in the predictors' units.
For a single outcome the NIPALS, kernel and SIMPLS algorithms give this
same fit, which is R's ``pls::plsr`` and scikit-learn's ``PLSRegression``.
"""

from __future__ import annotations

from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = ["pls", "PLSResult"]


def _pls1(
    X: np.ndarray, y: np.ndarray, n_comp: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """PLS1 on centred ``X``, ``y``. Returns the cumulative coefficients
    (``n_comp`` x p), weights W, loadings P, y-loadings q and scores T."""
    n, p = X.shape
    E, f = X.copy(), y.copy()
    W = np.zeros((p, n_comp))
    P = np.zeros((p, n_comp))
    T = np.zeros((n, n_comp))
    q = np.zeros(n_comp)
    for a in range(n_comp):
        w = E.T @ f
        norm = float(np.linalg.norm(w))
        if norm <= 1e-12 * max(1.0, float(np.linalg.norm(X.T @ y))):
            raise DataInsufficient(
                f"sp.pls: component {a + 1} has no covariance left with the "
                "outcome (the predictors are exhausted).",
                recovery_hint=f"Use at most {a} components.",
            )
        w = w / norm
        t = E @ w
        tt = float(t @ t)
        pa = E.T @ t / tt
        qa = float(f @ t) / tt
        E = E - np.outer(t, pa)
        f = f - qa * t
        W[:, a], P[:, a], T[:, a], q[a] = w, pa, t, qa
    coefs = np.zeros((n_comp, p))
    for a in range(1, n_comp + 1):
        R = W[:, :a] @ np.linalg.inv(P[:, :a].T @ W[:, :a])
        coefs[a - 1] = R @ q[:a]
    return coefs, W, P, q, T


def _fit(
    X: np.ndarray, y: np.ndarray, n_comp: int, scale: bool
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Coefficients (``n_comp`` x p, original units) and intercepts."""
    xm, ym = X.mean(axis=0), float(y.mean())
    sd = X.std(axis=0, ddof=1) if scale else np.ones(X.shape[1])
    if (sd <= 0).any():
        raise MethodIncompatibility(
            "sp.pls: a predictor does not vary (in a training fold or the "
            "sample), so it cannot be standardised.",
            recovery_hint="Drop constant predictors or pass scale=False.",
        )
    Z = (X - xm) / sd
    coefs, W, P, q, T = _pls1(Z, y - ym, n_comp)
    beta = coefs / sd[None, :]
    intercept = ym - beta @ xm
    return beta, intercept, {"W": W, "P": P, "q": q, "T": T, "Z": Z, "yc": y - ym}


class PLSResult(ResultProtocolMixin):
    """Outcome of :func:`pls`.

    Attributes
    ----------
    coefficients : pandas.DataFrame
        Coefficients of the predictors in their own units, one column per
        number of components (``1 comps`` ... ``A comps``, R's labels).
    intercept : pandas.Series
        Intercept for each number of components.
    x_weights, x_loadings : pandas.DataFrame
        W and P on the (standardised) predictors.
    y_loadings : pandas.Series
    scores : pandas.DataFrame
        Component scores of the estimation sample.
    explained : pandas.DataFrame
        Share of the (standardised) predictors' variance and of the
        outcome's variance explained by each component and cumulatively
        (R's ``explvar`` and ``R2(estimate = "train")``).
    cv : pandas.DataFrame or None
        With ``foldid`` / ``n_folds``: cross-validated ``MSEP`` and
        ``RMSEP`` for 0 (intercept only) to ``A`` components (R's
        ``RMSEP(fit, estimate = "CV")``).
    n_obs, n_components : int

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame(rng.normal(size=(50, 3)), columns=["a", "b", "c"])
    >>> df["y"] = df["a"] - df["b"] + rng.normal(size=50)
    >>> res = sp.pls(df, "y", ["a", "b", "c"], n_components=3)
    >>> design = np.c_[np.ones(50), df[["a", "b", "c"]]]
    >>> ols = np.linalg.lstsq(design, df["y"], rcond=None)[0]
    >>> bool(np.allclose(res.coefficients["3 comps"], ols[1:]))
    True
    """

    _citation_keys: ClassVar[Tuple[str, ...]] = ("hastie2009elements",)

    def __init__(self, **kw: Any) -> None:
        self.method = "Partial least squares (PLS1)"
        self.coefficients: pd.DataFrame = kw["coefficients"]
        self.intercept: pd.Series = kw["intercept"]
        self.x_weights: pd.DataFrame = kw["x_weights"]
        self.x_loadings: pd.DataFrame = kw["x_loadings"]
        self.y_loadings: pd.Series = kw["y_loadings"]
        self.scores: pd.DataFrame = kw["scores"]
        self.explained: pd.DataFrame = kw["explained"]
        self.cv: Optional[pd.DataFrame] = kw.get("cv")
        self.scale: bool = kw["scale"]
        self.y_name: str = kw["y_name"]
        self.variables: List[str] = list(self.coefficients.index)
        self.n_obs = int(len(self.scores))
        self.n_components = int(self.coefficients.shape[1])

    def predict(
        self, data: pd.DataFrame, n_components: Optional[int] = None
    ) -> pd.Series:
        """Predicted outcome with ``n_components`` components (default:
        all fitted); rows with a missing predictor are dropped."""
        a = self.n_components if n_components is None else int(n_components)
        if not 1 <= a <= self.n_components:
            raise MethodIncompatibility(
                f"PLSResult.predict: n_components={n_components!r} is not in "
                f"1..{self.n_components}.",
                recovery_hint="Ask for at most the number of fitted components.",
            )
        frame = _frame(data, None, self.variables, "PLSResult.predict")
        col = self.coefficients.columns[a - 1]
        values = frame.to_numpy(dtype=float) @ self.coefficients[col].to_numpy()
        return pd.Series(values + self.intercept[col], index=frame.index, name="yhat")

    def summary(self) -> str:
        lines = [
            f"{self.method}: {self.y_name} on {len(self.variables)} predictors"
            f"{' (standardised)' if self.scale else ''}",
            f"Number of obs = {self.n_obs:,}    components = {self.n_components}",
            "",
            "Variance explained (cumulative)",
            self.explained.to_string(float_format=lambda v: f"{v:.4f}"),
        ]
        if self.cv is not None:
            lines += [
                "",
                "Cross-validation",
                self.cv.to_string(float_format=lambda v: f"{v:.4f}"),
            ]
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "method": self.method,
            "n_obs": self.n_obs,
            "n_components": self.n_components,
            "coefficients": self.coefficients.to_dict(),
            "intercept": self.intercept.to_dict(),
            "explained": self.explained.to_dict(orient="index"),
        }
        if self.cv is not None:
            out["cv"] = self.cv.to_dict(orient="index")
        return out

    def __repr__(self) -> str:
        return self.summary()


def _frame(
    data: pd.DataFrame, y: Optional[str], x: Sequence[str], who: str
) -> pd.DataFrame:
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            f"{who}: data must be a pandas DataFrame.",
            recovery_hint="Pass the variables as columns of a DataFrame.",
        )
    cols = ([y] if y is not None else []) + list(x)
    missing = [c for c in cols if c not in data.columns]
    if missing:
        raise MethodIncompatibility(
            f"{who}: {missing} are not columns of the data.",
            recovery_hint="Check the variable names.",
        )
    frame = data[cols].apply(pd.to_numeric, errors="coerce").dropna()
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise MethodIncompatibility(
            f"{who}: the variables hold infinite values.",
            recovery_hint="Set them to missing or drop those rows.",
        )
    return frame


def pls(
    data: pd.DataFrame,
    y: str,
    x: Sequence[str],
    n_components: Optional[int] = None,
    *,
    scale: bool = True,
    foldid: Union[None, str, Sequence[Any], np.ndarray] = None,
    n_folds: Optional[int] = None,
) -> PLSResult:
    """Partial least squares regression of one outcome (R ``pls::plsr``,
    scikit-learn ``PLSRegression``).

    Parameters
    ----------
    data : pandas.DataFrame
        Rows with a missing value in ``y`` or ``x`` are dropped.
    y : str
        Outcome.
    x : list of str
        Predictors.
    n_components : int, optional
        Number of components. Default: ``min(n - 1, p)``.
    scale : bool, default True
        Standardise the predictors (standard deviation with ``n - 1``)
        before extracting components, as ``plsr(..., scale = TRUE)`` and
        ``PLSRegression(scale=True)``. The coefficients are reported in the
        predictors' own units either way.
    foldid : str or array, optional
        Fold of each row (a column name or one label per row of ``data``)
        for the cross-validated prediction error of 0 to ``n_components``
        components. Centring and scaling are recomputed in every training
        fold.
    n_folds : int, optional
        Instead of ``foldid``: that many consecutive, nearly equal folds in
        the order of the rows.

    Returns
    -------
    PLSResult
        ``coefficients`` and ``intercept`` per number of components,
        ``x_weights``, ``x_loadings``, ``y_loadings``, ``scores``,
        ``explained``, ``cv`` (with folds) and ``predict(data,
        n_components=)``.

    Notes
    -----
    With as many components as predictors (and more rows than predictors)
    the fit is least squares. Only a single outcome is supported.

    R's ``coef()`` of a ``plsr(..., scale = TRUE)`` fit gives the
    coefficients of the standardised predictors; ``coefficients`` here are
    those divided by the standard deviations (scikit-learn's ``coef_``).
    The cross-validated error of 0 components (the training mean) is
    computed with the given folds; R's ``RMSEP`` reports the leave-one-out
    value ``sqrt(SS / n) * n / (n - 1)`` for it whatever the folds. The
    rows for 1 or more components are the same as R's.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(3)
    >>> df = pd.DataFrame(rng.normal(size=(80, 5)), columns=list("abcde"))
    >>> df["y"] = df["a"] + 0.5 * df["c"] + rng.normal(size=80)
    >>> res = sp.pls(df, "y", list("abcde"), n_components=2, n_folds=5)
    >>> list(res.cv.index)
    [0, 1, 2]
    >>> res.predict(df).shape
    (80,)
    """
    if isinstance(x, str):
        x = [x]
    names = [str(v) for v in x]
    if not names:
        raise MethodIncompatibility(
            "sp.pls: give at least one predictor in x.",
            recovery_hint="x=['x1', 'x2'].",
        )
    frame = _frame(data, y, names, "sp.pls")
    n, p = len(frame), len(names)
    if n < 3:
        raise DataInsufficient(
            f"sp.pls: {n} complete rows; PLS needs at least three.",
            recovery_hint="Check the missing values.",
        )
    a_max = min(n - 1, p)
    if n_components is None:
        n_components = a_max
    if (
        isinstance(n_components, bool)
        or int(n_components) != n_components
        or not 1 <= n_components <= a_max
    ):
        raise MethodIncompatibility(
            f"sp.pls: n_components={n_components!r} must be a whole number in "
            f"1..{a_max}.",
            recovery_hint="At most min(n - 1, number of predictors) components.",
        )
    A = int(n_components)
    X = frame[names].to_numpy(dtype=float)
    yv = frame[y].to_numpy(dtype=float)
    beta, intercept, parts = _fit(X, yv, A, scale)
    labels = [f"{a} comps" for a in range(1, A + 1)]
    comp = [f"Comp {a}" for a in range(1, A + 1)]
    Z, yc, T, P, q = parts["Z"], parts["yc"], parts["T"], parts["P"], parts["q"]
    tt = (T**2).sum(axis=0)
    xvar = tt * (P**2).sum(axis=0) / float((Z**2).sum())
    yvar = tt * q**2 / float(yc @ yc)
    explained = pd.DataFrame(
        {
            "x_var": xvar,
            "x_cumulative": np.cumsum(xvar),
            "y_var": yvar,
            "y_cumulative": np.cumsum(yvar),
        },
        index=comp,
    )
    cv = None
    if foldid is not None or n_folds is not None:
        cv = _cross_validate(data, frame, X, yv, A, scale, foldid, n_folds)
    return PLSResult(
        coefficients=pd.DataFrame(beta.T, index=names, columns=labels),
        intercept=pd.Series(intercept, index=labels, name="intercept"),
        x_weights=pd.DataFrame(parts["W"], index=names, columns=comp),
        x_loadings=pd.DataFrame(P, index=names, columns=comp),
        y_loadings=pd.Series(q, index=comp, name=y),
        scores=pd.DataFrame(T, index=frame.index, columns=comp),
        explained=explained,
        cv=cv,
        scale=scale,
        y_name=y,
    )


def _cross_validate(
    data: pd.DataFrame,
    frame: pd.DataFrame,
    X: np.ndarray,
    y: np.ndarray,
    A: int,
    scale: bool,
    foldid: Any,
    n_folds: Optional[int],
) -> pd.DataFrame:
    n = len(y)
    if foldid is not None and n_folds is not None:
        raise MethodIncompatibility(
            "sp.pls: give foldid= or n_folds=, not both.",
            recovery_hint="Drop one of them.",
        )
    if foldid is not None:
        if isinstance(foldid, str):
            if foldid not in data.columns:
                raise MethodIncompatibility(
                    f"sp.pls: foldid={foldid!r} is not a column of the data.",
                    recovery_hint="Name the fold column or pass an array.",
                )
            labels = data.loc[frame.index, foldid]
        else:
            values = np.asarray(foldid)
            if values.ndim != 1 or len(values) != len(data):
                raise MethodIncompatibility(
                    f"sp.pls: foldid has {values.size} entries for {len(data)} rows.",
                    recovery_hint="Pass one fold label per row of data.",
                )
            labels = pd.Series(values, index=data.index).loc[frame.index]
        if labels.isna().any():
            raise MethodIncompatibility(
                "sp.pls: foldid is missing for some complete rows.",
                recovery_hint="Give every row a fold label.",
            )
        codes = pd.factorize(labels, sort=True)[0]
    else:
        k = int(n_folds)  # type: ignore[arg-type]
        if not 2 <= k <= n:
            raise MethodIncompatibility(
                f"sp.pls: n_folds={n_folds!r} must be between 2 and {n}.",
                recovery_hint="Use 10 or n (leave one out).",
            )
        codes = np.repeat(
            np.arange(k), [len(b) for b in np.array_split(np.arange(n), k)]
        )
    if codes.max() < 1:
        raise MethodIncompatibility(
            "sp.pls: foldid names a single fold.",
            recovery_hint="Use at least two folds.",
        )
    press = np.zeros(A + 1)
    for g in range(codes.max() + 1):
        test = codes == g
        train = ~test
        a_fold = min(A, int(train.sum()) - 1, X.shape[1])
        if a_fold < A:
            raise DataInsufficient(
                f"sp.pls: fold {g + 1} leaves {int(train.sum())} training rows, "
                f"too few for {A} components.",
                recovery_hint="Use fewer components or fewer, larger folds.",
            )
        beta, intercept, _ = _fit(X[train], y[train], A, scale)
        pred = X[test] @ beta.T + intercept[None, :]
        press[0] += float(((y[test] - y[train].mean()) ** 2).sum())
        press[1:] += ((y[test][:, None] - pred) ** 2).sum(axis=0)
    msep = press / n
    return pd.DataFrame(
        {"MSEP": msep, "RMSEP": np.sqrt(msep)},
        index=pd.RangeIndex(0, A + 1, name="n_components"),
    )
