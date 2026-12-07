"""Cross-validated prediction error of a linear regression.

:func:`cv_error` estimates the out-of-sample mean squared prediction error
of an ``sp.regress`` formula by leave-one-out or k-fold cross-validation,
the quantity R's ``boot::cv.glm`` reports as ``delta``.
"""

from __future__ import annotations

from typing import Any, ClassVar, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..exceptions import DataInsufficient, MethodIncompatibility

__all__ = ["cv_error", "CVErrorResult"]


class CVErrorResult(ResultProtocolMixin):
    """Outcome of :func:`cv_error`.

    Attributes
    ----------
    mse : float
        Cross-validated mean squared prediction error (``cv.glm``'s
        ``delta[1]``): the fold errors weighted by fold size.
    mse_adjusted : float
        Bias-adjusted estimate (``cv.glm``'s ``delta[2]``).
    folds : pandas.DataFrame
        Size and mean squared error of each fold.
    predictions : pandas.Series
        Out-of-fold prediction of every row used.
    n_folds, n_obs : int
    method : str
        ``'loo'`` or ``'kfold'``.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({"x": np.arange(10.0)})
    >>> df["y"] = 1 + 2 * df["x"]
    >>> sp.cv_error("y ~ x", df).mse < 1e-20
    True
    """

    _citation_keys: ClassVar[Tuple[str, ...]] = ("hastie2009elements",)

    def __init__(self, **kw: Any) -> None:
        self.formula: str = kw["formula"]
        self.method: str = kw["method"]
        self.mse: float = float(kw["mse"])
        self.mse_adjusted: float = float(kw["mse_adjusted"])
        self.folds: pd.DataFrame = kw["folds"]
        self.predictions: pd.Series = kw["predictions"]
        self.n_folds = int(len(self.folds))
        self.n_obs = int(len(self.predictions))

    @property
    def rmse(self) -> float:
        """Square root of ``mse``."""
        return float(np.sqrt(self.mse))

    def summary(self) -> str:
        kind = "leave-one-out" if self.method == "loo" else f"{self.n_folds}-fold"
        return "\n".join(
            [
                f"Cross-validated prediction error ({kind}): {self.formula}",
                f"Number of obs = {self.n_obs:,}",
                f"MSE = {self.mse:.6g}    adjusted MSE = {self.mse_adjusted:.6g}"
                f"    RMSE = {self.rmse:.6g}",
            ]
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "formula": self.formula,
            "method": self.method,
            "n_obs": self.n_obs,
            "n_folds": self.n_folds,
            "mse": self.mse,
            "mse_adjusted": self.mse_adjusted,
            "rmse": self.rmse,
            "folds": self.folds.to_dict(orient="index"),
        }

    def __repr__(self) -> str:
        return self.summary()


def _fold_codes(
    data: pd.DataFrame,
    index: pd.Index,
    folds: Union[int, str],
    foldid: Any,
    seed: Optional[int],
) -> Optional[np.ndarray]:
    """Fold of each used row (0-based), or ``None`` for leave-one-out."""
    n = len(index)
    if foldid is not None:
        if isinstance(foldid, str):
            if foldid not in data.columns:
                raise MethodIncompatibility(
                    f"sp.cv_error: foldid={foldid!r} is not a column of the data.",
                    recovery_hint="Name the fold column or pass an array.",
                )
            labels = data.loc[index, foldid]
        else:
            values = np.asarray(foldid)
            if values.ndim != 1 or len(values) != len(data):
                raise MethodIncompatibility(
                    f"sp.cv_error: foldid has {values.size} entries for "
                    f"{len(data)} rows of data.",
                    recovery_hint="Pass one fold label per row of data.",
                )
            labels = pd.Series(values, index=data.index).loc[index]
        if labels.isna().any():
            raise MethodIncompatibility(
                "sp.cv_error: foldid is missing for some rows of the estimation "
                "sample.",
                recovery_hint="Give every row a fold label.",
            )
        codes = pd.factorize(labels, sort=True)[0]
        if codes.max() < 1:
            raise MethodIncompatibility(
                "sp.cv_error: foldid names a single fold.",
                recovery_hint="Use at least two folds.",
            )
        return np.asarray(codes)
    if isinstance(folds, str):
        if folds != "loo":
            raise MethodIncompatibility(
                f"sp.cv_error: unknown folds={folds!r}.",
                recovery_hint="Use folds='loo', a number of folds, or foldid=.",
            )
        return None
    if isinstance(folds, bool) or int(folds) != folds or not 2 <= folds <= n:
        raise MethodIncompatibility(
            f"sp.cv_error: folds={folds!r} must be 'loo' or a whole number "
            f"between 2 and {n}.",
            recovery_hint="folds=10 for 10-fold cross-validation.",
        )
    if int(folds) == n:
        return None
    out = np.arange(n) % int(folds)
    np.random.default_rng(seed).shuffle(out)
    return out


def cv_error(
    formula: str,
    data: pd.DataFrame,
    *,
    folds: Union[int, str] = "loo",
    foldid: Union[None, str, Sequence[Any], np.ndarray] = None,
    seed: Optional[int] = None,
) -> CVErrorResult:
    """Leave-one-out or k-fold cross-validated MSE of an OLS regression
    (R ``boot::cv.glm`` for a Gaussian ``glm``).

    Parameters
    ----------
    formula : str
        An ``sp.regress`` formula, e.g. ``"mpg ~ poly(horsepower, 2)"``.
    data : pandas.DataFrame
        Rows with a missing model variable are dropped first.
    folds : 'loo' or int, default 'loo'
        ``'loo'`` (or the number of rows) for leave-one-out; an integer
        ``K`` for K folds drawn at random (``seed``).
    foldid : str or array, optional
        Given folds: a column name or one label per row of ``data``.
        Overrides ``folds``.
    seed : int, optional
        Seed of the random fold assignment (NumPy's generator; folds drawn
        by R or scikit-learn can be passed through ``foldid``).

    Returns
    -------
    CVErrorResult
        ``mse``, ``mse_adjusted``, ``rmse``, ``folds`` (per-fold size and
        MSE), ``predictions`` (out of fold).

    Notes
    -----
    k-fold: the formula is refitted on each training set with
    ``sp.regress`` and predicts the held-out rows with ``predict``, so
    stateful terms (``poly()``, ``ns()``, ``C()``) are rebuilt from the
    training rows. ``mse`` is ``sum_k (n_k / n) MSE_k``; ``mse_adjusted``
    adds the full-sample training error and subtracts the average error of
    the fold fits on the whole sample (Davison and Hinkley's adjustment,
    as ``cv.glm``).

    Leave-one-out uses the hat-matrix identity
    ``mean(((y - yhat) / (1 - h))^2)`` of the full-sample design, which is
    exact for least squares when deleting a row leaves the design columns
    of the other rows unchanged (plain variables, factors, raw or
    orthogonal polynomials; not data-dependent spline knots, for which
    use ``folds=n`` with ``foldid=range(n)``). The adjusted value is then
    ``mse - sum(h e^2 / (1 - h)^2) / n^2``.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"x": rng.uniform(0, 3, 100)})
    >>> df["y"] = np.sin(df["x"]) + rng.normal(0, 0.2, 100)
    >>> loo = sp.cv_error("y ~ poly(x, 3)", df)
    >>> k10 = sp.cv_error("y ~ poly(x, 3)", df, folds=10, seed=1)
    >>> loo.n_folds, k10.n_folds
    (100, 10)
    """
    from .. import regress  # the public (wrapped) entry: nested fits are internal

    if not isinstance(formula, str) or "~" not in formula:
        raise MethodIncompatibility(
            f"sp.cv_error: formula must be a string 'y ~ x', got {formula!r}.",
            recovery_hint="Pass an sp.regress formula.",
        )
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            "sp.cv_error: data must be a pandas DataFrame.",
            recovery_hint="Pass the estimation data.",
        )
    full = regress(formula, data=data)
    info = full.data_info
    X = np.asarray(info["X"], dtype=float)
    y = np.asarray(info["y"], dtype=float).ravel()
    index = pd.Index(info["sample_index"])
    n = len(y)
    if n < 3:
        raise DataInsufficient(
            f"sp.cv_error: {n} complete rows; cross-validation needs three.",
            recovery_hint="Check the missing values of the model variables.",
        )
    codes = _fold_codes(data, index, folds, foldid, seed)
    resid_full = y - X @ np.asarray(full.params, dtype=float)
    train_err = float(np.mean(resid_full**2))

    if codes is None:
        q, r = np.linalg.qr(X)
        rank_tol = np.abs(np.diag(r)).max() * max(X.shape) * np.finfo(float).eps
        q = q[:, np.abs(np.diag(r)) > rank_tol]
        h = (q**2).sum(axis=1)
        if (h >= 1 - 1e-10).any():
            raise DataInsufficient(
                f"sp.cv_error: {int((h >= 1 - 1e-10).sum())} rows have leverage "
                "1, so their leave-one-out prediction is undefined (a factor "
                "level or a parameter fitted by one row).",
                recovery_hint="Drop those rows or use k-fold cross-validation.",
            )
        loo_resid = resid_full / (1.0 - h)
        mse = float(np.mean(loo_resid**2))
        adjusted = mse - float(np.sum(h * resid_full**2 / (1.0 - h) ** 2)) / n**2
        table = pd.DataFrame(
            {"n": np.ones(n, dtype=int), "mse": loo_resid**2},
            index=pd.RangeIndex(1, n + 1, name="fold"),
        )
        return CVErrorResult(
            formula=formula,
            method="loo",
            mse=mse,
            mse_adjusted=adjusted,
            folds=table,
            predictions=pd.Series(y - loo_resid, index=index, name="cv_prediction"),
        )

    sample = data.loc[index]
    pred = np.empty(n)
    whole_err = 0.0
    sizes, errors = [], []
    for g in range(int(codes.max()) + 1):
        test = codes == g
        train = sample.loc[
            ~test
        ]  # kept alive: predict() rebuilds poly() / ns() from it
        fit = regress(formula, data=train)
        pred[test] = np.asarray(fit.predict(sample.loc[test]), dtype=float)
        on_all = np.asarray(fit.predict(sample), dtype=float)
        share = test.sum() / n
        whole_err += share * float(np.mean((y - on_all) ** 2))
        sizes.append(int(test.sum()))
        errors.append(float(np.mean((y[test] - pred[test]) ** 2)))
    mse = float(np.mean((y - pred) ** 2))
    table = pd.DataFrame(
        {"n": sizes, "mse": errors},
        index=pd.RangeIndex(1, len(sizes) + 1, name="fold"),
    )
    return CVErrorResult(
        formula=formula,
        method="kfold",
        mse=mse,
        mse_adjusted=mse + train_err - whole_err,
        folds=table,
        predictions=pd.Series(pred, index=index, name="cv_prediction"),
    )
