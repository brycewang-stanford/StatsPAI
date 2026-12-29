"""
FOCaL — Doubly Robust Functional CATE (arXiv 2602.11118, 2026).

Estimates a CATE when the outcome is itself a function (e.g. blood
glucose curve, daily order series, fMRI time series). For each
"function evaluation point" t, run a separate DR-Learner CATE; the
joint surface τ(x, t) is the functional CATE.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..core._linalg import pinv as _pinv


@dataclass
class FunctionalCATEResult(ResultProtocolMixin):
    """Output of FOCaL functional CATE estimator.

    Returned by :func:`focal_cate`. Holds the estimated CATE surface
    ``cate_grid`` of shape ``(n_test, n_function_points)`` together with
    ``se_grid``, the HC1 standard error of each linear CATE prediction
    (nuisances treated as known), and the function-evaluation grid.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> n = 300
    >>> x1 = rng.normal(size=n)
    >>> x2 = rng.normal(size=n)
    >>> d = rng.integers(0, 2, size=n)
    >>> tau = 1.0 + 0.5 * x1
    >>> y0 = 2.0 + x2 + rng.normal(scale=0.5, size=n)
    >>> y1 = y0 + tau
    >>> df = pd.DataFrame({
    ...     "y_t0": np.where(d == 1, y1, y0),
    ...     "y_t1": np.where(d == 1, y1 + 0.3, y0),
    ...     "d": d, "x1": x1, "x2": x2,
    ... })
    >>> res = sp.focal_cate(
    ...     df, y_columns=["y_t0", "y_t1"], treat="d",
    ...     covariates=["x1", "x2"], seed=0,
    ... )
    >>> isinstance(res, sp.FunctionalCATEResult)
    True
    >>> res.cate_grid.shape  # (n_test, n_function_points)
    (300, 2)
    """

    cate_grid: np.ndarray  # (n_test, n_t)
    function_grid: np.ndarray  # (n_t,)
    se_grid: np.ndarray  # (n_test, n_t)
    n_train: int
    n_test: int

    def summary(self) -> str:
        return (
            "FOCaL Functional CATE\n"
            "=" * 42 + "\n"
            f"  Train / Test : {self.n_train} / {self.n_test}\n"
            f"  Function pts : {len(self.function_grid)}\n"
            f"  CATE shape   : {self.cate_grid.shape}\n"
            f"  Mean over t  : {self.cate_grid.mean():+.4f}\n"
            f"  Min / Max τ  : {self.cate_grid.min():+.4f} /"
            f" {self.cate_grid.max():+.4f}\n"
        )


def _linear_prediction_se(
    X: np.ndarray, resid: np.ndarray, Xt: np.ndarray
) -> np.ndarray:
    """HC1 standard error of ``x' beta`` from the OLS of the pseudo-outcome
    on ``[1, X]``, at each row of ``Xt``.

    Treats the nuisance fits behind the pseudo-outcome as known (first-order
    correct for the doubly robust score). Before the Oct 2026 scan the
    reported value was the residual standard deviation of the pseudo-outcome
    regression, a spread of individual scores that does not shrink with n.
    """
    Z = np.column_stack([np.ones(len(X)), X])
    Zt = np.column_stack([np.ones(len(Xt)), Xt])
    n, k = Z.shape
    bread = _pinv(Z.T @ Z)
    meat = (Z * (resid**2)[:, None]).T @ Z
    V = bread @ meat @ bread * (n / max(n - k, 1))
    return np.asarray(np.sqrt(np.einsum("ij,jk,ik->i", Zt, V, Zt)), dtype=float)


def focal_cate(
    data: pd.DataFrame,
    y_columns: List[str],
    treat: str,
    covariates: List[str],
    test_data: Optional[pd.DataFrame] = None,
    seed: int = 0,
) -> FunctionalCATEResult:
    """
    Functional doubly-robust CATE estimator.

    Parameters
    ----------
    data : pd.DataFrame
        Training data with outcome columns y_columns (one per
        function evaluation point t).
    y_columns : list of str
        Outcome columns; len = number of function points.
    treat : str
    covariates : list of str
    test_data : pd.DataFrame, optional
        Defaults to ``data``.
    seed : int
        Not used: the average is over given predictions, with no draws.

    Returns
    -------
    FunctionalCATEResult

    Notes
    -----
    The propensity score is a logit with an L2 penalty (``C = 1``, the
    scikit-learn default) on standardised covariates, clipped to [0.02, 0.98].
    The outcome models are linear, one per arm and function point.

    .. versionchanged:: 1.62.0
        The penalty falls on standardised covariates, so the estimate does not
        depend on their units. It used to fall on the raw columns.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(42)
    >>> n = 400
    >>> x1 = rng.normal(size=n)
    >>> x2 = rng.normal(size=n)
    >>> d = rng.integers(0, 2, size=n)
    >>> tau = 1.0 + 0.5 * x1  # heterogeneous effect
    >>> y0 = 2.0 + x2 + rng.normal(scale=0.5, size=n)
    >>> y1 = y0 + tau
    >>> df = pd.DataFrame({
    ...     "y_t0": np.where(d == 1, y1, y0),
    ...     "y_t1": np.where(d == 1, y1 + 0.3, y0),
    ...     "d": d, "x1": x1, "x2": x2,
    ... })
    >>> res = sp.focal_cate(
    ...     df, y_columns=["y_t0", "y_t1"], treat="d",
    ...     covariates=["x1", "x2"], seed=0,
    ... )
    >>> res.cate_grid.shape  # (n_test, n_function_points)
    (400, 2)
    """
    from sklearn.linear_model import LinearRegression

    from ..core._unit_learners import logit_learner

    df = data[y_columns + [treat] + list(covariates)].dropna().reset_index(drop=True)
    if df[treat].nunique() != 2:
        raise ValueError("FOCaL requires binary treatment.")
    n_train = len(df)
    test_df = test_data if test_data is not None else df
    test_df = test_df[list(covariates)].dropna().reset_index(drop=True)
    n_test = len(test_df)

    X = df[list(covariates)].to_numpy(float)
    Xt = test_df.to_numpy(float)
    D = df[treat].to_numpy(int)

    # Single propensity for all t (D is the same)
    try:
        model = logit_learner(C=1.0).fit(X, D)
        ps = model.predict_proba(X)[:, 1]
        ps = np.clip(ps, 0.02, 0.98)
    except Exception as exc:
        from ..core._fallback import warn_fallback

        warn_fallback(
            "focal_cate propensity model",
            exc,
            "using a constant propensity of 0.5, which removes the "
            "confounding adjustment from the DR pseudo-outcome",
        )
        ps = np.full(n_train, 0.5)

    cate_grid = np.zeros((n_test, len(y_columns)))
    se_grid = np.zeros((n_test, len(y_columns)))
    for j, ycol in enumerate(y_columns):
        Y = df[ycol].to_numpy(float)
        m1 = LinearRegression().fit(X[D == 1], Y[D == 1])
        m0 = LinearRegression().fit(X[D == 0], Y[D == 0])
        # DR pseudo-outcome
        mu1 = m1.predict(X)
        mu0 = m0.predict(X)
        psi = mu1 - mu0 + D * (Y - mu1) / ps - (1 - D) * (Y - mu0) / (1 - ps)
        # Regress psi on X to obtain τ̂(x); then predict on Xt
        try:
            cate_model = LinearRegression().fit(X, psi)
            cate_grid[:, j] = cate_model.predict(Xt)
            se_grid[:, j] = _linear_prediction_se(X, psi - cate_model.predict(X), Xt)
        except Exception as exc:
            from ..core._fallback import warn_fallback

            warn_fallback(
                f"focal_cate CATE regression for outcome {ycol!r}",
                exc,
                "reporting the mean pseudo-outcome, a constant effect, at "
                "every test point",
            )
            cate_grid[:, j] = float(np.mean(psi))
            se_grid[:, j] = float(np.std(psi, ddof=1) / np.sqrt(n_train))

    return FunctionalCATEResult(
        cate_grid=cate_grid,
        function_grid=np.arange(len(y_columns)),
        se_grid=se_grid,
        n_train=n_train,
        n_test=n_test,
    )
