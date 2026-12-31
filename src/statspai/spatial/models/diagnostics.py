"""Spatial LM diagnostics (Anselin 1988 battery).

Five tests, each distributed χ² under H0:
- LM_err     : spatial error in a non-spatial OLS
- LM_lag     : spatial lag in a non-spatial OLS
- Robust_LM_err : LM-err robust to a lag misspecification
- Robust_LM_lag : LM-lag robust to an error misspecification
- SARMA      : joint test for either lag or error (df = 2)
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd

from ..._deferred import stats as sp_stats
from ...exceptions import MethodIncompatibility
from .ml import _coerce_W, _parse_formula


def lm_tests(
    formula: str,
    data: pd.DataFrame,
    W: Any,
    row_normalize: bool = True,
) -> Dict[str, Tuple[float, float]]:
    """Anselin (1988) Lagrange multiplier battery.

    Parameters
    ----------
    formula : str
        ``"y ~ x1 + x2"`` style formula (constant added automatically).
    data : pd.DataFrame
    W : ndarray, scipy.sparse, or ``statspai.spatial.weights.W``
    row_normalize : bool, default True

    Returns
    -------
    dict
        ``{name: (statistic, p_value)}`` for the five tests.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 80
    >>> coords = rng.uniform(size=(n, 2))
    >>> w = sp.knn_weights(coords, k=5)
    >>> x1 = rng.normal(size=n)
    >>> y = 1.0 + 0.5 * x1 + rng.normal(scale=0.5, size=n)
    >>> df = pd.DataFrame({"y": y, "x1": x1})
    >>> out = sp.lm_tests("y ~ x1", df, w)
    >>> sorted(out.keys())
    ['LM_err', 'LM_lag', 'Robust_LM_err', 'Robust_LM_lag', 'SARMA']
    """
    y, X, _dep, _indep = _parse_formula(formula, data)
    M = _coerce_W(W, n_expected=len(y), row_normalize=row_normalize)
    n = len(y)

    # OLS residuals and scale
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    e = y - X @ beta
    s2 = float(e @ e) / n

    We = M @ e
    Wy = M @ y

    # T = tr(W'W + W W) = sum_ij w_ij^2 + sum_ij w_ij w_ji.
    #
    # This line used to read
    #     (M.T.multiply(M)).sum() + (M.multiply(M @ M.T)).sum()
    # whose first term is tr(WW) and whose second term is
    # sum_ij w_ij (W W')_ij -- not tr(W'W). The comment above it already
    # stated the right formula. On a row-standardised rook lattice the old
    # expression returned 28.222 against the correct 56.889, so `LM_err`
    # came out doubled.
    T = float((M.multiply(M)).sum() + (M.T.multiply(M)).sum())

    # Raw LM statistics (Anselin 1988, Anselin & Bera 1998)
    LM_err = ((e @ We) / s2) ** 2 / T

    # RS_lag: (e' W y / s2)^2 / [(WXb)'(M*WXb)/s2 + T]   with M = I - X(X'X)^-1 X'
    #
    # WXb, not Wy. Wy = W X beta_hat + W e, so using it mixes the residual's
    # own spatial structure into the denominator of every lag statistic --
    # which is exactly what the statistic is testing for. Same story as the
    # T term: the comment named the right object and the code substituted a
    # different one.
    WXb = M @ (X @ beta)
    MW_Xb = WXb - X @ (XtX_inv @ (X.T @ WXb))
    J = float(MW_Xb @ MW_Xb) / s2 + T
    LM_lag = ((e @ Wy) / s2) ** 2 / J if J > 0 else np.nan

    # Robust forms (see Anselin et al. 1996):
    # RLM_err = (e'We/s2 - T J^{-1} (e'Wy/s2))^2  /  [T (1 - T J^{-1})]
    ratio = T / J if J > 0 else 0.0
    denom_re = T * max(1.0 - ratio, 1e-12)
    RLM_err = ((e @ We) / s2 - ratio * (e @ Wy) / s2) ** 2 / denom_re

    # RLM_lag = (e'Wy/s2 - e'We/s2)^2 / (J - T)
    denom_rl = max(J - T, 1e-12)
    RLM_lag = ((e @ Wy) / s2 - (e @ We) / s2) ** 2 / denom_rl

    SARMA = LM_err + RLM_lag

    def pv(stat: float, df: int = 1) -> float:
        if not np.isfinite(stat) or stat < 0:
            return float("nan")
        return float(sp_stats.chi2.sf(stat, df=df))

    return {
        "LM_err": (float(LM_err), pv(LM_err)),
        "LM_lag": (float(LM_lag), pv(LM_lag)),
        "Robust_LM_err": (float(RLM_err), pv(RLM_err)),
        "Robust_LM_lag": (float(RLM_lag), pv(RLM_lag)),
        "SARMA": (float(SARMA), pv(SARMA, df=2)),
    }


def moran_residuals(
    residuals: np.ndarray,
    W: Any,
    row_normalize: bool = True,
    X: Optional[np.ndarray] = None,
    alternative: str = "two-sided",
    details: bool = False,
    method: str = "normal",
) -> Union[Tuple[float, float], Any]:
    """Moran's I applied to regression residuals (quick LM-err companion).

    With ``X`` the null distribution can be the normal approximation
    (R ``spdep::lm.morantest``), the saddlepoint approximation
    (``lm.morantest.sad``) or the exact one (``lm.morantest.exact``).

    Parameters
    ----------
    residuals : ndarray
    W : ndarray, scipy.sparse, or ``statspai.spatial.weights.W``
    row_normalize : bool, default True
    X : ndarray, optional
        The regression's design matrix, **including its constant**. When
        supplied, the p-value uses Cliff and Ord's null for *regression
        residuals* -- the one ``spdep::lm.morantest`` uses -- which depends
        on ``X`` through the hat matrix. Without it the function falls back
        to the raw-variable null, which is not the residuals' null.

        .. versionchanged:: 1.27.0
           The statistic was always exact (5e-16 against ``lm.morantest``).
           The p-value was computed from the observed-variable null, which
           is the wrong reference distribution for a projection of ``y``;
           on a 10x10 lattice it read 3.64e-06 where ``lm.morantest``
           reports 1.56e-06 (two-sided 3.13e-06). Pass ``X`` for the
           correct null.
    alternative : {"two-sided", "greater", "less"}, default "two-sided"
        Alternative of the normal p-value (``"two.sided"`` is accepted as
        well). ``spdep::lm.morantest`` defaults to ``"greater"`` (positive
        residual autocorrelation); pass it to reproduce that p-value.
    details : bool, default False
        Return a ``SpatialStatistic`` with ``value`` (I), ``expectation``
        (E[I]), ``variance`` (Var[I]), ``z_score`` and ``p_norm`` instead of
        the ``(I, p)`` tuple -- the estimate vector ``lm.morantest`` prints.
    method : {"normal", "saddlepoint", "exact"}, default "normal"
        Null distribution of I. ``"exact"`` inverts the characteristic
        function of the ratio of quadratic forms under normal errors
        ([@imhof1961computing]), ``"saddlepoint"`` approximates it
        ([@tiefelsdorf2002saddlepoint]). Both need ``X`` and the eigenvalues
        of an ``n x n`` matrix, so keep ``n`` in the low thousands. The
        ``z_score`` of ``details=True`` is then the normal deviate with the
        same upper tail (the "standard deviate" R prints) and ``p_norm`` its
        p-value. For a weighted regression pass ``sqrt(w) * e`` and
        ``sqrt(w) * X``.

    Returns
    -------
    tuple or SpatialStatistic
        ``(I, p)`` by default; the full statistic when ``details=True``.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> coords = rng.uniform(size=(80, 2))
    >>> w = sp.knn_weights(coords, k=5)
    >>> resid = rng.normal(size=80)
    >>> I, p = sp.moran_residuals(resid, w)
    >>> bool(np.isfinite(I) and np.isfinite(p))
    True
    >>> I2, p2 = sp.moran_residuals(
    ...     resid - resid.mean(), w, X=np.ones((80, 1)), method="exact"
    ... )
    >>> bool(0 <= p2 <= 1)
    True

    See Also
    --------
    moran_local_residuals : The local statistics, with the same methods.
    """
    from ..esda._base import SpatialStatistic
    from ..esda.moran import _check_alternative, _normal_p, moran

    alt = _check_alternative(alternative)
    if method not in ("normal", "saddlepoint", "exact"):
        raise MethodIncompatibility(
            "moran_residuals: method must be 'normal', 'saddlepoint' or "
            f"'exact'; got {method!r}.",
            recovery_hint="Pick one of the three null distributions.",
        )
    if method != "normal" and X is None:
        raise MethodIncompatibility(
            f"moran_residuals: method={method!r} needs the design matrix X.",
            recovery_hint="Pass X= with the regression's constant; for the raw "
            "variable pass its deviations from the mean and X=np.ones((n, 1)).",
        )
    u = np.asarray(residuals, dtype=float).ravel()
    M = _coerce_W(W, n_expected=len(u), row_normalize=row_normalize)

    def _out(
        I: float,  # noqa: E741
        EI: float,
        VI: float,
        null: str,
        tail: Optional[Tuple[float, float]] = None,
    ) -> Any:
        if tail is None:
            zi = (I - EI) / np.sqrt(VI)
            p = float(_normal_p(zi, alt))
        else:
            zi, p = tail
        if not details:
            return I, p
        return SpatialStatistic(
            name="Moran's I (regression residuals)",
            value=float(I),
            expectation=float(EI),
            variance=float(VI),
            z_score=float(zi),
            p_norm=p,
            extras={"alternative": alt, "null": null, "method": method},
        )

    if X is None:
        res = moran(u, _from_sparse(M), permutations=0)
        return _out(res.value, res.expectation, res.variance, "raw variable")

    # Cliff & Ord's regression-residual null, as spdep::lm.morantest builds
    # it: symmetrise the weights, then correct E[I] and Var[I] for the
    # projection that produced the residuals.
    Wd = M.toarray() if hasattr(M, "toarray") else np.asarray(M)
    U = 0.5 * (Wd + Wd.T)
    Xd = np.asarray(X, dtype=float)
    n = u.size
    p = Xd.shape[1]
    S0 = float(U.sum())
    S1 = 2.0 * float(np.sum(U * U))
    I = (n / S0) * float(u @ (U @ u)) / float(u @ u)  # noqa: E741
    XtXinv = np.linalg.inv(Xd.T @ Xd)
    Z = U @ Xd
    C1 = Xd.T @ Z
    C3 = XtXinv @ C1
    trA = float(np.trace(C3))
    trA2 = float(np.trace(C3 @ C3))
    trB = float(np.trace(4.0 * (XtXinv @ (Z.T @ Z))))
    EI = -(n * trA) / ((n - p) * S0)
    VI = (n * n / ((S0 * S0) * (n - p) * (n - p + 2))) * (
        S1 + 2 * trA2 - trB - (2 * trA**2) / (n - p)
    )
    if not np.isfinite(VI) or VI <= 0:  # pragma: no cover - degenerate
        from ...exceptions import NumericalInstability

        raise NumericalInstability(
            "moran_residuals: the variance of I under the regression-residual "
            f"null is not positive ({VI!r}).",
            recovery_hint="Check that X has fewer columns than n - 2 and that "
            "W has non-zero links.",
        )
    if method == "normal":
        return _out(I, EI, VI, "regression residuals")
    from ..esda._quadform import (
        deviate,
        exact_upper,
        residual_basis,
        residual_eigenvalues,
        saddlepoint_upper,
        two_sided,
    )

    basis, _ = residual_basis(Xd)
    gamma = residual_eigenvalues(U * (n / S0), basis)
    if method == "exact":
        upper = exact_upper(gamma, I)
        tail = (deviate(upper), two_sided(upper, alt))
    else:
        zs = saddlepoint_upper(gamma, I)[0]
        tail = (zs, float(_normal_p(zs, alt)))
    return _out(I, EI, VI, "regression residuals", tail)


def _from_sparse(M: Any) -> Any:
    """Wrap a CSR sparse matrix back into a W-compatible shim for ESDA helpers."""
    from ..weights.core import W as _W

    Md = M.toarray()
    n = Md.shape[0]
    neighbors = {i: np.where(Md[i] != 0)[0].tolist() for i in range(n)}
    weights = {i: Md[i, neighbors[i]].tolist() for i in range(n)}
    return _W(neighbors, weights)


def aple(x: Any, W: Any, row_normalize: bool = True) -> float:
    """APLE, a closed-form estimate of the autoregressive parameter.

    The approximate profile-likelihood estimator of Li, Calder and Cressie
    (2007): the maximiser of a second-order expansion at zero of the profile
    likelihood of the simultaneous autoregression ``x = rho W x + e``::

        APLE = x' (W + W')/2 x / x' (W'W + tr(W W)/n I) x

    It estimates ``rho`` itself, where Moran's I is only a test statistic
    for it. R ``spatialreg::aple``.

    Parameters
    ----------
    x : array_like
        Variable with mean zero, e.g. regression residuals; subtract the
        mean of a raw variable first.
    W : ndarray, scipy.sparse, or ``statspai.spatial.weights.W``
        Spatial weights, rows in the order of ``x``.
    row_normalize : bool, default True
        Divide each row of ``W`` by its sum.

    Returns
    -------
    float

    Notes
    -----
    The formula has no intercept, so the estimate depends on the origin of
    ``x``: with the mean left in, it says how alike the levels are.

    The approximation is good for weak and moderate dependence. For the
    maximum-likelihood estimate fit ``sp.spautolm`` or ``sp.sem``.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> nb = {i: [j for j in (i - 1, i + 1) if 0 <= j < 40] for i in range(40)}
    >>> x = np.sin(np.arange(40) / 4.0)
    >>> round(sp.aple(x - x.mean(), sp.W(nb)), 3)
    0.667

    See Also
    --------
    spautolm : The simultaneous autoregression by maximum likelihood.
    moran_residuals : Moran's I of regression residuals.

    References
    ----------
    [@li2007beyond].
    """
    from ..esda._base import finite_vector

    v = finite_vector(x, "x", "aple")
    n = v.size
    M = _coerce_W(W, n_expected=n, row_normalize=row_normalize)
    if not float(v @ v) > 0 or M.nnz == 0:
        raise MethodIncompatibility(
            "aple: x is identically zero or W has no nonzero weight.",
            recovery_hint="Pass a centred variable and weights that link units.",
        )
    if abs(float(v.mean())) > 1e-8 * float(np.sqrt(v @ v / n)):
        warnings.warn(
            "aple: x does not have mean zero; the estimator assumes a centred "
            "variable such as regression residuals.",
            UserWarning,
            stacklevel=2,
        )
    Wx = np.asarray(M @ v).ravel()
    trace = float(M.multiply(M.T).sum())  # tr(W W) = sum_ij w_ij w_ji
    return float((v @ Wx) / (Wx @ Wx + trace / n * (v @ v)))
