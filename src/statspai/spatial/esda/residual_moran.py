"""Local Moran statistics of regression residuals with their exact null."""

from __future__ import annotations

import warnings
from typing import Any, Optional

import numpy as np
import pandas as pd

from ...exceptions import DataInsufficient, MethodIncompatibility
from ._base import finite_vector
from ._quadform import (
    deviate,
    exact_upper,
    residual_basis,
    saddlepoint_upper,
    two_sided,
)
from .moran import _check_alternative, _normal_p

__all__ = ["moran_local_residuals"]


def moran_local_residuals(
    residuals: Any,
    W: Any,
    X: Optional[Any] = None,
    method: str = "exact",
    alternative: str = "two-sided",
    row_normalize: bool = True,
) -> pd.DataFrame:
    """Local Moran's I of regression residuals, exact or saddlepoint p-values.

    For least-squares residuals ``e`` the statistic of unit ``i`` is ``I_i =
    n e_i sum_j w_ij e_j / e'e``. Under normal errors without spatial
    dependence it is a ratio of quadratic forms with only two nonzero
    eigenvalues, so its distribution is known: ``method="exact"`` inverts
    the characteristic function (R ``spdep::localmoran.exact``),
    ``"saddlepoint"`` uses the approximation of Tiefelsdorf (2002) (R
    ``spdep::localmoran.sad``) and ``"normal"`` the first two moments. The
    normal approximation is poor for a local statistic, whose kurtosis is
    large.

    Parameters
    ----------
    residuals : array_like
        Residuals of a least-squares regression, length ``n``. For a
        weighted fit pass ``sqrt(w) * e`` and ``sqrt(w) * X``.
    W : ndarray, scipy.sparse, or ``statspai.spatial.weights.W``
        Spatial weights, rows in the order of ``residuals``.
    X : array_like, optional
        Design matrix of the regression **including its constant**. ``None``
        means a regression on a constant, i.e. the local Moran statistics of
        the variable itself (the residuals are then centred).
    method : {"exact", "saddlepoint", "normal"}, default "exact"
        How ``z`` and ``p_value`` are computed.
    alternative : {"two-sided", "greater", "less"}, default "two-sided"
        Two-sided is twice the smaller tail.
    row_normalize : bool, default True
        Divide each row of ``W`` by its sum (spdep ``style = "W"``);
        ``False`` uses the weights as given.

    Returns
    -------
    pd.DataFrame
        One row per unit: ``I``, ``expectation``, ``variance``,
        ``skewness``, ``kurtosis``, ``minimum`` and ``maximum`` of the null
        distribution, ``z`` (the normal deviate with the same upper tail)
        and ``p_value``. Units without neighbours have ``NaN`` in all but
        ``I`` and a warning names how many there are.

    Notes
    -----
    The minimum and maximum are the two nonzero eigenvalues: no residual
    vector gives a value outside them. ``localmoran.exact`` prints them in
    the opposite order, and for ``style = "B"`` both R functions print
    ``I_i`` (and its moments) multiplied by ``2 / n`` relative to
    ``spdep::localmoran`` and to this function; ``z`` and the p-values do
    not depend on that scale.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> nb = {i: [j for j in (i - 1, i + 1) if 0 <= j < 30] for i in range(30)}
    >>> X = np.column_stack([np.ones(30), rng.normal(size=30)])
    >>> y = X @ [1.0, 0.5] + rng.normal(size=30)
    >>> e = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    >>> tab = sp.moran_local_residuals(e, sp.W(nb), X=X)
    >>> tab.shape
    (30, 9)
    >>> bool(((tab["p_value"] >= 0) & (tab["p_value"] <= 1)).all())
    True

    See Also
    --------
    moran_residuals : The global test, with the same three methods.
    moran_local : Local Moran's I of a variable with randomisation moments.

    References
    ----------
    [@tiefelsdorf2002saddlepoint], [@bivand2009power],
    [@imhof1961computing].
    """
    from ..models.ml import _coerce_W

    fn = "moran_local_residuals"
    if method not in ("exact", "saddlepoint", "normal"):
        raise MethodIncompatibility(
            f"{fn}: method must be 'exact', 'saddlepoint' or 'normal'; "
            f"got {method!r}.",
            recovery_hint="Pick one of the three null distributions.",
        )
    alt = _check_alternative(alternative)
    e = finite_vector(residuals, "residuals", fn)
    n = e.size
    M = _coerce_W(W, n_expected=n, row_normalize=row_normalize)
    if X is None:
        Xd: np.ndarray = np.ones((n, 1))
        e = e - e.mean()
    else:
        Xd = np.asarray(X, dtype=float)
        if Xd.ndim == 1:
            Xd = Xd[:, None]
        if Xd.shape[0] != n:
            raise MethodIncompatibility(
                f"{fn}: X has {Xd.shape[0]} rows but there are {n} residuals.",
                recovery_hint="Pass the design matrix of the same regression.",
            )
        finite_vector(Xd, "X", fn)
    ss = float(e @ e)
    if not ss > 0:
        raise DataInsufficient(
            f"{fn}: the residuals are all zero.",
            recovery_hint="Local Moran statistics need residual variation.",
        )
    Q, rank = residual_basis(Xd)
    m = n - rank
    if m < 4:
        raise DataInsufficient(
            f"{fn}: {m} residual degrees of freedom; at least 4 are needed.",
            recovery_hint="Use more units or fewer regressors.",
        )
    if M.nnz == 0:
        raise MethodIncompatibility(
            f"{fn}: W has no nonzero weight.",
            recovery_hint="Check that W links units to each other.",
        )
    factor = float(n)
    value = factor * e * np.asarray(M @ e).ravel() / ss
    W_csr = M.tocsr()
    diag = np.asarray(W_csr.diagonal()).ravel()
    rows = []
    island = np.asarray(np.diff(W_csr.indptr) == 0)
    for i in range(n):
        if island[i]:
            rows.append([value[i]] + [np.nan] * 8)
            continue
        a = np.zeros(n)
        start, stop = W_csr.indptr[i], W_csr.indptr[i + 1]
        a[W_csr.indices[start:stop]] = factor * W_csr.data[start:stop]
        # M (a e_i' + e_i a') M / 2 has the two eigenvalues
        # (a'M e_i +- |M a| |M e_i|) / 2 and m - 2 zeros.
        qa, qi = Q.T @ a, Q[i]
        cross = (factor * diag[i] if diag[i] else 0.0) - float(qa @ qi)
        na = max(float(a @ a) - float(qa @ qa), 0.0)
        ni = max(1.0 - float(qi @ qi), 0.0)
        half = float(np.sqrt(na * ni))
        g = np.array([0.5 * (cross - half), 0.5 * (cross + half), 0.0])
        h = np.array([1.0, 1.0, float(m - 2)])
        mean = float(h @ g) / m
        c = g - mean
        # central moments of eps'G eps / eps'eps (independent of eps'eps)
        mu2 = 2.0 * float(h @ c**2) / (m * (m + 2.0))
        mu3 = 8.0 * float(h @ c**3) / (m * (m + 2.0) * (m + 4.0))
        mu4 = (48.0 * float(h @ c**4) + 12.0 * float(h @ c**2) ** 2) / (
            m * (m + 2.0) * (m + 4.0) * (m + 6.0)
        )
        if not mu2 > 0:
            rows.append([value[i], mean, mu2] + [np.nan] * 6)
            continue
        z_n = (value[i] - mean) / np.sqrt(mu2)
        if method == "normal":
            z, p = float(z_n), float(_normal_p(z_n, alt))
        elif method == "saddlepoint":
            z = saddlepoint_upper(g, value[i], h)[0]
            p = float(_normal_p(z, alt))
        else:
            upper = exact_upper(g, value[i], h)
            z, p = deviate(upper), two_sided(upper, alt)
        rows.append(
            [
                value[i],
                mean,
                mu2,
                mu3 / mu2**1.5,
                mu4 / mu2**2,
                g[0],
                g[1],
                z,
                p,
            ]
        )
    if island.any():
        warnings.warn(
            f"{fn}: {int(island.sum())} unit(s) have no neighbours; their "
            "distribution and p-value are NaN.",
            UserWarning,
            stacklevel=2,
        )
    out = pd.DataFrame(
        rows,
        columns=[
            "I",
            "expectation",
            "variance",
            "skewness",
            "kurtosis",
            "minimum",
            "maximum",
            "z",
            "p_value",
        ],
    )
    if isinstance(residuals, pd.Series):
        out.index = residuals.index
    out.attrs.update(method=method, alternative=alt, df=m)
    return out
