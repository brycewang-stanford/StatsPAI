"""
Spatial Instrumental Variables (Spatial IV / S2SLS).

Implements the Kelejian-Prucha (1998, 1999) spatial two-stage least
squares (S2SLS) estimator for the spatial autoregressive model with
endogenous regressors:

.. math::

    Y = \\rho W Y + X \\beta + D \\delta + u,

where :math:`D` is a vector of endogenous variables and the
instruments include :math:`X`, :math:`W X`, :math:`W^2 X`, plus any
user-supplied excluded instruments :math:`Z`.

The strategy:

1. First stage: regress (D, WY) on Z_full = [1, X, WX, W²X, Z].
2. Second stage: regress Y on fitted (D̂, ŴY, X) via 2SLS.

Standard errors are the heteroskedasticity-robust (White / HC0) 2SLS
sandwich. This is what ``sphet::spreg(model = "lag", het = TRUE)``
reports; it does not correct for spatial correlation in the errors.

Instrument set. The default is the one of ``sphet::spreg`` (with its
default ``lag.instr = FALSE``): spatial lags of the exogenous regressors
only. Stata ``spivregress, gs2sls`` also lags the excluded instruments
(``lag_instruments=True``, sphet's ``lag.instr = TRUE``) and, when ``W``
is not row-standardised, the constant (``lag_constant=True``). Pass both
to reproduce ``spivregress ..., gs2sls dvarlag(W) heteroskedastic``.

References
----------
Kelejian, H. H. & Prucha, I. R. (1998). "A generalized spatial two-
stage least squares procedure for estimating a spatial autoregressive
model with autoregressive disturbances." *Journal of Real Estate
Finance and Economics*, 17(1), 99-121. [@kelejian1998generalized]

Anselin, L. & Bera, A. K. (1998). "Spatial dependence in linear
regression models with an introduction to spatial econometrics."
*Handbook of Applied Economic Statistics*, 237-289.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..core._collinear import independent_columns, scaled_qr, warn_omitted
from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import IdentificationFailure, MethodIncompatibility


@dataclass
class SpatialIVResult(ResultProtocolMixin):
    """Container for :func:`spatial_iv` Kelejian-Prucha S2SLS estimates.

    Attributes
    ----------
    rho : float
        Spatial autoregressive coefficient on ``WY`` (``nan`` when
        ``include_WY=False``).
    rho_se : float
        Standard error of ``rho``.
    coefficients : pandas.DataFrame
        Full coefficient table with ``variable``, ``coef``, ``se`` (HC0),
        ``z``, ``p`` (two-sided normal) and the ``1 - alpha`` normal
        confidence bounds ``ci_lower`` / ``ci_upper``.
    n_obs : int
        Number of observations after dropping missing rows.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 60
    >>> W = np.zeros((n, n))  # ring network, row-normalised
    >>> for i in range(n):
    ...     W[i, (i + 1) % n] = 1
    ...     W[i, (i - 1) % n] = 1
    >>> W = W / W.sum(1, keepdims=True)
    >>> x = rng.normal(size=n)
    >>> z = rng.normal(size=n)  # excluded instrument
    >>> d = 0.5 * x + 0.8 * z + rng.normal(size=n)  # endogenous regressor
    >>> y = 1.0 + 1.5 * d + 0.3 * x + rng.normal(size=n)
    >>> df = pd.DataFrame({"y": y, "d": d, "x": x, "z": z})
    >>> res = sp.spatial_iv(df, y="y", endog=["d"], exog=["x"], W=W,
    ...                     instruments=["z"])
    >>> isinstance(res, sp.SpatialIVResult)
    True
    >>> res.n_obs
    60
    """

    rho: float  # spatial autoregressive coefficient
    rho_se: float
    coefficients: pd.DataFrame
    n_obs: int
    detail: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:  # pragma: no cover
        return (
            "Spatial IV (Kelejian-Prucha 2SLS)\n"
            "---------------------------------\n"
            f"  rho (spatial lag) : {self.rho:+.4f}  (SE={self.rho_se:.4f})\n"
            f"  N                 : {self.n_obs}\n\n"
            f"{self.coefficients.to_string(index=False)}"
        )

    def __repr__(self) -> str:  # pragma: no cover
        return f"SpatialIVResult(rho={self.rho:+.4f})"


def _coerce_W(W: Any) -> np.ndarray:
    if hasattr(W, "full"):
        full = W.full()
        # StatsPAI ``W.full()`` returns the dense (n, n) array; libpysal's
        # ``W.full()`` returns a ``(array, ids)`` tuple. Accept both.
        if isinstance(full, tuple):
            full = full[0]
        return np.asarray(full, dtype=float)
    if hasattr(W, "toarray"):
        return np.asarray(W.toarray(), dtype=float)
    return np.asarray(W, dtype=float)


def spatial_iv(
    data: pd.DataFrame,
    y: str,
    endog: Sequence[str],
    exog: Sequence[str],
    W: Any,
    instruments: Optional[Sequence[str]] = None,
    include_WY: bool = True,
    alpha: float = 0.05,
    lag_instruments: bool = False,
    lag_constant: bool = False,
) -> SpatialIVResult:
    """
    Spatial 2SLS estimator.

    Parameters
    ----------
    data : pd.DataFrame
    y : str
    endog : sequence of str
        Names of additional endogenous regressors.
    exog : sequence of str
        Names of exogenous regressors (included instruments).
    W : ndarray or :class:`spatial.W`
        Spatial weights matrix (n_obs x n_obs), used as given (it is not
        normalised here). ``sphet`` row-standardises by default; Stata's
        ``spmatrix create`` divides by the largest eigenvalue.
    instruments : sequence of str, optional
        Extra excluded instruments beyond the spatial lags of X.
    include_WY : bool, default True
        If True, include WY as a regressor (spatial autoregressive
        coefficient ρ).
    alpha : float, default 0.05
        Significance level of the normal confidence intervals in
        ``coefficients`` (``ci_lower`` / ``ci_upper``).
    lag_instruments : bool, default False
        Also use the spatial lags ``W Z`` and ``W^2 Z`` of the excluded
        ``instruments``. ``False`` is the default of R
        ``sphet::spreg`` (``lag.instr = FALSE``); ``True`` is its
        ``lag.instr = TRUE`` and what Stata ``spivregress`` does.
    lag_constant : bool, default False
        Also use ``W 1`` and ``W^2 1`` (the row sums of ``W`` and
        ``W^2``), as Stata ``spivregress`` does. With a row-standardised
        ``W`` these equal the constant and are dropped; with any other
        ``W`` (Stata's default spectral normalisation, for one) they
        are informative instruments for ``WY``. ``sphet`` never lags the
        constant.

    Returns
    -------
    SpatialIVResult
        ``detail["instruments"]`` lists the instrument columns used, without
        those that repeat the ones before them; ``detail["omitted"]`` the
        regressors left out as collinear, with the reason.

    Raises
    ------
    MethodIncompatibility
        A variable listed as endogenous and as exogenous.
    IdentificationFailure
        Fewer independent instruments than regressors.

    Notes
    -----
    Collinear regressors are omitted with a note, as in Stata
    ``spivregress``: columns are scanned as ``endog``, ``exog``, constant,
    and the later member of a dependent set goes. So a full set of dummies in
    ``exog`` keeps every dummy and drops the constant, and an exogenous
    regressor that depends on the endogenous ones goes from the regression
    but stays an instrument. The coefficients of the other regressors are
    those of the fit without the column. ``sphet::spreg`` stops with an
    error on such a design. A name listed twice in ``exog`` is one more case of
    this. One in ``exog`` and in ``instruments`` counts once. A name in
    ``endog`` that is also in ``exog`` or ``instruments`` raises, as in Stata.

    Stata ``spivregress y x (d = z), gs2sls dvarlag(W) heteroskedastic``
    is ``sp.spatial_iv(df, "y", endog=["d"], exog=["x"], W=W,
    instruments=["z"], lag_instruments=True, lag_constant=True)``: the
    coefficients and the HC0 standard errors agree to 1e-10 (Cameron and
    Trivedi's Georgia homicide example, contiguity ``W`` with Stata's
    spectral normalisation). Stata's homoskedastic variance (no
    ``heteroskedastic`` option) is not offered.

    References
    ----------
    kelejian1998generalized

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 60
    >>> W = np.zeros((n, n))  # ring network, row-normalised
    >>> for i in range(n):
    ...     W[i, (i + 1) % n] = 1
    ...     W[i, (i - 1) % n] = 1
    >>> W = W / W.sum(1, keepdims=True)
    >>> x = rng.normal(size=n)
    >>> z = rng.normal(size=n)  # excluded instrument for the endogenous d
    >>> d = 0.5 * x + 0.8 * z + rng.normal(size=n)
    >>> y = 1.0 + 1.5 * d + 0.3 * x + rng.normal(size=n)
    >>> df = pd.DataFrame({"y": y, "d": d, "x": x, "z": z})
    >>> res = sp.spatial_iv(df, y="y", endog=["d"], exog=["x"], W=W,
    ...                     instruments=["z"])
    >>> res.coefficients["variable"].tolist()
    ['d', 'rho (WY)', '(Intercept)', 'x']
    >>> res.n_obs
    60
    """
    endogenous = [y] + list(endog)
    exogenous = list(exog) + list(instruments or [])
    both = [v for v in dict.fromkeys(endogenous) if v in exogenous]
    if both or y in endog:
        raise MethodIncompatibility(
            f"spatial_iv: {(both[0] if both else y)!r} is listed as "
            + (
                "both endogenous (y, endog) and exogenous (exog, instruments)."
                if both
                else "the outcome and as a regressor."
            ),
            recovery_hint="Give each variable one role: endog for a regressor "
            "that needs instruments, exog for one that is its own instrument.",
            diagnostics={"variables": both or [y]},
        )
    # a name may repeat within exog or instruments, or be in both: it is one
    # column of the data, and the scans below omit the repeats
    df = (
        data[list(dict.fromkeys(endogenous + exogenous))]
        .dropna()
        .reset_index(drop=True)
    )
    n = len(df)
    Y = df[y].to_numpy(dtype=float)
    D = df[list(endog)].to_numpy(dtype=float) if endog else np.zeros((n, 0))
    X = df[list(exog)].to_numpy(dtype=float) if exog else np.zeros((n, 0))
    Z_ex = (
        df[list(instruments or [])].to_numpy(dtype=float)
        if instruments
        else np.zeros((n, 0))
    )

    W_mat = _coerce_W(W)
    if W_mat.shape[0] != n:
        raise ValueError("W must be n_obs x n_obs and match data length after NA drop")

    WY = W_mat @ Y
    WX = W_mat @ X if X.shape[1] > 0 else np.zeros((n, 0))
    W2X = W_mat @ WX if WX.shape[1] > 0 else np.zeros((n, 0))

    # Build design matrices
    ones = np.ones((n, 1))
    included = np.column_stack([ones, X])
    endog_block = np.column_stack([D] + ([WY[:, None]] if include_WY else []))
    instr_block = np.column_stack([WX, W2X, Z_ex])
    instr_names = (
        ["(Intercept)"]
        + list(exog)
        + [f"W*{v}" for v in exog]
        + [f"W2*{v}" for v in exog]
        + list(instruments or [])
    )
    extra = []
    if lag_instruments and Z_ex.shape[1] > 0:
        WZ = W_mat @ Z_ex
        extra += [WZ, W_mat @ WZ]
        zn = list(instruments or [])
        instr_names += [f"W*{v}" for v in zn] + [f"W2*{v}" for v in zn]
    if lag_constant:
        W1 = W_mat @ np.ones(n)
        extra += [W1[:, None], (W_mat @ W1)[:, None]]
        instr_names += ["W*(Intercept)", "W2*(Intercept)"]

    # Regressors: the omission follows Stata spivregress, which scans the
    # endogenous ones, then the exogenous ones, then the constant. W y is not
    # up for omission: if it is not identified the rank check below says so.
    names = (
        list(endog)
        + (["rho (WY)"] if include_WY else [])
        + ["(Intercept)"]
        + list(exog)
    )
    full_design = np.column_stack([endog_block, included])
    n_d, n_x = len(endog), len(exog)
    cons = n_d + int(include_WY)
    scan = list(range(n_d)) + list(range(cons + 1, cons + 1 + n_x)) + [cons]
    kept, omitted = independent_columns(
        full_design[:, scan], [*endog, *exog, "the constant"]
    )
    if omitted:
        for o in omitted:
            if o["variable"] == "the constant":
                o["variable"] = "(Intercept)"
        warn_omitted("sp.spatial_iv", omitted)
        stay = {scan[j] for j in kept} | ({n_d} if include_WY else set())
        cols = [j for j in range(full_design.shape[1]) if j in stay]
        full_design = full_design[:, cols]
        names = [names[j] for j in cols]

    # Instruments: every exogenous column counts, an omitted one included (it
    # adds nothing, or stands in for the endogenous regressor that replaced
    # it). Repeated ones go: a lag of a collinear column, a row-standardised
    # W with W 1 = W^2 1 = 1, an instrument that is a regressor already.
    # The constant is among them, so the others can be taken from their means:
    # the same space, with powers of a calendar year further from collinear.
    full_instruments = np.column_stack([included, instr_block] + extra)
    size = np.linalg.norm(full_instruments, axis=0)
    full_instruments[:, 1:] -= full_instruments[:, 1:].mean(axis=0)
    full_instruments[:, np.linalg.norm(full_instruments, axis=0) <= 1e-9 * size] = 0.0
    keep_z, _ = independent_columns(full_instruments, instr_names)
    full_instruments = full_instruments[:, keep_z]
    instr_names = [instr_names[j] for j in keep_z]

    # 2SLS, through orthonormal columns: the cross-products of an instrument
    # set that holds powers of a calendar year, or very large next to very
    # small columns, are singular in double precision, and their
    # pseudo-inverse would leave instruments out without a word
    Qz, _ = scaled_qr(full_instruments)
    X_hat = Qz @ (Qz.T @ full_design)
    # Order / rank condition: the projected regressors must have full column
    # rank. Through 1.40.2 an under-identified design (e.g. no exogenous
    # regressor and no excluded instrument) went through ``pinv`` and came
    # back as a minimum-norm solution with finite standard errors.
    n_reg = full_design.shape[1]
    length = np.linalg.norm(full_design, axis=0)
    rank_hat = int(_matrix_rank(X_hat / np.where(length > 0, length, 1.0)))
    if rank_hat < n_reg:
        raise IdentificationFailure(
            f"spatial_iv: {n_reg} regressors but the instruments identify only "
            f"{rank_hat} of them (instrument rank "
            f"{len(instr_names)}).",
            recovery_hint="Add excluded instruments, or exogenous regressors whose "
            "spatial lags WX, W^2X instrument WY; set include_WY=False if there is "
            "no spatial lag of y.",
            diagnostics={"n_regressors": n_reg, "rank": rank_hat},
        )
    Q, G = scaled_qr(X_hat)
    beta = G @ (Q.T @ Y)
    resid = Y - full_design @ beta
    vcov = G @ ((Q * (resid**2)[:, None]).T @ Q) @ G.T
    se = np.sqrt(np.diag(vcov))

    from .._deferred import norm

    with np.errstate(divide="ignore", invalid="ignore"):
        zstat = beta / se
    crit = float(norm.isf(alpha / 2))
    coef_df = pd.DataFrame(
        {
            "variable": names,
            "coef": beta,
            "se": se,
            "z": zstat,
            "p": 2 * norm.sf(np.abs(zstat)),
            "ci_lower": beta - crit * se,
            "ci_upper": beta + crit * se,
        }
    )

    if include_WY:
        rho_idx = names.index("rho (WY)")
        rho = float(beta[rho_idx])
        rho_se = float(se[rho_idx])
    else:
        rho = float("nan")
        rho_se = float("nan")

    _result = SpatialIVResult(
        rho=rho,
        rho_se=rho_se,
        coefficients=coef_df,
        n_obs=n,
        detail={
            "instruments": instr_names,
            "omitted": omitted,
            "lag_instruments": bool(lag_instruments),
            "lag_constant": bool(lag_constant),
        },
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.spatial.spatial_iv",
            params={
                "y": y,
                "endog": list(endog),
                "exog": list(exog),
                "instruments": list(instruments) if instruments else None,
                "include_WY": include_WY,
                "alpha": alpha,
                "lag_instruments": bool(lag_instruments),
                "lag_constant": bool(lag_constant),
                "W_shape": list(W.shape) if hasattr(W, "shape") else None,
            },
            data=data,
            overwrite=False,
        )
    except (AttributeError, TypeError, KeyError, ValueError):  # pragma: no cover
        # Provenance is decoration: a result object that cannot carry it is
        # still a valid estimate. Narrow rather than bare so a genuine bug
        # inside attach_provenance still surfaces.
        pass
    return _result


__all__ = ["spatial_iv", "SpatialIVResult"]
