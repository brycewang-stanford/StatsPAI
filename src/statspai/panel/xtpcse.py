"""Panel-corrected standard errors (Stata ``xtpcse``; Beck and Katz 1995).

Coefficients are OLS, or Prais-Winsten with a common (``ar1``) or
panel-specific (``psar1``) AR(1) coefficient. Their covariance is

    V = (X'X)^{-1} [ sum_t X_t' S X_t ] (X'X)^{-1},

the sum over periods of the panels observed in that period, with ``S`` the
panel-by-panel covariance of the disturbances estimated from the residuals:
``S_ij = e_i'e_j / T_ij`` over the periods the two panels share (all panels
at once, ``casewise``, by default; each pair, ``pairwise``), a diagonal
``S`` with ``hetonly``, and ``s^2 I`` with ``independent``. ``nmk`` divides
by ``N - k`` instead of ``N``.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, Sequence, Union

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._input_validation import check_columns
from ..core._call_record import records_call
from ..core._collinear import largest_columns, scaled_lstsq, scaled_qr, warn_omitted
from ..core.results import EconometricResults
from ..core.utils import refuse_label_columns
from ..exceptions import (
    AssumptionWarning,
    DataInsufficient,
    MethodIncompatibility,
    warn,
)

__all__ = ["xtpcse"]


def _rho_panel(e: np.ndarray, gap_free: np.ndarray, how: str) -> float:
    """AR(1) coefficient of one panel's residual series (Stata ``rhotype``).

    ``gap_free[t]`` is True when observation ``t`` follows ``t-1`` in time.
    """
    lag = np.r_[np.nan, e[:-1]]
    ok = gap_free & np.isfinite(lag)
    if how == "regress":  # e_t on e_{t-1}
        den = float(lag[ok] @ lag[ok])
        return float(e[ok] @ lag[ok]) / den if den > 0 else 0.0
    if how == "freg":  # e_{t-1} on e_t (leads)
        den = float(e[ok] @ e[ok])
        return float(e[ok] @ lag[ok]) / den if den > 0 else 0.0
    if how == "tscorr":
        den = float(e @ e)
        return float(e[ok] @ lag[ok]) / den if den > 0 else 0.0
    # dw: 1 - DW / 2
    d = e[ok] - lag[ok]
    den = float(e @ e)
    return 1.0 - 0.5 * float(d @ d) / den if den > 0 else 0.0


@records_call("xtpcse")
@accepts_aliases(entity="id", covariates="x")
def xtpcse(
    data: pd.DataFrame,
    y: str,
    x: Union[str, Sequence[str]],
    id: str,
    time: str,
    correlation: str = "independent",
    rhotype: str = "regress",
    np1: bool = False,
    hetonly: bool = False,
    independent: bool = False,
    pairwise: bool = False,
    nmk: bool = False,
    noconstant: bool = False,
    alpha: float = 0.05,
) -> EconometricResults:
    """
    Linear regression with panel-corrected standard errors.

    Equivalent to Stata's ``xtpcse y x, correlation() rhotype() np1
    hetonly independent pairwise nmk``: OLS (or Prais-Winsten under AR(1)
    disturbances) with standard errors that allow the disturbances to be
    heteroskedastic across panels and contemporaneously correlated between
    them (Beck and Katz 1995).

    Parameters
    ----------
    data : pd.DataFrame
    y : str
        Dependent variable.
    x : str or list of str
        Regressors (a constant is added unless ``noconstant``). Collinear
        ones are omitted with a note and listed in
        ``model_info['omitted']``; which one goes follows Stata, see Notes.
    id, time : str
        Panel and time identifiers (integer-spaced time; a gap breaks the
        AR(1) chain, as in Stata).
    correlation : {'independent', 'ar1', 'psar1'}, default 'independent'
        Within-panel autocorrelation: none (OLS), a common AR(1)
        coefficient, or panel-specific ones (Prais-Winsten).
    rhotype : {'regress', 'freg', 'tscorr', 'dw'}, default 'regress'
        How each panel's AR(1) coefficient is computed from the OLS
        residuals. As in Stata, each panel's coefficient is truncated to
        [-1, 1] (with a ``RuntimeWarning``; the panels are listed in
        ``model_info['rho_truncated']``) before the common coefficient is
        averaged or the panel-specific ones are used.
    np1 : bool, default False
        With ``correlation='ar1'``, weight the panel coefficients by
        ``T_i`` instead of ``T_i - 1`` in the common coefficient.
    hetonly : bool, default False
        Panel heteroskedasticity only (no contemporaneous correlation).
    independent : bool, default False
        One disturbance variance for all observations.
    pairwise : bool, default False
        Estimate each covariance from the periods two panels share, instead
        of only the periods all panels share (``casewise``). A pair without a
        common period gets covariance 0, with a warning, as in Stata.
    nmk : bool, default False
        Normalise by ``N - k`` instead of ``N``.
    noconstant : bool, default False
    alpha : float, default 0.05

    Returns
    -------
    EconometricResults
        Coefficients with z inference. ``model_info`` holds the AR(1)
        coefficient(s) (``rho``), the panel covariance ``sigma`` (an array),
        the number of panels and the periods used for it.

    Notes
    -----
    Of a set of collinear regressors the one with the least variation goes
    (``x`` rather than ``2 * x``), whatever the order in ``x=``. This is what
    Stata's ``xtpcse`` does; ``sp.regress`` omits the one written last unless
    ``collinear='stata'``. With ``correlation='ar1'`` or ``'psar1'`` the
    choice is made on the transformed data, where the constant can be the
    column that goes. Fitted values and the other coefficients do not depend
    on the choice when the dependence does not involve them.

    When two columns have exactly the same variation (a dummy and its
    complement) Stata's choice is decided by rounding error. The one written
    first is kept here, which is what Stata does for most pairs of dummies
    but not for all, so the omitted column can differ. The fit is the same.
    Only an exact dependence is acted on: the square and the cube of a calendar
    year are estimated, where Stata omits one of them as too close.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> m, T = 8, 25
    >>> common = rng.normal(size=T)
    >>> df = pd.DataFrame({"id": np.repeat(np.arange(m), T),
    ...                    "t": np.tile(np.arange(T), m)})
    >>> df["x"] = rng.normal(size=m * T)
    >>> df["y"] = 1 + 0.5 * df["x"] + common[df["t"]] + rng.normal(size=m * T)
    >>> fit = sp.xtpcse(df, y="y", x="x", id="id", time="t")
    >>> list(fit.params.index)
    ['x', '_cons']

    References
    ----------
    beck1995what
    """
    corr = str(correlation).lower()
    if corr not in ("independent", "ar1", "psar1"):
        raise MethodIncompatibility(
            f"xtpcse: correlation must be 'independent', 'ar1' or 'psar1'; "
            f"got {correlation!r}.",
        )
    how = str(rhotype).lower()
    if how not in ("regress", "freg", "tscorr", "dw"):
        raise MethodIncompatibility(
            f"xtpcse: rhotype must be 'regress', 'freg', 'tscorr' or 'dw'; "
            f"got {rhotype!r}.",
        )
    if hetonly and independent:
        raise MethodIncompatibility(
            "xtpcse: hetonly and independent are alternatives; pass one.",
        )
    xs = [x] if isinstance(x, str) else list(x)
    check_columns(data, {"y": y, "x": xs, "id": id, "time": time}, function="xtpcse")
    refuse_label_columns(data, [y] + xs, function="xtpcse")
    df = data.loc[data[[y, id, time] + xs].notna().all(axis=1)]
    df = df.sort_values([id, time], kind="mergesort")
    if df.duplicated([id, time]).any():
        raise MethodIncompatibility(
            "xtpcse: repeated time values within a panel.",
            recovery_hint="Each (id, time) pair must appear once.",
        )
    pcodes, panels = pd.factorize(df[id], sort=True)
    tcodes, periods = pd.factorize(df[time], sort=True)
    m, nT = len(panels), len(periods)
    if m < 2:
        raise DataInsufficient("xtpcse: needs at least two panels.")
    N = len(df)
    yv = df[y].to_numpy(dtype=float)
    cols = [df[v].to_numpy(dtype=float) for v in xs]
    names = list(xs)
    if not noconstant:
        cols.append(np.ones(N))
        names.append("_cons")
    X = np.column_stack(cols)
    k = X.shape[1]
    tval = df[time].to_numpy()
    prev_same = np.r_[False, pcodes[1:] == pcodes[:-1]]
    try:
        step = np.r_[np.nan, np.diff(tval.astype(float))]
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            "xtpcse: time must be numeric (integer-spaced periods).",
        ) from exc
    gap_free = prev_same & (step == 1)

    info: Dict[str, Any] = {"correlation": corr, "n_panels": m, "n_periods": nT}
    if corr == "independent":
        Xs, ys = X, yv
    else:
        if not gap_free.any():
            # rho is estimated from consecutive periods (t, t + 1); none
            # exist when time steps by more than 1 (years coded 2000, 2002 ..)
            raise DataInsufficient(
                f"xtpcse(correlation={corr!r}): no two consecutive periods "
                "(t and t + 1) in any panel, so the autocorrelation cannot be "
                "estimated.",
                recovery_hint="Code time in unit steps (e.g. rank the "
                "periods) or use correlation='independent'.",
            )
        b_ols = scaled_lstsq(X, yv)
        e = yv - X @ b_ols
        rho_i = np.zeros(m)
        pairs = np.zeros(m)
        for i in range(m):
            sel = pcodes == i
            rho_i[i] = _rho_panel(e[sel], gap_free[sel], how)
            pairs[i] = gap_free[sel].sum()
        # Stata xtpcse truncates each panel's coefficient to [-1, 1] before
        # it is averaged (ar1) or used (psar1); |rho| > 1 makes the
        # Prais-Winsten weight sqrt(1 - rho^2) undefined
        outside = np.abs(rho_i) > 1.0
        if outside.any():
            warnings.warn(
                f"xtpcse: the AR(1) coefficient of {int(outside.sum())} "
                f"panel(s) ({', '.join(str(p) for p in panels[outside])}) "
                f"lies outside [-1, 1] (rhotype={how!r}); truncated to "
                "[-1, 1] as in Stata xtpcse.",
                RuntimeWarning,
                stacklevel=2,
            )
            info["rho_truncated"] = [str(p) for p in panels[outside]]
            rho_i = np.clip(rho_i, -1.0, 1.0)
        if corr == "ar1":
            # Stata weights each panel by its number of consecutive pairs
            # (T_i - 1 on a panel without gaps; one more with np1), not by
            # T_i - 1 as its manual says for unbalanced panels
            w = pairs + 1.0 if np1 else pairs
            rho_used = np.full(m, float(np.sum(w * rho_i) / np.sum(w)))
            info["rho"] = float(rho_used[0])
        else:
            rho_used = rho_i
            info["rho"] = dict(zip([str(p) for p in panels], rho_i.tolist()))
        r = rho_used[pcodes]
        # Prais-Winsten: the first observation of a run is scaled by
        # sqrt(1 - rho^2), the others quasi-differenced
        lagy = np.r_[np.nan, yv[:-1]]
        lagX = np.vstack([np.full((1, k), np.nan), X[:-1]])
        ys = np.where(gap_free, yv - r * lagy, np.sqrt(1 - r * r) * yv)
        Xs = np.where(
            gap_free[:, None], X - r[:, None] * lagX, np.sqrt(1 - r * r)[:, None] * X
        )
    # Stata runs regress on the (transformed) data and lets it choose the
    # column to omit. After the Prais-Winsten transform the constant is a
    # column like any other, so it can be the one that goes.
    kept, omitted = largest_columns(
        Xs, names, intercept=not noconstant and corr == "independent"
    )
    if omitted:
        if not kept:
            raise DataInsufficient(
                "xtpcse: every regressor is zero in the estimation sample.",
                recovery_hint="Pass at least one regressor that varies.",
                diagnostics={"omitted": omitted},
            )
        warn_omitted("xtpcse", omitted, stacklevel=5)
        X, Xs = X[:, kept], Xs[:, kept]
        names = [names[j] for j in kept]
        k = X.shape[1]
    info["omitted"] = omitted
    # orthonormal columns Q = Xs G: a design close to collinear (powers of a
    # calendar year) is beyond the normal equations
    Q, G = scaled_qr(Xs)
    beta = G @ (Q.T @ ys)
    e = ys - Xs @ beta
    denom_adj = (N - k) if nmk else N

    if independent:
        s2 = float(e @ e) / denom_adj
        V = s2 * (G @ G.T)
        info["sigma2"] = s2
    else:
        E = np.full((m, nT), np.nan)
        E[pcodes, tcodes] = e
        if hetonly:
            Ti = np.bincount(pcodes, minlength=m).astype(float)
            s2_i = np.nansum(E * E, axis=1) / Ti
            if nmk:
                s2_i = s2_i * N / (N - k)
            S = np.diag(s2_i)
        else:
            if pairwise:
                obs = np.isfinite(E).astype(float)
                E0 = np.where(np.isfinite(E), E, 0.0)
                Tij = obs @ obs.T
                with np.errstate(divide="ignore", invalid="ignore"):
                    S = (E0 @ E0.T) / Tij
                apart = int(np.sum(np.triu(Tij == 0)))
                if apart:
                    S[Tij == 0] = 0.0
                    warn(
                        AssumptionWarning,
                        f"xtpcse: {apart} pair(s) of panels share no period; "
                        "their disturbance covariance is taken as 0, as in Stata.",
                        recovery_hint="Use hetonly=True to leave out every "
                        "covariance between panels.",
                        diagnostics={"pairs_without_common_period": apart},
                        stacklevel=3,
                    )
                info["periods_used"] = None
            else:
                common = np.all(np.isfinite(E), axis=0)
                Tc = int(common.sum())
                if Tc == 0:
                    raise DataInsufficient(
                        "xtpcse: no period is observed for every panel, so "
                        "the casewise covariance has no data.",
                        recovery_hint="Pass pairwise=True or hetonly=True.",
                    )
                Ec = E[:, common]
                S = Ec @ Ec.T / Tc
                info["periods_used"] = Tc
            if nmk:
                S = S * N / (N - k)
        meat = np.zeros((k, k))
        Xt = np.zeros((m, k))
        for t in range(nT):
            sel = tcodes == t
            Xt[:] = 0.0
            Xt[pcodes[sel]] = Q[sel]
            meat += Xt.T @ S @ Xt
        V = G @ meat @ G.T
        info["sigma"] = S
    se = np.sqrt(np.clip(np.diag(V), 0.0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = beta / se
    resid_raw = yv - X @ beta
    r2 = 1.0 - float(resid_raw @ resid_raw) / float(np.sum((yv - yv.mean()) ** 2))
    info.update(
        model_type="Panel-corrected SE (xtpcse)",
        hetonly=hetonly,
        independent=independent,
        pairwise=pairwise,
        nmk=nmk,
        r2=r2,
        alpha=alpha,
        id=id,
        time=time,
    )
    return EconometricResults(
        params=pd.Series(beta, index=names),
        std_errors=pd.Series(se, index=names),
        model_info=info,
        data_info={
            "nobs": N,
            "n_obs": N,
            "dependent_var": y,
            "var_cov": V,
            "var_names": names,
            "df_resid": N - k,
            "inference": "z",
        },
        diagnostics={"z": dict(zip(names, z))},
    )
