"""Panel VAR by GMM (Arellano-Bover / Holtz-Eakin, Newey and Rosen) or OLS.

``y_it = A_1 y_i,t-1 + ... + A_p y_i,t-p + mu_i + e_it`` with unit fixed
effects ``mu_i``. The fixed effects are removed by forward orthogonal
deviations (``'fod'``) or first differences (``'fd'``); the lagged
dependent variables, correlated with the transformed error, are
instrumented with the untransformed levels dated early enough, one set of
instruments per period ("GMM-style"). All equations share the instruments;
the two-step estimator weights the stacked moments of all equations by
their joint covariance and reports Windmeijer-corrected standard errors.
The conventions are those of R's ``panelvar::pvargmm``.

``method='fe'`` is least squares on the within-transformed data, equation
by equation (``panelvar::pvarfeols``, or Stata's ``xtreg, fe`` / ``areg`` of
each variable on the lags).
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from .._result_serialize import ResultProtocolMixin
from ..core._call_record import records_call
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import DataInsufficient, MethodIncompatibility
from ..gmm._dynpanel._estimate import psd_rank

__all__ = ["panel_var", "PanelVARResult"]


def _panelvar_inverse(M: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Inverse of a GMM weight matrix as R ``panelvar`` takes it.

    ``pvargmm`` calls ``MASS::ginv`` when the smallest absolute eigenvalue
    is below ``tol`` (1e-9) and ``solve`` otherwise; ``ginv`` drops the
    singular values below ``sqrt(eps)`` times the largest. The two-step
    weight matrix has one outer product per unit, so with more moments
    than units it is singular, and ``np.linalg.pinv``'s default cutoff
    (1e-15) would keep rounding noise whose size depends on the BLAS.
    """
    M = (M + M.T) / 2.0
    if np.min(np.abs(np.linalg.eigvalsh(M))) < tol:
        return np.asarray(
            np.linalg.pinv(M, rcond=float(np.sqrt(np.finfo(float).eps))),
            dtype=float,
        )
    return np.asarray(np.linalg.inv(M), dtype=float)


def _fod(x: np.ndarray) -> np.ndarray:
    """Forward orthogonal deviations of the rows of ``x`` (all but the last)."""
    n = x.shape[0]
    out = np.empty((n - 1, x.shape[1]))
    tail = np.cumsum(x[::-1], axis=0)[::-1]  # tail[t] = sum_{s >= t} x_s
    for t in range(n - 1):
        c = np.sqrt((n - t - 1) / (n - t))
        out[t] = c * (x[t] - tail[t + 1] / (n - t - 1))
    return out


def _unit_blocks(
    y: np.ndarray, lags: int, transform: str, max_lag: Optional[int], collapse: bool
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Transformed outcome, regressors and instruments of one unit."""
    T, K = y.shape
    p = lags
    if transform == "fod":
        # equations at t = p .. T-2 (0-based); regressors FOD of y_{t-j}
        Ys = _fod(y[p:])
        Xs = np.column_stack([_fod(y[p - j : T - j]) for j in range(1, p + 1)])
        times = list(range(p, T - 1))
        first_inst = 1  # levels dated t-1 and earlier
    else:
        dy = np.diff(y, axis=0)  # dy[s] = y_{s+1} - y_s
        # equations at t = p+1 .. T-1: dy_t on dy_{t-1} .. dy_{t-p}
        Ys = dy[p:]
        Xs = np.column_stack([dy[p - j : T - 1 - j] for j in range(1, p + 1)])
        times = list(range(p + 1, T))
        first_inst = 2  # levels dated t-2 and earlier
    blocks = []
    for t in times:
        dates = list(range(t - first_inst, -1, -1))
        if max_lag is not None:
            dates = dates[:max_lag]
        blocks.append(np.concatenate([y[s] for s in dates]) if dates else np.empty(0))
    if collapse:
        width = max(b.size for b in blocks)
        Z = np.zeros((len(times), width))
        for j, b in enumerate(blocks):
            Z[j, : b.size] = b
    else:
        width = sum(b.size for b in blocks)
        Z = np.zeros((len(times), width))
        pos = 0
        for j, b in enumerate(blocks):
            Z[j, pos : pos + b.size] = b
            pos += b.size
    return Ys, Xs, Z


class PanelVARResult(ResultProtocolMixin):
    """Fitted panel VAR (:func:`panel_var`).

    Attributes
    ----------
    coefs : pandas.DataFrame
        Rows the regressors (``L1.<y>`` ...), columns the equations.
    std_errors : pandas.DataFrame
        Robust one-step standard errors, or Windmeijer-corrected two-step
        ones.
    params, vcov : the coefficients stacked equation by equation
        (``'<equation>:<regressor>'``) and their covariance.
    hansen : dict or None
        Two-step fits with over-identifying restrictions: Hansen's J test
        (``statistic``, ``df``, ``pvalue``) at the two-step estimate with
        the two-step weight matrix. None after a one-step fit (whose weight
        matrix is not efficient) or with exact identification.
    n_obs, n_groups, n_instruments : int
    method : {'gmm', 'fe'}
    sigma_u : pandas.DataFrame or None
        Covariance of the innovations across equations. ``method='fe'``:
        of the within residuals, with the divisor of the standard errors.
        GMM: of the transformed residuals with divisor ``n_obs`` minus the
        coefficients of one equation, halved after ``transformation='fd'``
        (the difference of two innovations has twice their variance).
    df_resid : int or None
        ``method='fe'``: degrees of freedom of the t distribution.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> rows = []
    >>> for i in range(100):
    ...     y = rng.normal(size=2)
    ...     for t in range(8):
    ...         y = np.array([[0.5, 0.1], [0.2, 0.3]]) @ y + rng.normal(size=2)
    ...         rows.append((i, t, *y))
    >>> df = pd.DataFrame(rows, columns=["id", "t", "a", "b"])
    >>> fit = sp.panel_var(df, ["a", "b"], "id", "t", steps="onestep")
    >>> isinstance(fit, sp.PanelVARResult)
    True
    """

    def __init__(self, **f: Any) -> None:
        self.var_names: List[str] = f["var_names"]
        self.lags: int = f["lags"]
        self.transformation: str = f["transformation"]
        self.steps: str = f["steps"]
        self.coefs: pd.DataFrame = f["coefs"]
        self.vcov: pd.DataFrame = f["vcov"]
        self.params: pd.Series = f["params"]
        se = np.sqrt(np.clip(np.diag(self.vcov.to_numpy()), 0.0, None))
        self.std_errors = pd.DataFrame(
            se.reshape(self.coefs.shape, order="F"),
            index=self.coefs.index,
            columns=self.coefs.columns,
        )
        self.hansen: Optional[Dict[str, float]] = f["hansen"]
        self.n_obs: int = f["n_obs"]
        self.n_groups: int = f["n_groups"]
        self.n_instruments: int = f["n_instruments"]
        self.method: str = f.get("method", "gmm")
        self.vce: str = f.get("vce", "robust")
        self.df_resid: Optional[int] = f.get("df_resid")
        self.sigma_u: Optional[pd.DataFrame] = f.get("sigma_u")

    @property
    def pvalues(self) -> pd.DataFrame:
        """Two-sided p-values of ``coefs / std_errors``: standard normal
        after GMM, t with ``df_resid`` degrees of freedom after
        ``method='fe'``."""
        z = (self.coefs / self.std_errors).abs()
        dist = stats.norm if self.df_resid is None else stats.t(self.df_resid)
        return pd.DataFrame(2.0 * dist.sf(z), index=z.index, columns=z.columns)

    def lag_matrices(self) -> List[np.ndarray]:
        """``A_1 .. A_p`` (K x K; row = equation)."""
        k = len(self.var_names)
        B = self.coefs.to_numpy(dtype=float)
        return [B[j * k : (j + 1) * k, :].T for j in range(self.lags)]

    def stability(self) -> pd.DataFrame:
        """Eigenvalues of the companion matrix; ``attrs['stable']`` is True
        when all lie inside the unit circle."""
        k, p = len(self.var_names), self.lags
        comp = np.zeros((k * p, k * p))
        comp[:k, :] = np.hstack(self.lag_matrices())
        if p > 1:
            comp[k:, :-k] = np.eye(k * (p - 1))
        eig = np.linalg.eigvals(comp)
        eig = eig[np.argsort(-np.abs(eig), kind="stable")]
        out = pd.DataFrame(
            {"real": eig.real, "imaginary": eig.imag, "modulus": np.abs(eig)}
        )
        out.attrs["stable"] = bool(np.all(np.abs(eig) < 1.0))
        return out

    def irf(
        self,
        horizon: int = 10,
        kind: Literal["orthogonal", "generalized", "unit"] = "orthogonal",
    ) -> pd.DataFrame:
        """Impulse responses, one row per horizon, impulse and response.

        Parameters
        ----------
        horizon : int, default 10
            Last period after the shock; the impact is period 0.
        kind : {'orthogonal', 'generalized', 'unit'}, default 'orthogonal'
            Shock of one standard deviation orthogonalised by the Cholesky
            factor of ``sigma_u`` in the order of the variables; the
            generalized response, which does not depend on that order; or a
            shock of one unit to one innovation, the others unchanged.

        Returns
        -------
        pandas.DataFrame
            ``horizon``, ``impulse``, ``response``, ``irf``.

        Notes
        -----
        These are ``oirf`` and ``girf`` of R ``panelvar`` after the forward
        orthogonal transformation. After first differences ``panelvar``
        takes the variance of the differenced residuals for that of the
        innovations, so its responses are ``sqrt(2)`` times these.
        """
        if isinstance(horizon, bool) or int(horizon) != horizon or horizon < 0:
            raise MethodIncompatibility(
                f"PanelVARResult.irf: horizon must be a whole number, got {horizon!r}.",
                recovery_hint="horizon=10 traces ten periods after the shock.",
            )
        k = len(self.var_names)
        if kind == "unit":
            impact = np.eye(k)
        else:
            if kind not in ("orthogonal", "generalized"):
                raise MethodIncompatibility(
                    f"PanelVARResult.irf: unknown kind {kind!r}.",
                    recovery_hint="Use 'orthogonal', 'generalized' or 'unit'.",
                )
            assert self.sigma_u is not None
            sigma = self.sigma_u.to_numpy(dtype=float)
            if kind == "orthogonal":
                impact = np.linalg.cholesky(sigma)
            else:
                impact = sigma / np.sqrt(np.diag(sigma))
        lags = self.lag_matrices()
        psi = [np.eye(k)]
        for h in range(1, int(horizon) + 1):
            psi.append(
                sum(
                    (lags[j] @ psi[h - 1 - j] for j in range(min(h, self.lags))),
                    np.zeros((k, k)),
                )
            )
        rows = [
            (h, shock, response, theta[i, j])
            for h, theta in enumerate(p @ impact for p in psi)
            for j, shock in enumerate(self.var_names)
            for i, response in enumerate(self.var_names)
        ]
        return pd.DataFrame(rows, columns=["horizon", "impulse", "response", "irf"])

    def summary(self) -> str:
        """Coefficients, standard errors and Hansen's J."""
        head = f"Panel VAR({self.lags}), "
        if self.method == "fe":
            head += (
                f"fixed-effects OLS ({self.vce} standard errors): "
                f"{self.n_obs} obs, {self.n_groups} groups"
            )
        else:
            head += (
                f"GMM {self.steps}, transformation "
                f"{self.transformation}: {self.n_obs} obs, {self.n_groups} groups, "
                f"{self.n_instruments} instruments"
            )
        lines = [head]
        for eq in self.var_names:
            tab = pd.DataFrame({"coef": self.coefs[eq], "se": self.std_errors[eq]})
            lines += [f"-- {eq}", tab.to_string(float_format=lambda v: f"{v:.6g}")]
        h = self.hansen
        if h is not None:
            lines.append(
                f"Hansen J = {h['statistic']:.4f}, df = {h['df']:.0f}, "
                f"p = {h['pvalue']:.4f}"
            )
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"PanelVARResult(lags={self.lags}, n_obs={self.n_obs}, "
            f"n_groups={self.n_groups})"
        )


def _panel_var_fe(
    frame: pd.DataFrame,
    names: List[str],
    id: str,
    time: str,
    lags: int,
    vce: Optional[str],
) -> PanelVARResult:
    """Within-transformed OLS, equation by equation."""
    from ..core._vcov_spec import parse_se_request
    from ..panel._fd_periods import fd_clock
    from ..utils.tsops import TimeClock

    req = parse_se_request(
        vce, None, function="panel_var", supported=("nonrobust", "robust")
    )
    if frame.duplicated([id, time]).any():
        raise MethodIncompatibility(
            "panel_var: some unit has two rows for the same period.",
            recovery_hint="One row per unit and period.",
        )
    # a lag is one step of the panel's clock (its distinct periods, or the
    # delta of sp.xtset), the rule of sp.panel(method='fd')
    step = fd_clock(frame, time, id).values
    grid = pd.DataFrame({"unit": frame[id].to_numpy(), "period": step})
    keep = np.isfinite(step) & frame[id].notna().to_numpy()
    frame, grid = frame.loc[keep], grid.loc[keep]
    clock = TimeClock(grid, "unit", "period")
    Y = frame[names].to_numpy(dtype=float)
    X = np.column_stack(
        [
            clock.at(Y[:, j], -lag)
            for lag in range(1, lags + 1)
            for j in range(Y.shape[1])
        ]
    )
    ok = np.isfinite(Y).all(axis=1) & np.isfinite(X).all(axis=1)
    codes, units = pd.factorize(frame[id].to_numpy()[ok], sort=True)
    Y, X = Y[ok], X[ok]
    n, G, k = len(Y), len(units), X.shape[1]
    df = n - G - k
    if df <= 0:
        raise DataInsufficient(
            f"panel_var: {n} complete rows of {G} unit(s) do not identify {k} "
            "lag coefficients and the unit effects.",
            recovery_hint="Use fewer lags, or more periods per unit.",
        )
    count = np.bincount(codes).astype(float)[:, None]

    def within(a: np.ndarray) -> np.ndarray:
        total = np.zeros((G, a.shape[1]))
        np.add.at(total, codes, a)
        return np.asarray(a - (total / count)[codes])

    Yw, Xw = within(Y), within(X)
    scale = np.linalg.norm(Xw, axis=0)
    if np.any(scale <= 1e-12 * np.linalg.norm(X, axis=0)) or (
        _matrix_rank(Xw / np.where(scale > 0, scale, 1.0)) < k
    ):
        raise DataInsufficient(
            "panel_var: the lagged variables are collinear after removing the "
            "unit means.",
            recovery_hint="Drop a variable that is constant within units or a "
            "combination of the others.",
        )
    B, *_ = _lstsq(Xw, Yw, rcond=None)
    E = Yw - Xw @ B
    XXi = np.linalg.inv(Xw.T @ Xw)
    sigma = E.T @ E / df
    df_t = df
    if req.kind == "robust":
        K = Y.shape[1]
        score = np.zeros((G, k * K))
        np.add.at(score, codes, np.hstack([Xw * E[:, [j]] for j in range(K)]))
        bread = np.kron(np.eye(K), XXi)
        # the constant counts as a parameter, as in Stata's xtreg, fe
        factor = G / (G - 1) * (n - 1) / (n - k - 1)
        V = factor * bread @ (score.T @ score) @ bread
        df_t = G - 1
    else:
        V = np.kron(sigma, XXi)
    rows = [f"L{j}.{v}" for j in range(1, lags + 1) for v in names]
    labels = [f"{eq}:{r}" for eq in names for r in rows]
    return PanelVARResult(
        var_names=names,
        lags=lags,
        transformation="within",
        steps="ols",
        method="fe",
        vce=req.kind,
        coefs=pd.DataFrame(B, index=rows, columns=names),
        vcov=pd.DataFrame(V, index=labels, columns=labels),
        params=pd.Series(B.ravel(order="F"), index=labels),
        hansen=None,
        n_obs=int(n),
        n_groups=int(G),
        n_instruments=0,
        df_resid=int(df_t),
        sigma_u=pd.DataFrame(sigma, index=names, columns=names),
    )


@records_call("panel_var")
def panel_var(
    data: pd.DataFrame,
    variables: Sequence[str],
    id: str,
    time: str,
    *,
    lags: int = 1,
    transformation: str = "fod",
    steps: str = "twostep",
    max_instr_lags: Optional[int] = None,
    collapse: bool = False,
    method: str = "gmm",
    vce: Optional[str] = None,
) -> PanelVARResult:
    """Panel vector autoregression with unit fixed effects, by GMM or OLS.

    ==============================================  =========================
    Call                                            R ``panelvar``
    ==============================================  =========================
    ``sp.panel_var(df, ['y1', 'y2'], 'id', 'year',  ``pvargmm(c("y1","y2"),
    lags=1)``                                       lags=1, transformation=
                                                    "fod", steps="twostep",
                                                    system_instruments=FALSE,
                                                    max_instr_dependent_vars=
                                                    99, min_instr_dependent_
                                                    vars=2)``
    ``sp.panel_var(df, ['y1', 'y2'], 'id', 'year',  ``pvarfeols(c("y1",
    lags=1, method='fe')``                          "y2"), lags=1)``
    ==============================================  =========================

    Parameters
    ----------
    data : pandas.DataFrame
        Long panel: one row per unit and period.
    variables : list of str
        The endogenous variables.
    id, time : str
        Unit and period columns. GMM needs a balanced panel (every unit
        observed in every period, no missing values); ``method='fe'`` does
        not.
    lags : int, default 1
    transformation : {'fod', 'fd'}, default 'fod'
        Forward orthogonal deviations (levels dated ``t - 1`` and earlier
        are instruments) or first differences (``t - 2`` and earlier).
    steps : {'onestep', 'twostep'}, default 'twostep'
        One-step GMM (weights ``(sum Z' H Z)^{-1}``, ``H = I`` for
        ``'fod'`` and the first-difference covariance for ``'fd'``) with
        robust standard errors, or two-step GMM with Windmeijer-corrected
        standard errors.
    max_instr_lags : int, optional
        Use only the most recent ``max_instr_lags`` instrument dates per
        equation (all by default).
    collapse : bool, default False
        One instrument per lag distance instead of one per period and lag.
    method : {'gmm', 'fe'}, default 'gmm'
        ``'fe'`` (or ``'ols'``) is least squares after subtracting each
        unit's means: every equation is ``xtreg y L(1/p).(y1 y2 ...), fe``.
        The within transformation correlates the lagged variables with the
        error, so the estimate is biased by a term of order ``1/T``
        [@nickell1981biases]: use it when the panel is long, and GMM when it
        is short. The options ``transformation``, ``steps``,
        ``max_instr_lags`` and ``collapse`` are for GMM only. A lag is the
        value one period earlier, so a gap costs the rows that need it.
    vce : {'nonrobust', 'robust'}, optional
        ``method='fe'`` only. ``'nonrobust'`` (default) is the classical
        covariance with ``n_obs - n_groups - k`` degrees of freedom, joint
        over the equations; ``'robust'`` clusters on the unit with the
        factor ``G/(G-1) * (N-1)/(N-k-1)`` of ``xtreg, fe vce(robust)``. GMM
        standard errors are always robust.

    Returns
    -------
    PanelVARResult

    Raises
    ------
    MethodIncompatibility
        Unknown options, an unbalanced panel (GMM), repeated unit-period
        rows.
    DataInsufficient
        Too few periods for the lags and the transformation.

    Notes
    -----
    In ``panelvar`` terms the defaults are ``min_instr_dependent_vars =
    2`` with all available lags; ``max_instr_lags = L`` corresponds to
    ``max_instr_dependent_vars = L + 1``. The two-step weight matrix is the
    inverse of ``sum_i g_i g_i'`` with ``g_i`` the one-step moments of all
    equations stacked, and a generalised inverse when it is singular (as
    ``panelvar`` does, with a warning there).

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> rows = []
    >>> for i in range(200):
    ...     mu = rng.normal(size=2); y = mu + rng.normal(size=2)
    ...     for t in range(12):
    ...         y = mu + np.array([[0.5, 0.1], [0.2, 0.3]]) @ y + rng.normal(size=2)
    ...         rows.append((i, t, *y))
    >>> df = pd.DataFrame(rows, columns=["id", "t", "a", "b"])
    >>> fit = sp.panel_var(df, ["a", "b"], "id", "t", steps="onestep")
    >>> bool(fit.stability().attrs["stable"])
    True
    """
    names = [str(v) for v in variables]
    if method not in ("gmm", "fe", "ols"):
        raise MethodIncompatibility(
            f"panel_var: method must be 'gmm' or 'fe', got {method!r}.",
            recovery_hint="'fe' (same as 'ols') is within-transformed OLS.",
        )
    if method == "gmm" and vce not in (None, "robust"):
        raise MethodIncompatibility(
            "panel_var: the GMM standard errors are robust (Windmeijer-corrected "
            f"for two steps); vce={vce!r} is an option of method='fe'.",
            recovery_hint="Leave vce= out, or pass method='fe'.",
        )
    if method != "gmm":
        given = {
            "transformation": transformation != "fod",
            "steps": steps != "twostep",
            "max_instr_lags": max_instr_lags is not None,
            "collapse": bool(collapse),
        }
        if any(given.values()):
            raise MethodIncompatibility(
                f"panel_var: {[k for k, v in given.items() if v]} are options of "
                f"the GMM estimator and do nothing with method={method!r}.",
                recovery_hint="Leave them out, or use method='gmm'.",
            )
    if transformation not in ("fod", "fd"):
        raise MethodIncompatibility(
            f"panel_var: transformation must be 'fod' or 'fd', got {transformation!r}.",
            recovery_hint="'fod' keeps more observations in unbalanced designs.",
        )
    if steps not in ("onestep", "twostep"):
        raise MethodIncompatibility(
            f"panel_var: steps must be 'onestep' or 'twostep', got {steps!r}.",
            recovery_hint="'twostep' reports Windmeijer-corrected errors.",
        )
    if isinstance(lags, bool) or int(lags) != lags or lags < 1:
        raise MethodIncompatibility(
            f"panel_var: lags must be a positive integer, got {lags!r}.",
            recovery_hint="lags=1 is the usual panel VAR.",
        )
    lags = int(lags)
    if max_instr_lags is not None and (
        int(max_instr_lags) != max_instr_lags or max_instr_lags < 1
    ):
        raise MethodIncompatibility(
            "panel_var: max_instr_lags must be a positive integer, "
            f"got {max_instr_lags!r}.",
            recovery_hint="Leave it out to use every available lag.",
        )
    missing = [c for c in names + [id, time] if c not in data.columns]
    if missing:
        raise MethodIncompatibility(
            f"panel_var: column(s) {missing} are not in the data.",
            recovery_hint="Check variables=, id= and time=.",
        )
    frame = data[[id, time] + names]
    if method != "gmm":
        return _panel_var_fe(frame, names, id, time, lags, vce)
    if frame[names].isna().any().any():
        raise MethodIncompatibility(
            "panel_var: the variables have missing values; the GMM "
            "instruments here assume a balanced panel.",
            recovery_hint="Drop units with gaps or impute first.",
        )
    if frame.duplicated([id, time]).any():
        raise MethodIncompatibility(
            "panel_var: some unit has two rows for the same period.",
            recovery_hint="One row per unit and period.",
        )
    periods = np.sort(frame[time].unique())
    counts = frame.groupby(id)[time].nunique()
    if (counts != periods.size).any():
        raise MethodIncompatibility(
            "panel_var: the panel is unbalanced "
            f"({int((counts != periods.size).sum())} "
            f"unit(s) lack some of the {periods.size} periods).",
            recovery_hint="Restrict to a balanced stretch of periods.",
        )
    T = periods.size
    min_T = lags + (2 if transformation == "fod" else 3)
    if T < min_T:
        raise DataInsufficient(
            f"panel_var: {T} periods are too few for {lags} lag(s) with "
            f"transformation {transformation!r}.",
            recovery_hint="Use fewer lags.",
        )
    K = len(names)
    units = []
    for _, g in frame.sort_values([id, time]).groupby(id, sort=True):
        y = g[names].to_numpy(dtype=float)
        units.append(
            _unit_blocks(y, lags, transformation, max_instr_lags, bool(collapse))
        )
    n_eq = units[0][0].shape[0]
    if transformation == "fod":
        H = np.eye(n_eq)
    else:
        H = 2.0 * np.eye(n_eq) - np.eye(n_eq, k=1) - np.eye(n_eq, k=-1)
    XZ = sum(X.T @ Z for _, X, Z in units)
    ZY = sum(Z.T @ Y for Y, _, Z in units)
    ZHZ = sum(Z.T @ H @ Z for _, _, Z in units)
    W1 = _panelvar_inverse(ZHZ)
    A1 = XZ @ W1 @ XZ.T
    m = XZ.shape[0]
    if _matrix_rank(A1) < m:
        raise DataInsufficient(
            "panel_var: the instruments do not identify the lag coefficients.",
            recovery_hint="Use more periods or allow more instrument lags.",
        )
    B1 = np.linalg.solve(A1, XZ @ W1 @ ZY)
    L = XZ.shape[1]

    def moments(B: np.ndarray) -> List[np.ndarray]:
        return [
            np.concatenate([Z.T @ (Y[:, k] - X @ B[:, k]) for k in range(K)])
            for Y, X, Z in units
        ]

    g1 = moments(B1)
    S1 = sum(np.outer(v, v) for v in g1)
    W1s = np.kron(np.eye(K), W1)
    XZs = np.kron(np.eye(K), XZ)
    A1s_inv = np.linalg.inv(XZs @ W1s @ XZs.T)
    V1 = A1s_inv @ XZs @ W1s @ S1 @ W1s @ XZs.T @ A1s_inv
    hansen: Optional[Dict[str, float]] = None
    if steps == "onestep":
        B, V = B1, V1
    else:
        W2 = _panelvar_inverse(np.asarray(S1, dtype=float))
        V2 = np.linalg.inv(XZs @ W2 @ XZs.T)
        b2 = V2 @ XZs @ W2 @ ZY.ravel(order="F")
        B = b2.reshape((m, K), order="F")
        gbar = sum(moments(B))
        D = np.zeros((m * K, m * K))
        for j in range(m * K):
            k, col = divmod(j, m)
            dO = np.zeros_like(S1)
            for (Y, X, Z), gi in zip(units, g1):
                dg = np.zeros(gi.size)
                dg[k * L : (k + 1) * L] = -Z.T @ X[:, col]
                dO += np.outer(dg, gi) + np.outer(gi, dg)
            D[:, j] = -V2 @ XZs @ W2 @ dO @ W2 @ gbar
        V = V2 + D @ V2 + V2 @ D.T + D @ V1 @ D.T
        # redundant instrument columns add no moment condition
        df = (psd_rank(sum(Z.T @ Z for _, _, Z in units)) - m) * K
        if df > 0:
            J = float(gbar @ W2 @ gbar)
            hansen = {
                "statistic": J,
                "df": float(df),
                "pvalue": float(stats.chi2.sf(J, df)),
            }
    U = np.vstack([Y - X @ B for Y, X, _ in units])
    sigma = U.T @ U / (len(U) - m) if len(U) > m else np.full((K, K), np.nan)
    if transformation == "fd":
        sigma = sigma / 2.0
    rows = [f"L{j}.{v}" for j in range(1, lags + 1) for v in names]
    labels = [f"{eq}:{r}" for eq in names for r in rows]
    return PanelVARResult(
        var_names=names,
        lags=lags,
        transformation=transformation,
        steps=steps,
        coefs=pd.DataFrame(B, index=rows, columns=names),
        vcov=pd.DataFrame(V, index=labels, columns=labels),
        params=pd.Series(B.ravel(order="F"), index=labels),
        hansen=hansen,
        n_obs=int(n_eq * len(units)),
        n_groups=len(units),
        n_instruments=int(L),
        sigma_u=pd.DataFrame(sigma, index=names, columns=names),
    )
