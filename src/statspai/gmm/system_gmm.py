"""Linear GMM for a system of equations, each with its own instruments.

``y_m = X_m b_m + u_m`` with ``E[z_m u_m] = 0`` for ``m = 1..M``: the
multiple-equation GMM of Hayashi (2000, ch. 4), of which SUR, 3SLS and
FIVE are the cases with a conditionally homoskedastic weight.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._deferred import stats
from ..core._call_record import records_call
from ..core._term_names import INTERCEPT
from ..exceptions import (
    ConvergenceWarning,
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)
from ..regression.sur import (
    SURResult,
    _centre_system,
    _constrained_gls,
    _constraint_matrix,
    _uncentre,
)

__all__ = ["gmm_system", "GMMSystemResult"]

_METHODS = ("onestep", "twostep", "iterative")
_WEIGHTS = ("robust", "unadjusted", "cluster", "hac")
_FIRST = ("2sls", "identity")
_KERNELS = ("bartlett", "parzen", "quadratic-spectral")


class GMMSystemResult(SURResult):
    """Result of :func:`sp.gmm_system`.

    A :class:`SURResult` (coefficients labelled ``equation:variable``, joint
    covariance in ``vcov``) with Hansen's test ``j_stat``, ``j_df``,
    ``j_pvalue`` of the overidentifying restrictions of the whole system and
    the instruments of each equation in ``instruments``.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> d = pd.DataFrame(rng.normal(size=(300, 3)), columns=["z1", "z2", "x"])
    >>> u = rng.normal(size=300)
    >>> d["p"] = d.z1 + 0.5 * d.z2 + u + rng.normal(size=300)
    >>> d["y"] = 1 + 0.5 * d.p + d.x + u
    >>> d["w"] = 2 - 0.3 * d.x + 0.5 * u + rng.normal(size=300)
    >>> fit = sp.gmm_system(
    ...     {"a": ("y", ["x"], ["p"], ["z1", "z2"]), "b": ("w", ["x"], [])}, d
    ... )
    >>> fit.j_df
    1
    >>> fit.instruments["b"]
    ['Intercept', 'x']
    """

    def __init__(
        self,
        *,
        j_stat: float,
        j_df: int,
        instruments: Dict[str, List[str]],
        wmatrix: str,
        vce: str,
        n_iter: int,
        converged: bool,
        weight_matrix: np.ndarray,
        info: Dict[str, Any],
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._term_owner = "sp.gmm_system"
        self.j_stat = float(j_stat)
        self.j_df = int(j_df)
        self.instruments = instruments
        self.wmatrix = wmatrix
        self.vce = vce
        self.n_iter = int(n_iter)
        self.converged = bool(converged)
        self.weight_matrix = weight_matrix
        self._info = info

    @property
    def j_pvalue(self) -> float:
        """Upper chi-squared tail of ``j_stat``; NaN without overidentifying
        restrictions."""
        if self.j_df <= 0 or not np.isfinite(self.j_stat):
            return float("nan")
        return float(stats.chi2.sf(self.j_stat, self.j_df))

    @property
    def diagnostics(self) -> Dict[str, Any]:
        return {"j_stat": self.j_stat, "j_df": self.j_df, "j_pvalue": self.j_pvalue}

    @property
    def model_info(self) -> Dict[str, Any]:
        info = dict(super().model_info)
        info.update(
            wmatrix=self.wmatrix,
            vce=self.vce,
            n_iter=self.n_iter,
            converged=self.converged,
            n_moments=int(self.weight_matrix.shape[0]),
            **self._info,
        )
        return info

    def tidy(  # type: ignore[override]
        self, conf_level: Optional[float] = None
    ) -> pd.DataFrame:
        """One row per coefficient; ``conf_level`` replaces the level of the
        intervals."""
        low, high = self.conf_int_lower, self.conf_int_upper
        if conf_level is not None:
            if not 0.0 < conf_level < 1.0:
                raise MethodIncompatibility(
                    f"gmm_system: conf_level must lie in (0, 1), got {conf_level!r}.",
                    recovery_hint="0.95 is usual.",
                )
            half = stats.norm.ppf(0.5 + conf_level / 2.0) * self.std_errors
            low, high = self.params - half, self.params + half
        term = [str(t).split(":", 1) for t in self.params.index]
        return pd.DataFrame(
            {
                "equation": [t[0] for t in term],
                "term": [t[1] for t in term],
                "estimate": self.params.to_numpy(),
                "std_error": self.std_errors.to_numpy(),
                "statistic": self.tvalues.to_numpy(),
                "p_value": self.pvalues.to_numpy(),
                "conf_low": low.to_numpy(),
                "conf_high": high.to_numpy(),
            }
        )

    def summary(self) -> str:
        tab = self.tidy()
        wide = max([len(t) for t in tab["term"]] + [12])
        bar = "=" * (wide + 62)
        lines = [
            f"Multiple-equation GMM ({self.method.lower()})",
            bar,
            f"Equations: {self.n_equations}   Observations: {self.n_obs}   "
            f"Moments: {self.weight_matrix.shape[0]}",
            f"Weight: {self.wmatrix}   Std. errors: {self.vce}",
        ]
        if self.j_df > 0 and np.isfinite(self.j_stat):
            lines.append(
                f"Hansen J: chi2({self.j_df}) = {self.j_stat:.4f}"
                f"   p = {self.j_pvalue:.4f}"
            )
        for text in getattr(self, "constraints", []) or []:
            lines.append(f"Constraint: {text}")
        head = (
            f"{'':<{wide}}  {'Coef':>10} {'SE':>10} {'z':>8} {'P>|z|':>7} "
            f"{'lower':>10} {'upper':>10}"
        )
        for eq in self.equations:
            part = tab[tab["equation"] == eq]
            lines += ["", f"{eq} ({self.equations[eq]['dep_var']})", head]
            for r in part.itertuples():
                lines.append(
                    f"{r.term:<{wide}}  {r.estimate:>10.4f} {r.std_error:>10.4f} "
                    f"{r.statistic:>8.2f} {r.p_value:>7.3f} "
                    f"{r.conf_low:>10.4f} {r.conf_high:>10.4f}"
                )
        lines.append(bar)
        return "\n".join(lines)


def _choice(value: Any, allowed: Sequence[str], arg: str) -> str:
    if value not in allowed:
        raise MethodIncompatibility(
            f"gmm_system: {arg}= must be one of {list(allowed)}, got {value!r}.",
            recovery_hint=f"Pick one of {list(allowed)}.",
        )
    return str(value)


def _kernel_weight(kernel: str, j: int, lags: int) -> float:
    """Weight of lag ``j`` at bandwidth ``lags + 1`` (Stata ``hac``)."""
    x = j / (lags + 1.0)
    if kernel == "bartlett":
        return max(1.0 - x, 0.0)
    if kernel == "parzen":
        if x <= 0.5:
            return 1.0 - 6.0 * x**2 + 6.0 * x**3
        return 2.0 * (1.0 - x) ** 3 if x <= 1.0 else 0.0
    a = 6.0 * np.pi * x / 5.0
    return float(3.0 * (np.sin(a) / a - np.cos(a)) / a**2)


class _System:
    """The stacked moments ``g_i = (z_i1 u_i1, ..., z_iM u_iM)``."""

    def __init__(
        self,
        y: List[np.ndarray],
        X: List[np.ndarray],
        Z: List[np.ndarray],
        center: bool,
        groups: Optional[np.ndarray],
        kernel: str,
        lags: int,
    ) -> None:
        self.y, self.X, self.Z = y, X, Z
        self.n = y[0].shape[0]
        self.k_off = np.concatenate([[0], np.cumsum([x.shape[1] for x in X])])
        self.q_off = np.concatenate([[0], np.cumsum([z.shape[1] for z in Z])])
        self.center, self.groups = center, groups
        self.kernel, self.lags = kernel, lags
        q, k = int(self.q_off[-1]), int(self.k_off[-1])
        self.G = np.zeros((q, k))  # minus the derivative of the mean moment
        self.h = np.zeros(q)
        for m in range(len(y)):
            rows = slice(self.q_off[m], self.q_off[m + 1])
            self.G[rows, self.k_off[m] : self.k_off[m + 1]] = Z[m].T @ X[m] / self.n
            self.h[rows] = Z[m].T @ y[m] / self.n

    def residuals(self, b: np.ndarray) -> List[np.ndarray]:
        return [
            self.y[m] - self.X[m] @ b[self.k_off[m] : self.k_off[m + 1]]
            for m in range(len(self.y))
        ]

    def mean_moment(self, b: np.ndarray) -> np.ndarray:
        out: np.ndarray = self.h - self.G @ b
        return out

    def moment_cov(self, b: np.ndarray, kind: str) -> np.ndarray:
        u = self.residuals(b)
        if kind == "unadjusted":
            E = np.column_stack(u)
            sigma = E.T @ E / self.n
            q = self.q_off
            S = np.zeros((int(q[-1]), int(q[-1])))
            for i in range(len(u)):
                for j in range(len(u)):
                    S[q[i] : q[i + 1], q[j] : q[j + 1]] = (
                        sigma[i, j] * (self.Z[i].T @ self.Z[j]) / self.n
                    )
            return S
        g = np.column_stack([z * e[:, None] for z, e in zip(self.Z, u)])
        if self.center:
            g = g - g.mean(axis=0)
        if kind == "cluster":
            assert self.groups is not None
            sums = np.zeros((int(self.groups.max()) + 1, g.shape[1]))
            np.add.at(sums, self.groups, g)
            g = sums
        S = g.T @ g / self.n
        if kind == "hac":
            for j in range(1, self.lags + 1 if self._truncated else self.n):
                w = _kernel_weight(self.kernel, j, self.lags)
                cross = g[j:].T @ g[:-j] / self.n
                S = S + w * (cross + cross.T)
        return np.asarray(S)

    @property
    def _truncated(self) -> bool:
        return self.kernel != "quadratic-spectral"


def _inverse(S: np.ndarray, what: str) -> np.ndarray:
    d = np.sqrt(np.clip(np.diag(S), 0.0, None))
    ok = bool(np.all(d > 0))
    if ok:
        C = S / np.outer(d, d)
        ok = bool(np.linalg.cond(C) < 1e12)
    if not ok:
        raise IdentificationFailure(
            f"gmm_system: {what} is singular.",
            recovery_hint="Look for an instrument that is a combination of the "
            "others in its equation, an exact identity among the equations, or "
            "more moments than clusters; wmatrix='unadjusted' needs fewer "
            "observations per moment.",
        )
    out: np.ndarray = np.linalg.inv(C) / np.outer(d, d)
    return out


def _read_equations(
    equations: Mapping[str, Sequence[Any]],
    instruments: Optional[Sequence[str]],
    constant: bool,
) -> Dict[str, Tuple[str, List[str], List[str]]]:
    """``{name: (dep, regressors, instruments)}`` without the constant."""
    if not isinstance(equations, Mapping) or not equations:
        raise MethodIncompatibility(
            "gmm_system: equations= must be a dict {name: (dep, exog, endog, "
            "instruments)}.",
            recovery_hint="E.g. {'demand': ('q', ['income'], ['p'], ['cost'])}.",
        )
    common = [instruments] if isinstance(instruments, str) else instruments
    out = {}
    for name, spec in equations.items():
        if isinstance(spec, str) or not 2 <= len(spec) <= 4:
            raise MethodIncompatibility(
                f"gmm_system: equation {name!r} must be (dep, exog), (dep, exog, "
                "endog) or (dep, exog, endog, instruments).",
                recovery_hint="Leave the instrument list out for an equation "
                "whose regressors are all exogenous.",
            )
        dep = spec[0]
        lists = [[v] if isinstance(v, str) else list(v or []) for v in spec[1:]]
        exog = lists[0]
        endog = lists[1] if len(lists) > 1 else []
        own = lists[2] if len(lists) > 2 else list(common or [])
        regressors = exog + endog
        if len(set(regressors)) < len(regressors):
            raise MethodIncompatibility(
                f"gmm_system: equation {name!r} lists a regressor twice.",
                recovery_hint="A regressor is either exogenous or endogenous.",
            )
        overlap = [v for v in own if v in endog]
        if overlap:
            raise MethodIncompatibility(
                f"gmm_system: {overlap} are endogenous in equation {name!r} and "
                "cannot be its instruments.",
                recovery_hint="Give that equation its own instrument list, the "
                "fourth entry of the tuple.",
            )
        z = exog + [v for v in dict.fromkeys(own) if v not in exog]
        if len(z) < len(regressors):
            raise IdentificationFailure(
                f"gmm_system: equation {name!r} has {len(endog)} endogenous "
                f"regressor(s) and {len(z) - len(exog)} excluded instrument(s).",
                recovery_hint="The order condition needs at least one excluded "
                "instrument per endogenous regressor of the same equation.",
                diagnostics={"equation": name},
            )
        if not regressors and not constant:
            raise MethodIncompatibility(
                f"gmm_system: equation {name!r} has no regressor.",
                recovery_hint="Add a regressor or constant=True.",
            )
        out[str(name)] = (dep, regressors, z)
    return out


def _is_flag(value: Any, arg: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise MethodIncompatibility(
            f"gmm_system: {arg}= must be True or False, got {value!r}.",
            recovery_hint=f"Pass {arg}=True or {arg}=False.",
        )
    return bool(value)


@records_call("gmm_system")
def gmm_system(
    equations: Mapping[str, Sequence[Any]],
    data: pd.DataFrame,
    instruments: Optional[Sequence[str]] = None,
    *,
    method: str = "twostep",
    wmatrix: str = "robust",
    first_step: str = "2sls",
    vce: Optional[str] = None,
    constraints: Optional[Union[str, Sequence[str]]] = None,
    cluster: Optional[Union[str, Sequence[Any]]] = None,
    kernel: str = "bartlett",
    lags: Optional[int] = None,
    center: bool = False,
    constant: bool = True,
    maxiter: int = 100,
    tol: float = 1e-10,
    alpha: float = 0.05,
) -> GMMSystemResult:
    """
    Linear multiple-equation GMM with equation-specific instruments.

    Every equation is identified by its own moments ``E[z_m u_m] = 0``, and
    the weight matrix uses the covariance of all the moments, across
    equations included. It is what Stata's ``gmm (eq1: ...) (eq2: ...),
    instruments(eq1: ...) instruments(eq2: ...)`` computes for linear
    residuals [@hayashi2000econometrics].

    Parameters
    ----------
    equations : dict
        ``{name: (dep, exog, endog, instruments)}``. ``exog`` are the
        exogenous regressors of the equation, which instrument themselves;
        ``instruments`` its excluded instruments. The last two entries may
        be left out: ``(dep, exog)`` is an equation without endogenous
        regressors, and an equation without its own list takes
        ``instruments=``.
    data : DataFrame
        One row per observation. Rows with a missing value in any variable
        of the system are dropped, as Stata does.
    instruments : list of str, optional
        Excluded instruments of the equations that do not give their own.
    method : {'twostep', 'onestep', 'iterative'}, default 'twostep'
        Stata ``twostep`` / ``onestep`` / ``igmm``.
    wmatrix : {'robust', 'unadjusted', 'cluster', 'hac'}, default 'robust'
        Covariance of the moments whose inverse weights the second step
        (Stata ``wmatrix()``). ``'unadjusted'`` assumes conditional
        homoskedasticity, ``sigma_ij E[z_i z_j']``: 3SLS when all
        equations share their instruments, FIVE when they do not, and SUR
        when every regressor is exogenous and instruments every equation.
    first_step : {'2sls', 'identity'}, default '2sls'
        Weight of the first step: ``(Z_m'Z_m/n)^-1`` for each equation and
        zero across equations (Stata ``winitial(unadjusted,
        independent)``), or the identity.
    vce : {'robust', 'unadjusted', 'cluster', 'hac'}, optional
        Covariance of the moments in the sandwich of the estimates (Stata
        ``vce()``). Default: the same as ``wmatrix``. ``'unadjusted'`` after
        two or more steps is the efficient-GMM formula ``(G'WG)^-1 / n``
        with ``W`` the weight of the last step, as in Stata and in the
        textbooks; the others evaluate the moment covariance again at the
        final estimates.
    constraints : str or list of str, optional
        Linear constraints within or across equations, written as for
        :func:`sp.sureg`: ``"[wage]school = [kww]school"``. A common
        coefficient over equations (the panel form of the estimator) is a
        constraint.
    cluster : str or array-like, optional
        Cluster labels for ``'cluster'``.
    kernel : {'bartlett', 'parzen', 'quadratic-spectral'}, default 'bartlett'
        Kernel of ``'hac'``; rows must be in time order.
    lags : int, optional
        Lags of ``'hac'``; the bandwidth is ``lags + 1`` (Stata ``hac
        bartlett #``). Default ``floor(4 (n/100)^(2/9))``.
    center : bool, default False
        Centre the moments in their covariance (Stata ``center``).
    constant : bool, default True
        Include a constant in every equation and among its instruments.
    maxiter, tol : int, float
        Limits of ``method='iterative'``: it stops when the largest relative
        change of the coefficients is below ``tol``.
    alpha : float, default 0.05
        Level of the confidence intervals.

    Returns
    -------
    GMMSystemResult
        ``params`` and ``std_errors`` labelled ``equation:variable``,
        ``vcov``, the J test (``j_stat``, ``j_df``, ``j_pvalue``; NaN after
        ``onestep``, where the weight is not efficient), ``sigma`` (the
        residual covariance), ``instruments``, ``tidy()``, ``summary()``.

    Notes
    -----
    Inference is by the normal distribution and no small-sample factor is
    applied, as in Stata's ``gmm``. For a single equation the estimate is
    two-step linear GMM (``ivregress gmm``).

    With ``method='onestep', vce='unadjusted'`` the standard errors are
    those of the sandwich with the homoskedastic moment covariance, equal
    to equation-by-equation 2SLS. ``vcov`` then holds the covariances
    across equations too, which Stata's ``winitial(, independent)
    vce(unadjusted)`` sets to zero.

    Stata's ``vce(unadjusted)`` without ``wmatrix()`` also switches the
    wmatrix to unadjusted: write ``wmatrix='unadjusted'`` for it.

    See Also
    --------
    statspai.three_sls : 3SLS with common instruments.
    statspai.gmm : GMM for moment conditions given as a function.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> n = 400
    >>> d = pd.DataFrame(rng.normal(size=(n, 4)), columns=["inc", "cost", "w", "e"])
    >>> d["p"] = d.cost + 0.5 * d.w + 0.6 * d.e + rng.normal(size=n)
    >>> d["qd"] = 2 - 0.8 * d.p + 0.5 * d.inc + d.e
    >>> d["qs"] = 1 + 0.6 * d.p + 0.4 * d.cost + 0.5 * d.e + rng.normal(size=n)
    >>> fit = sp.gmm_system(
    ...     {
    ...         "demand": ("qd", ["inc"], ["p"], ["cost", "w"]),
    ...         "supply": ("qs", ["cost"], ["p"], ["w", "inc"]),
    ...     },
    ...     d,
    ... )
    >>> fit.j_df
    2
    >>> bool(abs(fit.params["demand:p"] + 0.8) < 0.1)
    True

    References
    ----------
    [@hayashi2000econometrics]
    """
    method = _choice(method, _METHODS, "method")
    wmatrix = _choice(wmatrix, _WEIGHTS, "wmatrix")
    first_step = _choice(first_step, _FIRST, "first_step")
    kernel = _choice(kernel, _KERNELS, "kernel")
    center, constant = _is_flag(center, "center"), _is_flag(constant, "constant")
    vce = wmatrix if vce is None else _choice(vce, _WEIGHTS, "vce")
    if not 0.0 < float(alpha) < 1.0:
        raise MethodIncompatibility(
            f"gmm_system: alpha= must lie in (0, 1), got {alpha!r}.",
            recovery_hint="0.05 gives 95% intervals.",
        )
    eqs = _read_equations(equations, instruments, constant)
    needed = list(dict.fromkeys(v for d, x, z in eqs.values() for v in [d, *x, *z]))
    absent = [v for v in needed if v not in data.columns]
    if absent:
        raise MethodIncompatibility(
            f"gmm_system: {absent} are not columns of data.",
            recovery_hint="Check the names in equations= and instruments=.",
        )
    text = [v for v in needed if not pd.api.types.is_numeric_dtype(data[v])]
    if text:
        raise MethodIncompatibility(
            f"gmm_system: {text} are not numeric.",
            recovery_hint="Turn categories into dummies first (pd.get_dummies).",
        )
    complete = data[needed].notna().all(axis=1).to_numpy()
    groups = None
    if "cluster" in (wmatrix, vce):
        if cluster is None:
            raise MethodIncompatibility(
                "gmm_system: 'cluster' needs cluster=.",
                recovery_hint="Pass a column of data or one label per row.",
            )
        if isinstance(cluster, str):
            if cluster not in data.columns:
                raise MethodIncompatibility(
                    f"gmm_system: cluster={cluster!r} is not a column of data.",
                    recovery_hint="Check the name.",
                )
            labels = data[cluster].reset_index(drop=True)
        else:
            labels = pd.Series(list(cluster))
        if len(labels) != len(data):
            raise MethodIncompatibility(
                f"gmm_system: cluster= has {len(labels)} labels for "
                f"{len(data)} rows.",
                recovery_hint="Give one label per row of data.",
            )
        complete = complete & labels.notna().to_numpy()
        groups = pd.factorize(labels[complete])[0]
    elif cluster is not None:
        raise MethodIncompatibility(
            "gmm_system: cluster= is used by wmatrix='cluster' or vce='cluster'.",
            recovery_hint="Add wmatrix='cluster' (Stata's wmatrix(cluster ...)).",
        )
    frame = data.loc[complete, needed]
    n = len(frame)
    lead = [np.ones(n)] if constant else []
    prefix = [INTERCEPT] if constant else []
    y, X, Z, x_names, z_names = [], [], [], [], []
    for dep, regressors, z in eqs.values():
        y.append(frame[dep].to_numpy(dtype=float))
        X.append(np.column_stack(lead + [frame[v].to_numpy(float) for v in regressors]))
        Z.append(np.column_stack(lead + [frame[v].to_numpy(float) for v in z]))
        x_names.append(prefix + regressors)
        z_names.append(prefix + z)
    # Columns far from zero (a calendar year) are centred for the fit;
    # b = T b_fitted and z_fitted = T_z' z take the result back.
    X, T = _centre_system(X)
    Z, T_z = _centre_system(Z)
    q_total = sum(z.shape[1] for z in Z)
    k_total = sum(x.shape[1] for x in X)
    if n <= max(z.shape[1] for z in Z):
        raise DataInsufficient(
            f"gmm_system: {n} complete rows are too few for {q_total} moments.",
            recovery_hint="Drop instruments or use more data.",
        )
    if lags is None:
        n_lags = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    else:
        n_lags = int(lags)
        if n_lags != lags or not 0 <= n_lags < n:
            raise MethodIncompatibility(
                f"gmm_system: lags= must be an integer in [0, n), got {lags!r}.",
                recovery_hint="Newey-West lag counts are small, such as 4.",
            )
    system = _System(y, X, Z, center, groups, kernel, n_lags)
    for m, name in enumerate(eqs):
        zx = system.G[
            system.q_off[m] : system.q_off[m + 1], system.k_off[m] : system.k_off[m + 1]
        ]
        sx = np.sqrt((X[m] ** 2).mean(axis=0))
        sz = np.sqrt((Z[m] ** 2).mean(axis=0))
        if np.any(sx == 0) or np.any(sz == 0):
            rank = 0
        else:
            rank = int(np.linalg.matrix_rank(zx / np.outer(sz, sx), tol=1e-9))
        if rank < X[m].shape[1]:
            raise IdentificationFailure(
                f"gmm_system: equation {name!r} is not identified; E[z x'] has "
                f"rank {rank} for {X[m].shape[1]} coefficients.",
                recovery_hint="Check for collinear regressors and for instruments "
                "unrelated to the endogenous regressors.",
                diagnostics={"equation": name, "rank": rank},
            )

    labels_b = [f"{eq}:{v}" for eq, vs in zip(eqs, x_names) for v in vs]
    R = q_c = None
    listed: List[str] = []
    if constraints:
        listed = [constraints] if isinstance(constraints, str) else list(constraints)
        R, q_c = _constraint_matrix(listed, labels_b, "gmm_system")
        if T is not None:
            R = R @ T

    def solve(W: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The minimiser and ``H`` with ``b = b0 + H G'W h``."""
        A = system.G.T @ W @ system.G
        c = system.G.T @ W @ system.h
        if R is None or q_c is None:
            H = np.linalg.inv(A)
            return np.linalg.solve(A, c), H
        return _constrained_gls(A, c, R, q_c)

    if first_step == "identity":
        # the identity for the moments of the instruments as given
        W = np.eye(q_total)
        if T_z is not None:
            back = np.linalg.inv(T_z)
            W = back @ back.T
    else:
        W = np.zeros((q_total, q_total))
        for m, name in enumerate(eqs):
            block = slice(system.q_off[m], system.q_off[m + 1])
            W[block, block] = _inverse(
                Z[m].T @ Z[m] / n, f"the instrument matrix of equation {name!r}"
            )
    b, H = solve(W)
    n_iter, converged = 1, True
    what = "the covariance of the moments"
    if method != "onestep":
        rounds = 1 if method == "twostep" else int(maxiter)
        converged = method == "twostep"
        for _ in range(rounds):
            W = _inverse(system.moment_cov(b, wmatrix), what)
            new, H = solve(W)
            change = float(np.max(np.abs(new - b) / (np.abs(b) + 1e-8)))
            b, n_iter = new, n_iter + 1
            if method == "iterative" and change < tol:
                converged = True
                break
        if not converged:
            import warnings

            warnings.warn(
                ConvergenceWarning(
                    f"gmm_system: the iterated weight did not settle in {rounds} "
                    "rounds.",
                    recovery_hint="Raise maxiter= or report method='twostep'.",
                ),
                stacklevel=2,
            )

    if vce == "unadjusted" and method != "onestep":
        V = H / n
    else:
        half = H @ system.G.T @ W
        V = half @ system.moment_cov(b, vce) @ half.T / n
    V = 0.5 * (V + V.T)
    n_free = k_total - (0 if R is None else R.shape[0])
    g = system.mean_moment(b)
    j_stat = float(n * g @ W @ g) if method != "onestep" else float("nan")

    se = np.sqrt(np.clip(np.diag(V), 0.0, None))
    u = system.residuals(b)
    parts: Dict[str, Dict[str, Any]] = {}
    for m, (name, (dep, _, _)) in enumerate(eqs.items()):
        span = slice(system.k_off[m], system.k_off[m + 1])
        tss = float(np.sum((y[m] - y[m].mean()) ** 2))
        parts[name] = {
            "params": pd.Series(b[span], index=x_names[m]),
            "se": pd.Series(se[span], index=x_names[m]),
            "r2": 1.0 - float(u[m] @ u[m]) / tss if tss > 0 else float("nan"),
            "dep_var": dep,
        }
    E = np.column_stack(u)
    info: Dict[str, Any] = {"first_step": first_step, "center": center}
    if "hac" in (wmatrix, vce):
        info.update(kernel=kernel, hac_lags=n_lags)
    if groups is not None:
        info["n_clusters"] = int(groups.max()) + 1
    out = GMMSystemResult(
        equations=parts,
        sigma=pd.DataFrame(E.T @ E / n, index=list(eqs), columns=list(eqs)),
        params_all=b,
        se_all=se,
        n_obs=n,
        n_equations=len(eqs),
        method=method.upper(),
        breusch_pagan=None,
        var_cov=V,
        j_stat=j_stat,
        j_df=q_total - n_free,
        instruments=dict(zip(eqs, z_names)),
        wmatrix=wmatrix,
        vce=vce,
        n_iter=n_iter,
        converged=converged,
        weight_matrix=W if T_z is None else T_z @ W @ T_z.T,
        info=info,
    )
    out.alpha = float(alpha)  # type: ignore[attr-defined]
    out.constraints = listed  # type: ignore[attr-defined]
    _uncentre(out, T)
    return out
