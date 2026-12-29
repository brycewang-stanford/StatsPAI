"""Nonparametric instrumental variables by a control function, for the
triangular model

    Y = g(D, X) + u,      D = m(Z, X) + V,
    E[V | Z, X] = 0,      E[u | Z, X, V] = E[u | V] = lambda(V),

in which ``E[Y | D, X, V] = g(D, X) + lambda(V)``: the series estimator of
Newey, Powell and Vella (1999) and the local polynomial one of Su and Ullah
(2008).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

from .._frame_input import accepts_frames
from .._result_serialize import ResultProtocolMixin
from ..core._joint_wald import wald_or_drop
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import pinv as _pinv
from ..exceptions import DataInsufficient, IdentificationFailure, MethodIncompatibility

__all__ = ["npiv_cf", "NPTriangularResult"]

_FN = "npiv_cf"


class _Poly:
    """Polynomials of total degree ``<= K`` in standardised variables,
    without the constant. Powers that a variable with few values cannot
    support are left out."""

    def __init__(self, x: np.ndarray, degree: int, linear_from: Optional[int] = None):
        from ..nonparametric._np_locfit import monomials

        self.mu, sd = x.mean(axis=0), x.std(axis=0)
        self.sd = np.where(sd > 0, sd, 1.0)
        values = [np.unique(c).size for c in x.T]
        q = x.shape[1]
        cut = q if linear_from is None else linear_from
        self.powers: List[np.ndarray] = []
        for t in monomials(q, max(degree, 1)):
            e = np.bincount(np.asarray(t, dtype=int), minlength=q)
            if not t or any(e[j] >= values[j] for j in range(q)):
                continue
            if e[cut:].sum() and e.sum() > 1:  # linear block: no powers
                continue
            self.powers.append(e)

    def __call__(self, x: np.ndarray, deriv: Optional[int] = None) -> np.ndarray:
        s = (x - self.mu) / self.sd
        out = np.ones((len(x), len(self.powers)))
        for k, e in enumerate(self.powers):
            e = e.copy()
            if deriv is not None:
                out[:, k] *= e[deriv] / self.sd[deriv]
                e[deriv] = max(e[deriv] - 1, 0)
            for j in np.flatnonzero(e):
                out[:, k] *= s[:, j] ** e[j]
        return out


class NPTriangularResult(ResultProtocolMixin):
    """Result of ``sp.npiv_cf``.

    Attributes
    ----------
    estimate : DataFrame
        Evaluation points with ``g``, ``se``, ``ci_lower``, ``ci_upper``
        and, for each endogenous regressor, its partial effect
        ``dg_<name>`` and standard error ``se_<name>``.
    control : DataFrame
        First-stage residuals ``V``.
    first_stage : DataFrame
        R-squared of each first stage and the F statistic of the excluded
        instruments (series method).
    exogeneity : dict
        Wald test of ``lambda = 0`` (series method): statistic, degrees of
        freedom and p-value.
    nobs : int
        Number of observations.
    details : dict
        Dimensions or bandwidths used.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> z, v = rng.normal(size=(2, 300))
    >>> d = z + v
    >>> df = pd.DataFrame({"y": np.sin(d) + v, "d": d, "z": z})
    >>> r = sp.npiv_cf(df, "y", "d", "z")
    >>> isinstance(r, sp.NPTriangularResult)
    True
    >>> r.exogeneity["pvalue"] < 0.01
    True
    """

    _citation_keys = ("newey1999nonparametric", "su2008local")

    def __init__(self, **state: Any) -> None:
        self.estimate: pd.DataFrame = state["estimate"]
        self.control: pd.DataFrame = state["control"]
        self.first_stage: pd.DataFrame = state["first_stage"]
        self.exogeneity: Dict[str, float] = state["exogeneity"]
        self.method: str = state["method"]
        self.nobs: int = state["nobs"]
        self.alpha: float = state["alpha"]
        self.details: Dict[str, Any] = state["details"]
        self._endog: List[str] = state["endog"]

    def tidy(self, conf_level: Optional[float] = None) -> pd.DataFrame:
        """The estimates at the evaluation points.

        ``conf_level`` replaces the level ``1 - alpha`` of the intervals.
        """
        out = self.estimate.copy()
        if conf_level is not None:
            q = norm.ppf(0.5 + conf_level / 2.0)
            out["ci_lower"] = out["g"] - q * out["se"]
            out["ci_upper"] = out["g"] + q * out["se"]
        return out

    def summary(self) -> str:
        """Formatted report."""
        kind = {"series": "series", "local": "local polynomial"}[self.method]
        lines = [
            f"Nonparametric triangular IV, control function ({kind})",
            "=" * 72,
            f"  Observations : {self.nobs}",
        ]
        lines += [f"  {k:<13}: {v}" for k, v in self.details.items()]
        for name, row in self.first_stage.iterrows():
            f = f", F = {row['F']:.2f}" if np.isfinite(row["F"]) else ""
            lines.append(f"  First stage  : {name}, R2 = {row['r_squared']:.3f}{f}")
        if self.exogeneity:
            e = self.exogeneity
            lines.append(
                f"  Exogeneity   : chi2({e['df']:.0f}) = {e['statistic']:.3f}, "
                f"p = {e['pvalue']:.4f}"
            )
        lines += ["", self.estimate.head(12).to_string(float_format="%.4f")]
        if len(self.estimate) > 12:
            lines.append(f"... {len(self.estimate) - 12} more points")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def plot(self, variable: Optional[str] = None, ax: Any = None) -> Any:
        """Plot ``g`` against one regressor over the evaluation points."""
        import matplotlib.pyplot as plt

        v = variable or self._endog[0]
        if ax is None:
            _, ax = plt.subplots()
        e = self.estimate.sort_values(v)
        ax.plot(e[v], e["g"])
        ax.fill_between(e[v], e["ci_lower"], e["ci_upper"], alpha=0.2)
        ax.set_xlabel(v)
        ax.set_ylabel("g")
        return ax


def _grid(W: np.ndarray, names: List[str], p: int, at: Any) -> pd.DataFrame:
    if at is None:
        out = pd.DataFrame(np.median(W, axis=0)[None].repeat(25, 0), columns=names)
        lo, hi = np.quantile(W[:, 0], [0.05, 0.95])
        out[names[0]] = np.linspace(lo, hi, 25)
        return out
    if not isinstance(at, pd.DataFrame):
        if len(names) > 1:
            raise MethodIncompatibility(
                f"{_FN}: at= must be a DataFrame with the columns {names}.",
                recovery_hint="Give a value for each endogenous and exogenous "
                "regressor at every evaluation point.",
            )
        at = pd.DataFrame({names[0]: np.atleast_1d(np.asarray(at, dtype=float))})
    missing = [v for v in names if v not in at.columns]
    if missing:
        raise MethodIncompatibility(
            f"{_FN}: at= lacks the columns {missing}.",
            recovery_hint="Give a value for each endogenous and exogenous "
            "regressor at every evaluation point.",
        )
    return at[names].astype(float).reset_index(drop=True)


def _solve_ls(P: np.ndarray, what: str) -> np.ndarray:
    """``(P'P)^-1 P'`` or a refusal when ``P`` is not of full rank."""
    s = np.linalg.svd(P / np.linalg.norm(P, axis=0), compute_uv=False)
    if s[-1] < 1e-9 * s[0]:
        raise IdentificationFailure(
            f"{_FN}: the {what} series is collinear.",
            recovery_hint="Lower the dimension, or check for redundant columns and "
            "for endogenous regressors that the instruments determine exactly.",
        )
    return np.asarray(_pinv(P))


def _sum_scores(infl: np.ndarray, code: Optional[np.ndarray]) -> np.ndarray:
    """Variances of rows of influences, summed within clusters."""
    if code is not None:
        g = int(code.max()) + 1
        total = np.zeros((infl.shape[0], g))
        for k in range(infl.shape[0]):
            total[k] = np.bincount(code, weights=infl[k], minlength=g)
        infl = total
    return np.asarray(np.sqrt((infl**2).sum(axis=1)))


class _Data:
    def __init__(
        self,
        y: np.ndarray,
        D: np.ndarray,
        Z: np.ndarray,
        X: np.ndarray,
        code: Optional[np.ndarray],
    ):
        self.y, self.D, self.Z, self.X, self.code = y, D, Z, X, code
        self.n, self.p = D.shape
        self.W = np.column_stack([D, X])
        self.ZX = np.column_stack([Z, X])


def _fit_series(
    d: _Data, at: np.ndarray, k_first: int, k_g: Any, k_v: Any, linear: bool
) -> Dict[str, Any]:
    n, p = d.n, d.p
    one = np.ones((n, 1))
    cut = d.Z.shape[1] if linear else None
    q1 = _Poly(d.ZX, k_first, cut)
    Q = np.column_stack([one, q1(d.ZX)])
    if Q.shape[1] >= n // 2:
        raise DataInsufficient(
            f"{_FN}: {Q.shape[1]} first-stage terms for {n} observations.",
            recovery_hint="Lower k_first or use exog_form='linear'.",
        )
    A1 = _solve_ls(Q, "first-stage")
    V = d.D - Q @ (A1 @ d.D)
    tiny = V.std(axis=0) < 1e-9 * d.D.std(axis=0)
    if tiny.any():
        raise IdentificationFailure(
            f"{_FN}: an endogenous regressor is an exact function of the "
            "instruments, so it has no first-stage residual.",
            recovery_hint="Treat it as exogenous, or lower k_first.",
        )
    only_x = [k for k, e in enumerate(q1.powers) if e[: d.Z.shape[1]].sum() == 0]
    R = np.column_stack([one, q1(d.ZX)[:, only_x]])
    Vr = d.D - R @ _lstsq(R, d.D, rcond=None)[0]
    extra = Q.shape[1] - R.shape[1]
    rss = (V**2).sum(axis=0)
    F = ((Vr**2).sum(axis=0) - rss) / extra / (rss / (n - Q.shape[1]))

    def second(kg: int, kv: int) -> Tuple[_Poly, _Poly, np.ndarray, np.ndarray]:
        pg = _Poly(d.W, kg, p if linear else None)
        pv = _Poly(V, kv)
        L = pv(V)
        return pg, pv, L.mean(axis=0), np.column_stack([one, pg(d.W), L - L.mean(0)])

    best, dims = np.inf, (3, 3)
    gs = range(1, 7) if k_g == "cv" else [int(k_g)]
    vs = range(1, 6) if k_v == "cv" else [int(k_v)]
    if len(gs) * len(vs) > 1:
        for kg in gs:
            for kv in vs:
                M = second(kg, kv)[3]
                if M.shape[1] > n // 3:
                    continue
                u, s, _ = np.linalg.svd(M, full_matrices=False)
                if s[-1] < 1e-9 * s[0]:
                    continue
                e = d.y - u @ (u.T @ d.y)
                loo = float(np.mean((e / (1.0 - (u * u).sum(axis=1))) ** 2))
                if loo < best - 1e-12 * abs(best if np.isfinite(best) else 0.0):
                    best, dims = loo, (kg, kv)
    else:
        dims = (gs[0], vs[0])
    pg, pv, mean_v, M = second(*dims)
    if M.shape[1] >= n:
        raise DataInsufficient(
            f"{_FN}: {M.shape[1]} series terms for {n} observations.",
            recovery_hint="Lower k_g and k_v.",
        )
    A2 = _solve_ls(M, "outcome")
    beta = A2 @ d.y
    e = d.y - M @ beta
    kg_n = 1 + len(pg.powers)
    gamma = beta[kg_n:]
    lam = (pv(V) - mean_v) @ gamma
    # Influence of each observation on the coefficients. Vhat - V = -(mhat -
    # m) leaves lambda'(V) (mhat - m) in the error of the second stage.
    infl = A2 * e
    level = lam / n  # E[lambda(V)] = 0 sets the level: influence of the mean
    for j in range(p):
        slope = pv(V, deriv=j) @ gamma
        infl = infl + ((A2 * slope) @ Q) @ (A1 * V[:, j])
        level = level - (slope @ Q / n) @ (A1 * V[:, j])
    const = infl.copy()
    const[0] += level

    rows = np.column_stack([np.ones(len(at)), pg(at)])
    out = {"g": rows @ beta[:kg_n]}
    out["se"] = _sum_scores(rows @ const[:kg_n], d.code)
    for j in range(p):
        Pd = np.column_stack([np.zeros(len(at)), pg(at, deriv=j)])
        out[f"dg{j}"] = Pd @ beta[:kg_n]
        out[f"se{j}"] = _sum_scores(Pd @ infl[:kg_n], d.code)
    score = infl[kg_n:]
    if d.code is not None:
        g = int(d.code.max()) + 1
        score = np.array([np.bincount(d.code, weights=r, minlength=g) for r in score])
    wald, df, _ = wald_or_drop(
        gamma, score @ score.T, f"sp.{_FN}: the test that lambda(V) is zero"
    )
    return {
        **out,
        "V": V,
        "F": F,
        "beta": beta,
        "wald": wald,
        "df": df,
        "details": {"Degrees": f"first stage {k_first}, g {dims[0]}, lambda {dims[1]}"},
    }


def _fit_local(
    d: _Data,
    at: np.ndarray,
    bandwidth: Any,
    bandwidth_first: Any,
    degree: int,
    degree_first: int,
    kernel: str,
    max_points: int,
    seed: int,
) -> Dict[str, Any]:
    from ..nonparametric._np_semi_common import Regressors, Smoother, need_identified

    n, p = d.n, d.p
    names1 = [f"s{j}" for j in range(d.ZX.shape[1])]
    regs1 = Regressors.of_matrix(d.ZX, names1, _FN, kernel)
    s1 = Smoother(regs1, d.D[:, 0], degree_first)
    if bandwidth_first is None:
        bw1 = regs1.rule()
    else:
        bw1 = regs1.given(bandwidth_first)
    L1 = need_identified(s1.matrix(bw1)[0], _FN, "first stage")
    V = d.D - L1 @ d.D
    if np.any(V.std(axis=0) < 1e-9 * d.D.std(axis=0)):
        raise IdentificationFailure(
            f"{_FN}: an endogenous regressor is an exact function of the "
            "instruments, so it has no first-stage residual.",
            recovery_hint="Treat it as exogenous, or raise bandwidth_first.",
        )
    S = np.column_stack([d.W, V])
    names2 = [f"s{j}" for j in range(S.shape[1])]
    regs2 = Regressors.of_matrix(S, names2, _FN, kernel)
    s2 = Smoother(regs2, d.y, degree)
    if bandwidth is None:
        bw2 = regs2.rule()
    else:
        value = np.atleast_1d(np.asarray(bandwidth, dtype=float))
        if value.size == d.W.shape[1]:
            value = np.concatenate([value, value[:p]])
        bw2 = regs2.given(value if value.size > 1 else float(value[0]))
    parts = s2.matrix(bw2, deriv=True)
    ok = np.isfinite(parts[0]).all(axis=1)
    # Leave-one-out residuals: those of the fit are too small, since each
    # observation has a large weight in a regression on this many variables.
    own = np.clip(np.diag(parts[0]), 0.0, 0.9)
    e = np.where(ok, d.y - np.where(ok[:, None], parts[0], 0.0) @ d.y, 0.0)
    e = np.where(ok, e / (1.0 - np.where(ok, own, 0.0)), 0.0)
    slopes = [
        np.where(ok, np.where(ok[:, None], parts[1 + d.W.shape[1] + j], 0.0) @ d.y, 0)
        for j in range(p)
    ]
    pick = np.arange(n)
    if n > max_points:
        rng = np.random.default_rng(seed)
        pick = np.sort(rng.choice(n, max_points, replace=False))
    m = len(at)
    rows = [np.empty((m, n)) for _ in range(1 + p)]
    lam = np.zeros(len(pick))
    for i in range(m):
        pts = np.column_stack([np.repeat(at[i][None], len(pick), 0), V[pick]])
        c0 = np.zeros((len(pick), 0), dtype=regs2.c.dtype)
        got = s2.at(pts, c0, bw2, deriv=True)
        for k in range(1 + p):
            rows[k][i] = got[k].mean(axis=0)
        lam += (got[0] - rows[0][i]) @ d.y / m
    need_identified(rows[0], _FN, "outcome regression at the evaluation points")

    # The average over V_i estimates E[m(w, V)]: sampling error of that mean.
    level = np.zeros(n)
    level[pick] = lam / len(pick)
    for j in range(p):
        level -= (slopes[j][pick] @ L1[pick] / len(pick)) * V[:, j]

    def se(L: np.ndarray, start: Any = 0.0) -> np.ndarray:
        infl = L * e + start
        for j in range(p):
            infl = infl + ((L * slopes[j]) @ L1) * V[:, j]
        return _sum_scores(infl, d.code)

    out: Dict[str, Any] = {"g": rows[0] @ d.y, "se": se(rows[0], level)}
    for j in range(p):
        out[f"dg{j}"] = rows[1 + j] @ d.y
        out[f"se{j}"] = se(rows[1 + j])
    fmt = ", ".join
    return {
        **out,
        "V": V,
        "F": np.full(p, np.nan),
        "details": {
            "Degree": f"first stage {degree_first}, outcome {degree}",
            "Bandwidths": fmt(f"{b:.4g}" for b in bw2),
            "First stage h": fmt(f"{b:.4g}" for b in bw1),
        },
    }


@accepts_frames
def npiv_cf(
    data: pd.DataFrame,
    y: str,
    endog: Union[str, Sequence[str]],
    instruments: Union[str, Sequence[str]],
    exog: Union[str, Sequence[str], None] = None,
    method: str = "series",
    at: Any = None,
    k_g: Union[int, str] = "cv",
    k_v: Union[int, str] = "cv",
    k_first: int = 3,
    exog_form: str = "full",
    bandwidth: Any = None,
    bandwidth_first: Any = None,
    degree: int = 1,
    degree_first: int = 1,
    kernel: str = "gaussian",
    cluster: Optional[str] = None,
    max_points: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> NPTriangularResult:
    """Nonparametric triangular IV by a control function.

    Estimates ``g`` in ``Y = g(D, X) + u`` with ``D = m(Z, X) + V`` and
    ``E[u | Z, X, V] = E[u | V]``. The first-stage residual is added to the
    outcome regression, which separates ``g`` from ``lambda(V) = E[u | V]``;
    ``E[lambda(V)] = 0`` sets the level.

    Parameters
    ----------
    data : DataFrame
        The sample.
    y : str
        Outcome.
    endog : str or sequence of str
        Continuous endogenous regressors ``D``.
    instruments : str or sequence of str
        Excluded instruments ``Z``; at least as many as endogenous
        regressors.
    exog : str or sequence of str, optional
        Exogenous regressors ``X`` (numeric, dummies allowed).
    method : {"series", "local"}, default "series"
        ``"series"``: polynomials, with ``g`` and ``lambda`` additive
        [@newey1999nonparametric]. ``"local"``: local polynomial
        regression of ``Y`` on ``(D, X, V)`` averaged over the sample
        distribution of ``V`` [@su2008local]; it needs data at every
        combination of the evaluation points and the values of ``V``.
    at : DataFrame or array, optional
        Evaluation points, a column for each variable of ``endog`` and
        ``exog``. Default: 25 points of the first endogenous regressor
        between its 5th and 95th percentiles, others at their medians.
    k_g, k_v : int or "cv", default "cv"
        Total degree of the polynomials of ``g`` (1 to 6) and ``lambda``
        (1 to 5), by default the pair with the smallest leave-one-out
        error.
    k_first : int, default 3
        Total degree of the first-stage polynomial in ``(Z, X)``.
    exog_form : {"full", "linear"}, default "full"
        Series method: polynomials in ``D`` and ``X`` jointly, or ``X``
        entering both equations linearly.
    bandwidth, bandwidth_first : number or sequence, optional
        Local method: bandwidths of ``(D, X)``, optionally followed by
        those of ``V`` (default: those of ``D``), and of ``(Z, X)``.
        Default: ``1.06 sd n^(-1/(4 + q))``.
    degree, degree_first : int, default 1
        Degrees of the local polynomials of the two stages.
    kernel : str, default "gaussian"
        Kernel of the local method.
    cluster : str, optional
        Cluster variable for the standard errors.
    max_points : int, default 1000
        Largest number of values of ``V`` averaged over in the local
        method (a random subset above it).
    seed : int, default 0
        Seed of that subset.
    alpha : float, default 0.05
        Significance level of the pointwise intervals.

    Returns
    -------
    NPTriangularResult

    Notes
    -----
    Standard errors are robust to heteroskedasticity and include the
    estimation error of the first stage. They are conditional on the
    chosen dimensions or bandwidths and leave out the approximation error.
    With all degrees equal to 1 the series estimate and its standard error
    are those of two-stage least squares.

    ``sp.iv.npiv`` needs only ``E[u | Z, X] = 0`` but solves an ill-posed
    equation; the estimate here is more precise when the residual of the
    first stage carries all the endogeneity.

    References
    ----------
    [@newey1999nonparametric], [@su2008local]

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(2)
    >>> z, v, e = rng.normal(size=(3, 1500))
    >>> d = z + v
    >>> df = pd.DataFrame({"y": np.sin(d) + v + 0.3 * e, "d": d, "z": z})
    >>> r = sp.npiv_cf(df, "y", "d", "z", at=[-1.0, 0.0, 1.0])
    >>> g = r.estimate["g"].to_numpy()
    >>> bool(np.all(np.abs(g - np.sin([-1.0, 0.0, 1.0])) < 0.15))
    True
    """
    from ..nonparametric._np_semi_common import (
        check_choice,
        cluster_codes,
        complete_rows,
        name_list,
        numeric_columns,
    )

    check_choice(method, ("series", "local"), "method", _FN)
    check_choice(exog_form, ("full", "linear"), "exog_form", _FN)
    en = name_list(endog, "endog", _FN)
    zn = name_list(instruments, "instruments", _FN)
    xn = name_list(exog, "exog", _FN, required=False) if exog is not None else []
    used = [y, *en, *zn, *xn]
    if len(set(used)) < len(used):
        raise MethodIncompatibility(
            f"{_FN}: y, endog, instruments and exog must be different columns.",
            recovery_hint="Name each column in one role only.",
        )
    if len(zn) < len(en):
        raise IdentificationFailure(
            f"{_FN}: {len(zn)} instruments for {len(en)} endogenous regressors.",
            recovery_hint="Add instruments.",
        )
    for what, value in (("k_g", k_g), ("k_v", k_v), ("k_first", k_first)):
        if value == "cv" and what != "k_first":
            continue
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            check_choice(str(value), ("cv", "a positive integer"), what, _FN)
        if int(value) < 1:
            raise MethodIncompatibility(
                f"{_FN}: {what} must be at least 1.",
                recovery_hint="Degree 1 is linear.",
            )
    if not 0 < alpha < 1:
        raise MethodIncompatibility(
            f"{_FN}: alpha must lie in (0, 1).", recovery_hint="Use 0.05."
        )
    cols = used + ([cluster] if cluster is not None and cluster not in used else [])
    frame, rows = complete_rows(data, cols, _FN, needed=20)
    code = cluster_codes(frame[cluster])[0] if cluster is not None else None
    d = _Data(
        numeric_columns(frame, [y], _FN)[:, 0],
        numeric_columns(frame, en, _FN),
        numeric_columns(frame, zn, _FN),
        numeric_columns(frame, xn, _FN) if xn else np.empty((len(frame), 0)),
        code,
    )
    grid = _grid(d.W, [*en, *xn], d.p, at)
    if method == "series":
        fit = _fit_series(
            d, grid.to_numpy(), int(k_first), k_g, k_v, exog_form == "linear"
        )
    else:
        fit = _fit_local(
            d,
            grid.to_numpy(),
            bandwidth,
            bandwidth_first,
            int(degree),
            int(degree_first),
            kernel,
            int(max_points),
            seed,
        )
    est, q = grid.copy(), norm.ppf(1.0 - alpha / 2.0)
    est["g"], est["se"] = fit["g"], fit["se"]
    est["ci_lower"], est["ci_upper"] = est.g - q * est.se, est.g + q * est.se
    for j, v in enumerate(en):
        est[f"dg_{v}"], est[f"se_{v}"] = fit[f"dg{j}"], fit[f"se{j}"]
    V = fit["V"]
    first = pd.DataFrame(
        {"r_squared": 1.0 - (V**2).mean(axis=0) / d.D.var(axis=0), "F": fit["F"]},
        index=en,
    )
    exogeneity: Dict[str, float] = {}
    if "wald" in fit:
        exogeneity = {
            "statistic": fit["wald"],
            "df": float(fit["df"]),
            "pvalue": float(chi2.sf(fit["wald"], fit["df"])),
        }
    return NPTriangularResult(
        estimate=est,
        control=pd.DataFrame(V, columns=en, index=data.index[rows]),
        first_stage=first,
        exogeneity=exogeneity,
        method=method,
        nobs=d.n,
        alpha=alpha,
        details=fit["details"],
        endog=en,
    )
