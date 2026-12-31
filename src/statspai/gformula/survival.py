"""Parametric g-formula for a survival outcome and a point treatment.

The estimator of Hernán and Robins, *Causal Inference: What If*, Programs
17.2-17.4. The follow-up of each person is split into discrete periods
(person-time rows), a pooled logistic model is fitted for the hazard of
the event in period ``k`` given survival to ``k``, the treatment and the
baseline covariates, and the survival under "everyone treated" and
"everyone untreated" is standardised over the sample:

.. math::

    \\hat S_a(t) = \\frac1n \\sum_{i=1}^n \\prod_{k=0}^{t-1}
        \\{1 - \\hat h(k, a, L_i)\\}.

With per-person inverse-probability weights and no covariates in the
hazard model the same code gives the IP-weighted survival curves of
Program 17.3.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from .._deferred import stats
from .._input_validation import weight_rule
from .._result_serialize import ResultProtocolMixin
from ..core._linalg import matrix_rank as _matrix_rank
from ..exceptions import (
    ConvergenceFailure,
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)


@dataclass
class GFormulaSurvivalResult(ResultProtocolMixin):
    """Standardised survival curves under ``treat = 0`` and ``treat = 1``.

    Attributes
    ----------
    curves : pd.DataFrame
        One row per period end ``time = 0, 1, ..., horizon`` with the
        standardised survival ``S0`` / ``S1``, their standard errors, the
        difference ``diff = S1 - S0`` and its standard error.
    estimate : float
        ``S1 - S0`` at ``horizon`` (difference in survival; the risk
        difference is its negative).
    se, ci : float, tuple
        Delta-method standard error and Wald interval of ``estimate``.
    survival : dict
        ``{0: S0(horizon), 1: S1(horizon)}``.
    hazard_params, hazard_vcov : pd.Series, pd.DataFrame
        Pooled logistic hazard model and its cluster-robust covariance.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 400
    >>> x = rng.normal(size=n)
    >>> a = (rng.random(n) < 1 / (1 + np.exp(-x))).astype(float)
    >>> h = 1 / (1 + np.exp(-(-3 + 0.4 * a + 0.5 * x)))
    >>> t = np.minimum(rng.geometric(h), 12)
    >>> died = (rng.random(n) < 0.9) & (t < 12)
    >>> df = pd.DataFrame({"t": t, "d": died.astype(int), "a": a, "x": x})
    >>> r = sp.gformula_survival(df, duration="t", event="d", treat="a",
    ...                          formula="a + time + x")
    >>> r.curves.shape
    (13, 7)
    """

    curves: pd.DataFrame
    estimate: float
    se: float
    ci: tuple
    survival: Dict[int, float]
    horizon: int
    hazard_params: pd.Series
    hazard_vcov: pd.DataFrame
    n: int
    n_person_time: int
    n_events: int
    formula: str
    alpha: float = 0.05
    weighted: bool = False
    method: str = "parametric g-formula (pooled logistic hazard)"
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    @property
    def params(self) -> pd.Series:
        """``S0``, ``S1`` and ``S1 - S0`` at the horizon."""
        last = self.curves.iloc[-1]
        return pd.Series(
            {"S0": last["S0"], "S1": last["S1"], "diff": last["diff"]}, name="coef"
        )

    @property
    def std_errors(self) -> pd.Series:
        last = self.curves.iloc[-1]
        return pd.Series(
            {"S0": last["se_S0"], "S1": last["se_S1"], "diff": last["se_diff"]},
            name="se",
        )

    def summary(self) -> str:
        z = stats.norm.ppf(1 - self.alpha / 2)
        rows = []
        for name, est, se in zip(
            ["S(t) if treat = 0", "S(t) if treat = 1", "difference S1 - S0"],
            self.params,
            self.std_errors,
        ):
            rows.append(
                f"  {name:<22s} {est:10.6f} {se:10.6f}   "
                f"[{est - z * se:.6f}, {est + z * se:.6f}]"
            )
        head = (
            "Parametric g-formula, survival outcome\n"
            f"  hazard model : event ~ {self.formula}\n"
            f"  persons {self.n}, person-periods {self.n_person_time}, "
            f"events {self.n_events}, horizon t = {self.horizon}\n"
            f"  {'':<22s} {'estimate':>10s} {'std.err':>10s}   "
            f"{100 * (1 - self.alpha):g}% CI"
        )
        return "\n".join([head] + rows)

    def __repr__(self) -> str:  # pragma: no cover
        return self.summary()

    def plot(self, ax: Any = None, **kwargs: Any) -> Any:
        """Step plot of the two standardised survival curves."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(7, 4))
        for a in (0, 1):
            ax.step(
                self.curves["time"],
                self.curves[f"S{a}"],
                where="post",
                label=f"treat = {a}",
                **kwargs,
            )
        ax.set_xlabel("time")
        ax.set_ylabel("standardised survival")
        ax.legend()
        return ax


def _logit_fit(
    X: np.ndarray, y: np.ndarray, w: np.ndarray, maxiter: int = 100
) -> np.ndarray:
    """Weighted logistic MLE by Newton-Raphson with step halving."""
    beta = np.zeros(X.shape[1])
    p0 = np.clip(np.average(y, weights=w), 1e-10, 1 - 1e-10)
    beta[0] = np.log(p0 / (1 - p0))

    def ll(b: np.ndarray) -> float:
        eta = X @ b
        return float(np.sum(w * (y * eta - np.logaddexp(0.0, eta))))

    cur = ll(beta)
    for _ in range(maxiter):
        eta = X @ beta
        p = 1.0 / (1.0 + np.exp(-eta))
        g = X.T @ (w * (y - p))
        info = (X * (w * p * (1 - p))[:, None]).T @ X
        step = np.linalg.solve(info, g)
        t = 1.0
        while t > 1e-10:
            new = ll(beta + t * step)
            if new >= cur - 1e-12 * abs(cur):
                break
            t /= 2.0
        beta = beta + t * step
        cur = ll(beta)
        if np.max(np.abs(t * step)) < 1e-12 * (1.0 + np.max(np.abs(beta))):
            return beta
    raise ConvergenceFailure(
        "gformula_survival: the pooled logistic hazard model did not converge.",
        recovery_hint="Check for separation (a covariate pattern with no "
        "events) or simplify the time terms.",
    )


@weight_rule("gformula_survival", bad="refuse")
def gformula_survival(
    data: pd.DataFrame,
    duration: str,
    event: str,
    treat: str,
    formula: str,
    horizon: Optional[int] = None,
    weights: Optional[str] = None,
    id: Optional[str] = None,
    time_var: str = "time",
    alpha: float = 0.05,
) -> GFormulaSurvivalResult:
    """Standardised survival curves by the parametric g-formula.

    Each person contributes one row per period ``k = 0, ..., d - 1`` of
    follow-up (``d`` = ``duration``), with the event on the last row when
    ``event = 1``. A pooled logistic model for the discrete-time hazard is
    fitted to these rows, every person's survival is predicted under
    ``treat = 0`` and ``treat = 1`` as the product of one minus the hazard,
    and the predictions are averaged over the sample (Hernán and Robins,
    *What If*, Program 17.4; with ``weights=`` and no covariates, the
    IP-weighted curves of Program 17.3).

    Parameters
    ----------
    data : pd.DataFrame
        One row per person.
    duration : str
        Number of periods of follow-up; positive integers.
    event : str
        1 if the follow-up ended with the event, 0 if censored.
    treat : str
        Binary 0/1 point treatment.
    formula : str
        Right-hand side of the hazard model in patsy syntax, in terms of
        ``treat``, the period index ``time_var`` and baseline columns, e.g.
        ``"qsmk + qsmk:time + qsmk:I(time**2) + time + I(time**2) + sex"``.
        A left-hand side (``"event ~ ..."``) is ignored.
    horizon : int, optional
        Last period of the curves; follow-up is cut there (events after
        it count as censored). Default: the longest ``duration``.
    weights : str, optional
        Per-person weights (e.g. stabilised IP weights), used in the
        hazard fit as probability weights and held fixed in the standard
        errors. The standardisation averages over persons unweighted. A
        person with a missing or zero weight is dropped with a warning,
        from that average too.
    id : str, optional
        Cluster column for the standard errors; default one cluster per
        person (Stata ``cluster(seqn)``).
    time_var : str, default ``"time"``
        Name of the period index ``k = 0, 1, ...`` in ``formula``; must not
        be a column of ``data``.
    alpha : float, default 0.05

    Returns
    -------
    GFormulaSurvivalResult

    Notes
    -----
    Standard errors are by the delta method from the influence function
    ``(S_ia(t) - S_a(t)) / n + G_a(t) B u_i``: the first term is the
    sampling variation of the covariate distribution that the
    standardisation averages over, ``u_i`` the person's (weighted) score
    of the hazard model, ``B`` its inverse information and ``G_a(t)`` the
    gradient of the standardised survival. Both terms are summed within
    clusters and scaled by ``G / (G - 1)``. Without covariates the first
    term vanishes and the result equals Stata ``nlcom`` after
    ``logit ..., vce(cluster id)``. With estimated IP weights the
    variance ignores the estimation of the weights (the book bootstraps).

    Examples
    --------
    >>> import statspai as sp
    >>> df = sp.datasets.nhefs()
    >>> df = df.assign(survtime=lambda d: (d.yrdth - 83) * 12 + d.modth)
    >>> df["survtime"] = df["survtime"].where(df.death == 1, 120)
    >>> r = sp.gformula_survival(
    ...     df, duration="survtime", event="death", treat="qsmk",
    ...     formula="qsmk + qsmk:time + qsmk:I(time**2) + time + I(time**2)")
    >>> round(r.survival[0], 4), round(r.survival[1], 4)
    (0.8201, 0.7618)
    """
    import patsy

    fn = "gformula_survival"
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(f"{fn}: data must be a pandas DataFrame.")
    rhs = formula.split("~", 1)[1] if "~" in formula else formula
    rhs = rhs.strip()
    if time_var in data.columns:
        raise MethodIncompatibility(
            f"{fn}: time_var={time_var!r} is already a column of the data; "
            "the period index is generated.",
            recovery_hint="Pass another name as time_var= and use it in the "
            "formula.",
        )
    need = [duration, event, treat] + ([weights] if weights else [])
    need += [id] if id else []
    missing = [c for c in need if c not in data.columns]
    if missing:
        raise MethodIncompatibility(f"{fn}: columns not found: {missing}.")
    df = data.reset_index(drop=True)
    if df[need].isna().any().any():
        bad = df[need].isna().any(axis=1).sum()
        raise DataInsufficient(
            f"{fn}: {int(bad)} rows have missing duration, event, treatment, "
            "weight or id values.",
            recovery_hint="Drop or impute them first; the standardisation "
            "averages over every row.",
        )
    d = df[duration].to_numpy(dtype=float)
    if np.any(d <= 0) or np.any(d != np.round(d)):
        raise MethodIncompatibility(
            f"{fn}: duration must be a positive whole number of periods.",
            recovery_hint="Round follow-up up to whole periods (e.g. months).",
        )
    d = d.astype(int)
    ev = df[event].to_numpy(dtype=float)
    a = df[treat].to_numpy(dtype=float)
    if not set(np.unique(ev)) <= {0.0, 1.0}:
        raise MethodIncompatibility(f"{fn}: event must be coded 0/1.")
    if set(np.unique(a)) != {0.0, 1.0}:
        raise MethodIncompatibility(
            f"{fn}: treat must be binary 0/1 with both values present."
        )
    K = int(d.max()) if horizon is None else int(horizon)
    if K < 1:
        raise MethodIncompatibility(f"{fn}: horizon must be at least 1.")
    w_person = df[weights].to_numpy(dtype=float) if weights else np.ones(len(df), float)
    if np.any(w_person < 0):
        raise MethodIncompatibility(f"{fn}: weights must be non-negative.")
    n = len(df)

    # ---- person-time rows -------------------------------------------
    d_cut = np.minimum(d, K)
    rows = np.repeat(np.arange(n), d_cut)
    k = np.concatenate([np.arange(m) for m in d_cut]).astype(float)
    y = ((k == (d[rows] - 1)) & (ev[rows] == 1)).astype(float)
    pt = df.iloc[rows].reset_index(drop=True)
    pt[time_var] = k
    try:
        Xpt = patsy.dmatrix(rhs, pt, NA_action="raise", return_type="dataframe")
    except patsy.PatsyError as exc:
        raise DataInsufficient(
            f"{fn}: the hazard formula could not be built ({exc}).",
            recovery_hint="Check the column names and drop rows with missing "
            "covariates.",
        ) from exc
    info_design = Xpt.design_info
    names = list(Xpt.columns)
    X = Xpt.to_numpy(dtype=float)
    if _matrix_rank(X) < X.shape[1]:
        raise IdentificationFailure(
            f"{fn}: the hazard model's regressors are collinear.",
            recovery_hint="Drop redundant terms from the formula.",
        )
    w = w_person[rows]
    beta = _logit_fit(X, y, w)
    p = 1.0 / (1.0 + np.exp(-(X @ beta)))
    info = (X * (w * p * (1 - p))[:, None]).T @ X
    B = np.linalg.inv(info)
    score_pt = X * (w * (y - p))[:, None]
    u = np.zeros((n, X.shape[1]))
    np.add.at(u, rows, score_pt)

    clus = pd.factorize(df[id])[0] if id else np.arange(n)  # cluster of each person
    G = int(clus.max()) + 1
    if G < 2:
        raise DataInsufficient(f"{fn}: at least two clusters are needed.")
    adj = G / (G - 1.0)

    def _cluster_sum(m: np.ndarray) -> np.ndarray:
        out = np.zeros((G,) + m.shape[1:])
        np.add.at(out, clus, m)
        return out

    uc = _cluster_sum(u)
    V_beta = adj * B @ (uc.T @ uc) @ B

    # ---- standardisation --------------------------------------------
    grid = df.loc[np.repeat(np.arange(n), K)].reset_index(drop=True)
    grid[time_var] = np.tile(np.arange(K, dtype=float), n)
    S: Dict[int, np.ndarray] = {}
    phi: Dict[int, np.ndarray] = {}
    uB = u @ B  # person-level beta influence, (n, p)
    for arm in (0, 1):
        g_arm = grid.assign(**{treat: float(arm)})
        Xg = np.asarray(
            patsy.build_design_matrices([info_design], g_arm, NA_action="raise")[0]
        )
        h = (1.0 / (1.0 + np.exp(-(Xg @ beta)))).reshape(n, K)
        Si = np.cumprod(1.0 - h, axis=1)  # S_i(t) for t = 1..K
        # d S_i(t) / d beta = -S_i(t) sum_{k < t} h_ik x_ik
        C = np.cumsum(h[:, :, None] * Xg.reshape(n, K, -1), axis=1)
        grad = -np.einsum("it,itp->tp", Si, C) / n  # (K, p)
        Sbar = Si.mean(axis=0)
        S[arm] = Sbar
        phi[arm] = (Si - Sbar) / n + uB @ grad.T  # (n, K)

    def _se(f: np.ndarray) -> np.ndarray:
        fc = _cluster_sum(f)
        return np.asarray(np.sqrt(adj * np.sum(fc**2, axis=0)))

    se0, se1 = _se(phi[0]), _se(phi[1])
    se_diff = _se(phi[1] - phi[0])
    curves = pd.DataFrame(
        {
            "time": np.arange(K + 1),
            "S0": np.r_[1.0, S[0]],
            "S1": np.r_[1.0, S[1]],
            "se_S0": np.r_[0.0, se0],
            "se_S1": np.r_[0.0, se1],
            "diff": np.r_[0.0, S[1] - S[0]],
            "se_diff": np.r_[0.0, se_diff],
        }
    )
    est = float(S[1][-1] - S[0][-1])
    se = float(se_diff[-1])
    z = stats.norm.ppf(1 - alpha / 2)
    return GFormulaSurvivalResult(
        curves=curves,
        estimate=est,
        se=se,
        ci=(est - z * se, est + z * se),
        survival={0: float(S[0][-1]), 1: float(S[1][-1])},
        horizon=K,
        hazard_params=pd.Series(beta, index=names, name="coef"),
        hazard_vcov=pd.DataFrame(V_beta, index=names, columns=names),
        n=n,
        n_person_time=int(len(y)),
        n_events=int(y.sum()),
        formula=rhs,
        alpha=alpha,
        weighted=weights is not None,
        diagnostics={"n_clusters": G},
    )
