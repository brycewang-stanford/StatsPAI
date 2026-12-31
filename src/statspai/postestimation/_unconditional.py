"""Stata's ``margins, vce(unconditional)`` for index models.

The delta method (``vce(delta)``, the default) treats the covariates as
fixed. ``vce(unconditional)`` treats them as a sample too and linearises
the average effect ``m(b) = mean_i g_i(b)`` jointly in the data and in the
estimates. With ``s_i`` the score of observation ``i`` and ``A`` the
inverse of the negative Hessian of the log likelihood (so ``A s_i`` is the
observation's influence on ``b``),

    c_i = (g_i(b) - m) / N + G A s_i,      V = N / (N - 1) sum_i c_i c_i',

where ``G = dm/db``; after a clustered fit the ``c_i`` are summed within
clusters and the factor is ``G_c / (G_c - 1)``. After linear regression
both factors carry regress's extra ``(N - 1) / (N - k)``. Stata allows it only after
a fit with robust or clustered standard errors (r(322) otherwise), and so
does this module.

The scores and Hessians are analytic for the models covered: linear
regression (least squares), logit, probit, Poisson and NB2 negative
binomial (whose ``ln alpha`` enters ``A`` but not ``G``). After ``tobit``
(:func:`tobit_unconditional`) the parameters are ``(b, ln sigma)``, the
scores analytic and ``A`` the inverse of the central-difference Jacobian
of their sum; ``G`` is the Jacobian the limited-dependent-variable margins
already compute for the delta method.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy import special

from .._deferred import stats
from ..core._linalg import matrix_rank as _matrix_rank
from ..core._linalg import pinv as _pinv
from ..exceptions import MethodIncompatibility

__all__ = [
    "UnconditionalInfluence",
    "build_unconditional",
    "check_unconditional",
    "tobit_unconditional",
]

_HINT = (
    "vce='unconditional' is available after sp.regress, sp.logit, sp.probit, "
    "sp.poisson and sp.nbreg (and glm with the same family / link) fitted "
    "with robust or clustered standard errors."
)


class UnconditionalInfluence:
    """Per-observation influence of the coefficients and the cluster codes."""

    def __init__(
        self, psi: np.ndarray, clusters: Optional[np.ndarray], small: float = 1.0
    ) -> None:
        self.psi = psi
        self.clusters = clusters
        self.n = psi.shape[0]
        self.small = small

    def variance(self, rows: np.ndarray, grad: np.ndarray) -> float:
        """Unconditional variance of ``mean(rows)`` whose gradient in the
        coefficients is ``grad``."""
        rows = np.asarray(rows, dtype=float).reshape(-1)
        if rows.shape[0] != self.n:
            raise MethodIncompatibility(
                "margins(vce='unconditional'): the averaged quantity has "
                f"{rows.shape[0]} rows but the estimation sample has {self.n}.",
                recovery_hint="method='mem' is not available with "
                "vce='unconditional'.",
            )
        c = (rows - rows.mean()) / self.n + self.psi @ np.asarray(grad, float)
        if self.clusters is None:
            return float(self.small * self.n / (self.n - 1.0) * c @ c)
        sums = pd.Series(c).groupby(self.clusters).sum().to_numpy()
        g = sums.shape[0]
        return float(self.small * g / (g - 1.0) * sums @ sums)


def _kind(result: Any) -> str:
    mi = getattr(result, "model_info", None) or {}
    mtype = str(mi.get("model_type", "")).lower()
    family = str(mi.get("family", "")).lower()
    link = str(mi.get("link", "")).lower()
    if mtype == "ols" or (family == "gaussian" and link == "identity"):
        return "ols"
    if "negbin" in mtype or "negative binomial" in family:
        if str(mi.get("dispersion_type", "NB2")).upper() != "NB2":
            raise MethodIncompatibility(
                "margins(vce='unconditional'): only the NB2 negative binomial "
                "is covered.",
                recovery_hint=_HINT,
            )
        return "nb2"
    if link == "logit" and family in ("binomial", "logit", ""):
        return "logit"
    if link == "probit":
        return "probit"
    if link == "log" and family == "poisson":
        return "poisson"
    raise MethodIncompatibility(
        "margins(vce='unconditional') does not cover this model "
        f"(model_type={mi.get('model_type')!r}, link={mi.get('link')!r}).",
        recovery_hint=_HINT,
    )


def _robust_or_cluster(result: Any) -> Optional[str]:
    mi = getattr(result, "model_info", None) or {}
    cluster = mi.get("cluster")
    if isinstance(cluster, (list, tuple)):
        if len(cluster) != 1:
            raise MethodIncompatibility(
                "margins(vce='unconditional'): multi-way clustering is not " "covered.",
                recovery_hint="Refit with one cluster variable or vce='robust'.",
            )
        cluster = cluster[0]
    if cluster is not None and not isinstance(cluster, str):
        raise MethodIncompatibility(
            "margins(vce='unconditional'): the fit was clustered on an array; "
            "the cluster codes cannot be aligned with the data.",
            recovery_hint="Fit with cluster='<column>'.",
        )
    robust = str(mi.get("robust", mi.get("vce", "")) or "").lower()
    if cluster is None and robust in ("", "nonrobust", "none", "oim", "ols"):
        raise MethodIncompatibility(
            "margins: vce='unconditional' is allowed only after estimation "
            "with robust or clustered standard errors (Stata r(322)).",
            recovery_hint="Refit with robust='robust' (or vce='robust') or "
            "cluster=..., or use vce='delta'.",
        )
    return cluster


def _ols(X: np.ndarray, y: np.ndarray, beta: np.ndarray) -> np.ndarray:
    e = y - X @ beta
    A = _pinv(X.T @ X, hermitian=True)
    out: np.ndarray = (X * e[:, None]) @ A
    return out


def _glm_like(X: np.ndarray, y: np.ndarray, eta: np.ndarray, kind: str) -> np.ndarray:
    if kind == "logit":
        p = special.expit(eta)
        q, w = y - p, p * (1.0 - p)
    elif kind == "poisson":
        mu = np.exp(eta)
        q, w = y - mu, mu
    else:  # probit, observed information
        sign = np.where(y > 0.5, 1.0, -1.0)
        # lambda = phi / Phi for y = 1, -phi / (1 - Phi) for y = 0
        log_tail = stats.norm.logcdf(sign * eta)
        q = sign * np.exp(stats.norm.logpdf(eta) - log_tail)
        w = q * (q + eta)
    A = _pinv(X.T @ (X * w[:, None]), hermitian=True)
    out: np.ndarray = (X * q[:, None]) @ A
    return out


def _nb2_scores(
    X: np.ndarray, y: np.ndarray, off: np.ndarray, theta: np.ndarray
) -> np.ndarray:
    k = X.shape[1]
    mu = np.exp(X @ theta[:k] + off)
    a = np.exp(theta[k])
    s_b = X * ((y - mu) / (1.0 + a * mu))[:, None]
    inv = 1.0 / a
    s_la = a * (
        inv**2 * (np.log1p(a * mu) - special.digamma(y + inv) + special.digamma(inv))
        + (y - mu) / (a * (1.0 + a * mu))
    )
    return np.column_stack([s_b, s_la])


def _nb2(
    X: np.ndarray, y: np.ndarray, off: np.ndarray, beta: np.ndarray, alpha: float
) -> np.ndarray:
    theta = np.r_[beta, np.log(alpha)]
    S = _nb2_scores(X, y, off, theta)
    H = np.empty((theta.size, theta.size))
    for j in range(theta.size):
        h = 1e-6 * max(1.0, abs(theta[j]))
        up, dn = theta.copy(), theta.copy()
        up[j] += h
        dn[j] -= h
        H[:, j] = (
            _nb2_scores(X, y, off, up).sum(0) - _nb2_scores(X, y, off, dn).sum(0)
        ) / (2 * h)
    H = (H + H.T) / 2
    A = _pinv(-H, hermitian=True)
    out: np.ndarray = (S @ A)[:, : beta.size]
    return out


def _tobit_scores(
    X: np.ndarray,
    y: np.ndarray,
    theta: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    ll: float,
    ul: float,
) -> np.ndarray:
    """Per-observation scores of the tobit log likelihood in ``(b, ln s)``.

    Uncensored ``ln phi(z) - ln s`` with ``z = (y - xb) / s``; censored
    below ``ln Phi((ll - xb) / s)``, above ``ln Phi((xb - ul) / s)``.
    """
    k = X.shape[1]
    xb = X @ theta[:k]
    s = float(np.exp(theta[k]))
    d_xb = np.empty_like(xb)  # d l_i / d xb
    d_ls = np.empty_like(xb)  # d l_i / d ln s
    mid = ~low & ~high
    z = (y[mid] - xb[mid]) / s
    d_xb[mid] = z / s
    d_ls[mid] = z * z - 1.0
    for rows, sign, limit in ((low, -1.0, ll), (high, 1.0, ul)):
        if not rows.any():
            continue
        # l = ln Phi(c) with c = sign (xb - limit) / s
        c = sign * (xb[rows] - limit) / s
        lam = np.exp(stats.norm.logpdf(c) - special.log_ndtr(c))
        d_xb[rows] = sign * lam / s
        d_ls[rows] = -lam * c
    return np.column_stack([X * d_xb[:, None], d_ls])


def tobit_unconditional(model: Any, frame: pd.DataFrame) -> UnconditionalInfluence:
    """Influence of each row of ``frame`` (the estimation sample, before any
    ``at=``) on the tobit parameters ``(b, ln sigma)``.

    Stata ``margins, predict(pr(a,b)) / predict(e(a,b)) vce(unconditional)``
    after ``tobit ..., vce(robust)`` (or ``vce(cluster c)``).
    """
    result = model.result
    if model.kind != "tobit":
        raise MethodIncompatibility(
            f"margins(vce='unconditional') after {model.kind} is not covered; "
            "among the limited-dependent-variable models only sp.tobit is.",
            recovery_hint="Use vce='delta'.",
        )
    cluster = _robust_or_cluster(result)
    mi = getattr(result, "model_info", None) or {}
    if mi.get("weights") is not None:
        raise MethodIncompatibility(
            "margins(vce='unconditional') after a weighted fit is not covered.",
            recovery_hint="Use vce='delta'.",
        )
    design = getattr(result, "_cm_design", None) or {}
    index = getattr(result, "_fit_index", None)
    if design.get("y") is None or index is None or not index.is_unique:
        raise MethodIncompatibility(
            "margins(vce='unconditional'): this tobit result does not carry "
            "its outcome on the estimation sample.",
            recovery_hint="Refit with sp.tobit (method='mle') and use vce='delta' "
            "meanwhile.",
        )
    y_fit = pd.Series(np.asarray(design["y"], dtype=float), index=index)
    if len(frame) != len(index) or not frame.index.isin(index).all():
        raise MethodIncompatibility(
            "margins(vce='unconditional') needs the rows the tobit was fitted "
            f"on ({len(index)}); data= gives {len(frame)} complete rows whose "
            "labels do not match them.",
            recovery_hint="Pass data= the frame the model was fitted on.",
        )
    y = y_fit.reindex(frame.index).to_numpy()
    X = model.designs(frame)[0].build(frame)
    theta = np.asarray(model.theta, dtype=float)
    ll, ul = model.ll, model.ul
    low = y <= ll if np.isfinite(ll) else np.zeros(len(y), bool)
    high = y >= ul if np.isfinite(ul) else np.zeros(len(y), bool)

    def scores(th: np.ndarray) -> np.ndarray:
        return _tobit_scores(X, y, th, low, high, ll, ul)

    S = scores(theta)
    H = np.empty((theta.size, theta.size))
    for j in range(theta.size):
        h = 1e-6 * max(1.0, abs(theta[j]))
        up, dn = theta.copy(), theta.copy()
        up[j] += h
        dn[j] -= h
        H[:, j] = (scores(up).sum(0) - scores(dn).sum(0)) / (2 * h)
    A = _pinv(-(H + H.T) / 2, hermitian=True)
    clusters = None
    if cluster is not None:
        if cluster not in frame.columns:
            raise MethodIncompatibility(
                f"margins(vce='unconditional'): the fit was clustered on "
                f"{cluster!r}, which is not a column of data.",
                recovery_hint="Pass data= containing the cluster column.",
            )
        clusters = frame[cluster].to_numpy()
    return UnconditionalInfluence(S @ A, clusters)


def build_unconditional(
    result: Any,
    frame: pd.DataFrame,
    design: Any,
    beta: np.ndarray,
    offset: np.ndarray,
    weights: Any,
) -> UnconditionalInfluence:
    """Influence of each estimation-sample row of ``frame`` on ``beta``."""
    if (getattr(result, "model_info", None) or {}).get("survey_design") is not None:
        raise MethodIncompatibility(
            "margins(vce='unconditional') after a survey-design fit "
            "(Stata svy: ... ; margins, vce(unconditional)) is not covered: "
            "its variance is the design variance of the linearised effect.",
            recovery_hint="Use vce='delta' (Stata's default after svy:).",
        )
    kind = _kind(result)
    cluster = _robust_or_cluster(result)
    if weights is not None:
        raise MethodIncompatibility(
            "margins(vce='unconditional') after a weighted fit is not covered.",
            recovery_hint="Use vce='delta'.",
        )
    data_info = getattr(result, "data_info", None) or {}
    y = data_info.get("y")
    if y is None or len(np.asarray(y).reshape(-1)) != len(frame):
        raise MethodIncompatibility(
            "margins(vce='unconditional') needs the fit's outcome on the "
            f"estimation sample ({len(frame)} rows of data); the result "
            "does not carry a matching one.",
            recovery_hint="Pass data= the frame the model was fitted on.",
        )
    y = np.asarray(y, dtype=float).reshape(-1)
    X = design.build(frame)
    small = 1.0
    if kind == "ols":
        psi = _ols(X, y, beta)
        n = X.shape[0]
        rank = int(_matrix_rank(X))
        small = (n - 1.0) / (n - rank)
    elif kind == "nb2":
        mi = getattr(result, "model_info", None) or {}
        alpha = mi.get("dispersion")
        if alpha is None or not np.isfinite(alpha) or alpha <= 0:
            raise MethodIncompatibility(
                "margins(vce='unconditional'): the negative binomial fit "
                "does not report a positive alpha.",
                recovery_hint="Use vce='delta'.",
            )
        psi = _nb2(X, y, offset, beta, float(alpha))
    else:
        psi = _glm_like(X, y, X @ beta + offset, kind)
    clusters = None
    if cluster is not None:
        if cluster not in frame.columns:
            raise MethodIncompatibility(
                f"margins(vce='unconditional'): the fit was clustered on "
                f"{cluster!r}, which is not a column of data.",
                recovery_hint="Pass data= containing the cluster column.",
            )
        clusters = frame[cluster].to_numpy()
    return UnconditionalInfluence(psi, clusters, small)


def check_unconditional(vce: str, method: str, subset: Any) -> bool:
    """Validate ``vce=`` and its incompatibilities; True for unconditional."""
    if vce not in ("delta", "unconditional"):
        raise MethodIncompatibility(
            f"margins: vce must be 'delta' or 'unconditional', got {vce!r}.",
        )
    if vce == "unconditional" and method != "ame":
        raise MethodIncompatibility(
            "margins(vce='unconditional') averages over the sample; it is not "
            "available with method='mem'.",
            recovery_hint="Use method='ame'.",
        )
    if vce == "unconditional" and subset is not None:
        raise MethodIncompatibility(
            "margins(vce='unconditional') with subset= is not covered.",
            recovery_hint="Drop subset= or use vce='delta'.",
        )
    return vce == "unconditional"
