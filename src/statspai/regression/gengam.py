"""Generalized gamma regression for skewed positive outcomes."""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from .._input_validation import weight_rule
from ..core._call_record import records_call
from ..core._linalg import lstsq as _lstsq
from ..exceptions import ConvergenceWarning, MethodIncompatibility, NumericalInstability
from ._erm_build import _covariance, _vce
from ._mean_build import designer, prepare
from ._mean_result import MeanModelResult, covariate_moves
from ._ml_engine import information_inverse
from ._optim_helpers import ml_fit, require_two_clusters, se_from_vcov


def _log_density(w: np.ndarray, kappa: np.ndarray) -> np.ndarray:
    """Log density of the standardised log outcome ``w``, complex-safe."""
    from ..survival._families import _ggamma_dlogpdf_dkappa, _ggamma_logpdf

    wr = np.asarray(np.real(w), dtype=float)
    kr = np.asarray(np.real(kappa), dtype=float)
    out = _ggamma_logpdf(wr, kr)
    if not (np.iscomplexobj(w) or np.iscomplexobj(kappa)):
        return out
    flat = np.abs(kr) <= 1e-8
    with np.errstate(over="ignore"):
        dw = np.where(
            flat,
            -wr * (1.0 + 0.5 * kr * wr),
            -np.expm1(kr * wr) / np.where(flat, 1.0, kr),
        )
    slope = dw * np.imag(w)
    if np.any(np.imag(kappa) != 0):
        slope = slope + _ggamma_dlogpdf_dkappa(wr, kr) * np.imag(kappa)
    return np.asarray(out + 1j * slope)


def _special_cases(theta: np.ndarray, V: np.ndarray, at: int) -> pd.DataFrame:
    """Wald tests of the nested distributions; ``at`` is the position of
    ``log(sigma)``, followed by ``kappa``."""
    s, k = float(np.exp(theta[at])), float(theta[at + 1])
    S = V[at : at + 2, at : at + 2]
    cases: Dict[str, Tuple[str, np.ndarray, np.ndarray]] = {
        "lognormal": ("kappa = 0", np.array([k]), np.array([[0.0, 1.0]])),
        "weibull": ("kappa = 1", np.array([k - 1.0]), np.array([[0.0, 1.0]])),
        "gamma": ("kappa = sigma", np.array([k - s]), np.array([[-s, 1.0]])),
        "exponential": (
            "kappa = 1, sigma = 1",
            np.array([k - 1.0, s - 1.0]),
            np.array([[0.0, 1.0], [s, 0.0]]),
        ),
    }
    rows = []
    for name, (h0, gap, G) in cases.items():
        stat = float(gap @ np.linalg.solve(G @ S @ G.T, gap))
        rows.append(
            {
                "distribution": name,
                "hypothesis": h0,
                "chi2": stat,
                "df": len(gap),
                "p_value": float(stats.chi2.sf(stat, len(gap))),
            }
        )
    return pd.DataFrame(rows)


@records_call("gengam")
@weight_rule("gengam")
def gengam(
    formula: str,
    data: pd.DataFrame,
    *,
    scale: Optional[str] = None,
    shape: Optional[str] = None,
    vce: Optional[str] = None,
    cluster: Optional[str] = None,
    weights: Optional[str] = None,
    weights_as: Optional[str] = None,
    maxiter: int = 1000,
    alpha: float = 0.05,
) -> MeanModelResult:
    """
    Generalized gamma regression of a positive, skewed outcome such as a
    medical cost (Stata ``streg, distribution(ggamma) time`` without
    censoring).

    ``log y = x'b + sigma w`` with ``w`` the standardised log of a gamma
    variable of shape ``kappa^-2``. The lognormal (``kappa = 0``), Weibull
    (``kappa = 1``), gamma (``kappa = sigma``) and exponential (``kappa =
    sigma = 1``) models are special cases, so the fit tells which of them the
    data accept, and gives a mean that does not need one of them to hold.

    Parameters
    ----------
    formula : str
        ``"cost ~ x1 + C(g)"``; the outcome must be positive. For an outcome
        with zeros use this model as the second part of a two-part model.
    data : pd.DataFrame
        Estimation data.
    scale : str, optional
        Covariates of ``log(sigma)``, ``"x1 + x2"`` (``streg,
        ancillary()``): heteroskedasticity of the log outcome, which matters
        for the mean.
    shape : str, optional
        Covariates of ``kappa`` (``streg, anc2()``).
    vce : {"oim", "robust", "cluster"}, optional
        Observed information (default), robust or clustered covariance.
    cluster : str, optional
        Cluster identifier.
    weights : str, optional
        Weight column.
    weights_as : {"frequency", "sampling"}, optional
        Reading of ``weights``; sampling weights imply ``vce="robust"``.
    maxiter : int, default 1000
        Iterations of the quasi-Newton search.
    alpha : float, default 0.05
        Level of the reported intervals.

    Returns
    -------
    MeanModelResult
        Coefficients of the index, then ``"log(sigma):..."`` and
        ``"kappa:..."``. ``predict(type="mean")`` is ``E(y | x)``,
        ``"median"`` the median, ``"xb"`` and ``"sigma"`` the parameters of
        each row; ``margins()`` gives average marginal effects on the mean
        through all three equations. ``model_info["special_cases"]`` holds
        Wald tests of the nested distributions when ``scale`` and ``shape``
        have no covariates.

    Notes
    -----
    The coefficients are those of ``E(log y)`` up to a constant; with
    ``scale=`` the proportional effect on the mean is not the coefficient:
    use ``margins``. The mean is ``exp(x'b) kappa^(2 sigma / kappa)
    Gamma(kappa^-2 + sigma / kappa) / Gamma(kappa^-2)``; it is infinite when
    ``kappa sigma <= -1``. ``loglik`` is the likelihood of ``log y``, as
    ``streg`` prints it; ``model_info["loglik_levels"]`` is that of ``y``.

    .. versionchanged:: 1.62.0
        The standard errors of ``margins()`` and ``predict(se=True)`` no longer
        depend on the units of the covariates; they were wrong for covariates in
        the tens of thousands.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> x = rng.normal(size=1500)
    >>> mu = np.exp(1 + 0.4 * x)
    >>> df = pd.DataFrame({"x": x, "cost": rng.gamma(2.0, mu / 2.0)})
    >>> res = sp.gengam("cost ~ x", df)
    >>> tests = res.model_info["special_cases"].set_index("distribution")
    >>> bool(tests.loc["gamma", "p_value"] > 0.05)
    True
    >>> bool(tests.loc["lognormal", "p_value"] < 0.01)
    True
    >>> bool(abs(res.predict().mean() / df["cost"].mean() - 1) < 0.02)
    True

    References
    ----------
    [@manning2005generalized]
    """
    who = "gengam"
    p = prepare(who, formula, [scale, shape], data, cluster, weights, weights_as, alpha)
    sampling = p.weights_read == "sampling"
    kind = _vce(f"sp.{who}", vce, cluster, sampling)
    if np.any(p.y <= 0):
        raise MethodIncompatibility(
            f"sp.{who}: {int(np.sum(p.y <= 0))} rows have a zero or negative "
            f"{p.depvar!r}.",
            recovery_hint="Model the positive values here and the zeros in a "
            "first part, for example with sp.logit (a two-part model).",
        )
    X, Z, G = p.X
    k, q = X.shape[1], Z.shape[1]
    ly, w = np.log(p.y), p.w
    W = w / w.mean()
    # standardise: the search runs on log y less its OLS fit, in units of s
    root = np.sqrt(W)[:, None]
    b0 = _lstsq(X * root, ly * root[:, 0], rcond=None)[0]
    e = ly - X @ b0
    s0 = float(np.sqrt(np.mean(W * e * e)))
    if s0 <= 1e-10 * max(1.0, float(np.abs(ly).max())):
        raise NumericalInstability(
            f"sp.{who}: the covariates fit log({p.depvar}) exactly.",
            recovery_hint="Check whether a covariate is the outcome itself.",
        )
    m = np.sqrt(np.mean(X * X, axis=0))
    units = np.concatenate([s0 / m, np.ones(q + G.shape[1])])
    move = np.concatenate([b0, np.zeros(q + G.shape[1])])
    one = p.names[1].index("_cons")
    move[k + one] = np.log(s0)

    def split(t: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return X @ t[:k], Z @ t[k : k + q], G @ t[k + q :]

    def density(t: np.ndarray) -> np.ndarray:
        eta, ls, kap = split(t)
        return np.asarray(_log_density((ly - eta) / np.exp(ls), kap) - ls)

    def objective(u: np.ndarray) -> np.ndarray:
        return np.asarray(w * density(move + units * u))

    best = None
    for k0 in (0.3, -0.3, 1.0):
        u0 = np.zeros(units.size)
        u0[k + q + p.names[2].index("_cons")] = k0
        with np.errstate(all="ignore"):
            fit = ml_fit(objective, u0, maxiter=int(maxiter))
        ll = float(np.sum(np.real(objective(fit[0]))))
        if best is None or ll > best[1] + 1e-8 * abs(best[1]):
            best = (fit, ll)
        if fit[3]:
            break
    assert best is not None
    (u, scores, H, converged, grad, iters), loglik = best
    theta = move + units * u
    if not converged:
        warnings.warn(
            f"sp.{who}: the likelihood did not converge (largest score {grad:.3g}).",
            ConvergenceWarning,
            stacklevel=3,
        )
    n_clusters = (
        require_two_clusters(p.clusters, f"sp.{who}")
        if p.clusters is not None
        else None
    )
    per_row = scores / w[:, None]
    bread = information_inverse(H, f"sp.{who}")
    Vu = _covariance(bread, per_row, w, kind, sampling, p.clusters)
    V = Vu * np.outer(units, units)
    names = (
        p.names[0]
        + [f"log(sigma):{c}" for c in p.names[1]]
        + [f"kappa:{c}" for c in p.names[2]]
    )
    build = designer(p, who)
    from ..survival._families import ggamma_log_mean, ggamma_median_shift

    def mean(t: np.ndarray, frame: pd.DataFrame, what: str) -> np.ndarray:
        A, B, C = build(frame)
        eta, s, kap = A @ t[:k], np.exp(B @ t[k : k + q]), C @ t[k + q :]
        if what == "xb":
            return np.asarray(eta)
        if what == "sigma":
            return np.asarray(s)
        if what == "median":
            return np.asarray(np.exp(eta + s * ggamma_median_shift(kap)))
        return np.asarray(np.exp(eta + ggamma_log_mean(s, kap)))

    fitted = mean(theta, p.frame, "mean")
    if np.any(np.isinf(fitted)):
        warnings.warn(
            f"sp.{who}: kappa * sigma <= -1 in {int(np.isinf(fitted).sum())} rows, "
            "where the fitted distribution has no mean.",
            ConvergenceWarning,
            stacklevel=3,
        )
    info: Dict[str, Any] = {
        "model_type": "Generalized gamma regression",
        "depvar": p.depvar,
        "loglik_levels": loglik - float(w @ ly),
        "scale": p.texts[1],
        "shape": p.texts[2],
        "cluster": cluster,
        "n_clusters": n_clusters,
        "weights": weights,
        "weights_as": p.weights_read,
    }
    if q == 1 and G.shape[1] == 1:
        info["special_cases"] = _special_cases(theta, V, k)
    used: List[str] = p.texts
    return MeanModelResult(
        command=who,
        formula=formula,
        params=pd.Series(theta, index=names),
        std_errors=pd.Series(se_from_vcov(V), index=names),
        vcov=pd.DataFrame(V, index=names, columns=names),
        n_obs=len(p.y) if weights is None or sampling else int(round(w.sum())),
        vce=kind,
        alpha=float(alpha),
        converged=bool(converged),
        iterations=int(iters),
        fitted=pd.Series(fitted, index=p.frame.index, name=p.depvar),
        loglik=loglik,
        model_info=info,
        _mean=mean,
        _frame=p.frame,
        _weights=w,
        _moves=covariate_moves(used, p.frame),
        _kinds=("mean", "median", "xb", "sigma"),
    )
