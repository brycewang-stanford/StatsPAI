"""Dose-response curve by regression on the generalized propensity score.

The parametric estimator of Hirano and Imbens [@hirano2004propensity] as
Stata ``doseresponse`` [@bia2008stata] lays it out:

1. the normal model of :mod:`.gpscore` gives the score ``R_i`` at the
   observed dose;
2. the outcome is regressed on a constant, powers of the dose ``T`` (on its
   own scale, whatever the transform of step 1), powers of ``R`` and ``T R``;
3. the curve at ``t`` is the average over *all* units of the fitted value at
   ``(t, r(t, X_i))``.

The bootstrap repeats the three steps. The analytic standard error is the
sandwich of the stacked estimating equations of the three steps, so it
carries the sampling error of the score into the curve; a transform
parameter (Box-Cox power, zero-skewness shift) is taken as known there and
re-estimated by the bootstrap.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from ..core._linalg import lstsq as _lstsq
from ..core._linalg import matrix_rank as _matrix_rank
from ..core.results import CausalResult
from ..exceptions import DataInsufficient, MethodIncompatibility
from .gpscore import TRANSFORMS, NormalGPS

__all__ = ["hirano_imbens_curve"]


def _design(
    t: np.ndarray, r: np.ndarray, p: int, q: int, interaction: bool
) -> np.ndarray:
    cols = [np.ones(len(t))]
    cols += [t**j for j in range(1, p + 1)]
    cols += [r**j for j in range(1, q + 1)]
    if interaction:
        cols.append(t * r)
    return np.column_stack(cols)


def _design_dr(
    t: np.ndarray, r: np.ndarray, p: int, q: int, interaction: bool
) -> np.ndarray:
    """Derivative of :func:`_design` with respect to the score."""
    cols = [np.zeros(len(t))] * (1 + p)
    cols += [j * r ** (j - 1) for j in range(1, q + 1)]
    if interaction:
        cols.append(t)
    return np.column_stack(cols)


class _Fit:
    """One pass of the three steps on given rows."""

    def __init__(
        self, y: np.ndarray, t: np.ndarray, X: np.ndarray, opts: Dict[str, Any]
    ) -> None:
        from ..inference._glm_adjustment import fit_glm, glm_mean

        self.opts = opts
        self.shape = (opts["treat_degree"], opts["gps_degree"], opts["interaction"])
        self.gps = NormalGPS(t, X, opts["transform"], opts.get("density_sd", "ml"))
        self.t, self.y = t, y
        self.r = self.gps.density(t)
        F = _design(t, self.r, *self.shape)
        self.scale = np.sqrt(np.mean(F**2, axis=0))
        self.F = F / self.scale
        if _matrix_rank(self.F) < F.shape[1]:
            raise MethodIncompatibility(
                "dose_response(method='hirano_imbens'): the terms in the dose and "
                "its score are collinear.",
                recovery_hint="Lower treat_degree= / gps_degree=.",
            )
        who = "dose_response(method='hirano_imbens')"
        self.kind = opts["outcome_type"]
        if self.kind == "linear":
            self.gamma = _lstsq(self.F, y, rcond=None)[0]
        else:
            self.gamma = fit_glm(y, self.F, self.kind, who)
        self._mean = glm_mean

    def curve(self, doses: np.ndarray) -> np.ndarray:
        out = np.empty(len(doses))
        for k, dose in enumerate(doses):
            at = np.full(len(self.t), dose)
            f = _design(at, self.gps.density(dose * np.ones(len(at))), *self.shape)
            out[k] = self._mean(f / self.scale @ self.gamma, self.kind)[0].mean()
        return out

    def _score_influence(self) -> np.ndarray:
        """Influence values of the treatment coefficients and of sigma."""
        e, s, A = self.gps.resid, self.gps.sigma, self.gps.A
        beta = (A * e[:, None]) @ np.linalg.inv(A.T @ A / len(e))
        return np.column_stack([beta, (self.gps.inflate * e**2 - s**2) / (2 * s)])

    def _density_gradient(self, dose: np.ndarray, r: np.ndarray) -> np.ndarray:
        """Derivative of the score at ``dose`` in those parameters."""
        s = self.gps.sigma
        e = self.gps.g(dose) - self.gps.fitted
        return np.column_stack(
            [self.gps.A * (r * e / s**2)[:, None], r * (e**2 / s**3 - 1 / s)]
        )

    def influence(self, doses: np.ndarray) -> np.ndarray:
        """Influence values of the curve, ``len(doses) x n``."""
        n = len(self.t)
        first = self._score_influence()
        mu, dmu = self._mean(self.F @ self.gamma, self.kind)
        u = self.y - mu
        Fr = _design_dr(self.t, self.r, *self.shape) / self.scale
        slope = Fr @ self.gamma
        dR = self._density_gradient(self.t, self.r)
        G = (Fr * u[:, None] - self.F * (dmu * slope)[:, None]).T @ dR / n
        M = (self.F * dmu[:, None]).T @ self.F / n
        gamma = (self.F * u[:, None] + first @ G.T) @ np.linalg.inv(M)
        out = np.empty((len(doses), n))
        for k, dose in enumerate(doses):
            at = np.full(n, dose)
            r = self.gps.density(at)
            f = _design(at, r, *self.shape) / self.scale
            m, dm = self._mean(f @ self.gamma, self.kind)
            fr = _design_dr(at, r, *self.shape) / self.scale
            by_first = (
                self._density_gradient(at, r) * (dm * (fr @ self.gamma))[:, None]
            ).mean(axis=0)
            by_gamma = (f * dm[:, None]).mean(axis=0)
            out[k] = m - m.mean() + gamma @ by_gamma + first @ by_first
        return out


def _check(opts: Dict[str, Any], y: np.ndarray) -> None:
    who = "dose_response(method='hirano_imbens')"
    if opts["transform"] not in TRANSFORMS:
        raise MethodIncompatibility(
            f"{who}: transform must be one of {list(TRANSFORMS)}; got "
            f"{opts['transform']!r}."
        )
    if opts.get("density_sd", "ml") not in ("ml", "unbiased"):
        raise MethodIncompatibility(
            f"{who}: density_sd must be 'ml' or 'unbiased'; got "
            f"{opts['density_sd']!r}."
        )
    for name in ("treat_degree", "gps_degree"):
        if opts[name] not in (1, 2, 3):
            raise MethodIncompatibility(
                f"{who}: {name} must be 1, 2 or 3; got {opts[name]!r}."
            )
    if opts["outcome_type"] not in ("linear", "logit", "poisson"):
        raise MethodIncompatibility(
            f"{who}: outcome_type must be 'linear', 'logit' or 'poisson'; got "
            f"{opts['outcome_type']!r}."
        )
    if opts["outcome_type"] != "linear":
        from ..inference._glm_adjustment import check_outcome

        check_outcome(y, opts["outcome_type"])


def hirano_imbens_curve(
    y: np.ndarray,
    t: np.ndarray,
    X: np.ndarray,
    doses: np.ndarray,
    quartiles: Tuple[float, float],
    *,
    delta: Optional[float],
    n_bootstrap: int,
    alpha: float,
    random_state: int,
    opts: Dict[str, Any],
    covariate_names: Optional[Sequence[str]] = None,
) -> CausalResult:
    """Curve, standard errors and the interquartile contrast."""
    _check(opts, y)
    fit = _Fit(y, t, X, opts)
    K = len(doses)
    points = [doses, np.asarray(quartiles)]
    if delta is not None:
        points.append(doses + delta)
    grid = np.concatenate(points)
    if opts["transform"] != "identity":
        with np.errstate(divide="ignore", invalid="ignore"):
            bad = ~np.isfinite(fit.gps.g(grid))
        if bad.any():
            raise MethodIncompatibility(
                "dose_response(method='hirano_imbens'): the transform "
                f"{opts['transform']!r} is not defined at dose "
                f"{float(grid[bad][0]):g}.",
                recovery_hint="Choose positive doses.",
            )
    est = fit.curve(grid)
    n = len(y)
    info: Dict[str, Any] = {}
    if n_bootstrap:
        rng = np.random.default_rng(random_state)
        draws = np.full((n_bootstrap, len(grid)), np.nan)
        for b in range(n_bootstrap):
            idx = rng.integers(0, n, size=n)
            try:
                draws[b] = _Fit(y[idx], t[idx], X[idx], opts).curve(grid)
            except (MethodIncompatibility, RuntimeError, np.linalg.LinAlgError):
                continue  # a degenerate resample; counted below
        good = np.isfinite(draws).all(axis=1)
        if good.sum() < 2:
            raise DataInsufficient(
                "dose_response(method='hirano_imbens'): fewer than two bootstrap "
                "resamples could be fitted.",
                recovery_hint="Pass n_bootstrap=0 for the analytic standard error.",
            )
        dev = draws[good] - draws[good].mean(axis=0)
        cov = dev.T @ dev / (good.sum() - 1)
        info.update(
            se_method="bootstrap",
            n_bootstrap=int(n_bootstrap),
            n_bootstrap_failed=int(n_bootstrap - good.sum()),
        )
    else:
        psi = fit.influence(grid)
        cov = psi @ psi.T / n**2
        info["se_method"] = "stacked estimating equations"
    z = stats.norm.ppf(1 - alpha / 2)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    curve = est[:K]
    marg = np.gradient(curve, doses) if K >= 2 else np.zeros(K)
    detail = pd.DataFrame(
        {
            "dose": doses,
            "response": curve,
            "se": se[:K],
            "ci_lower": curve - z * se[:K],
            "ci_upper": curve + z * se[:K],
            "marginal_effect": marg,
        }
    )
    if delta is not None:
        shift = est[K + 2 :] - curve
        a = np.arange(K)
        var = cov[a, a] + cov[K + 2 + a, K + 2 + a] - 2 * cov[a, K + 2 + a]
        detail["delta_effect"] = shift
        detail["delta_se"] = np.sqrt(np.maximum(var, 0.0))
    effect = float(est[K + 1] - est[K])
    se_eff = float(np.sqrt(max(cov[K, K] + cov[K + 1, K + 1] - 2 * cov[K, K + 1], 0.0)))
    terms = ["Intercept"]
    terms += ["T"] + [f"T^{j}" for j in range(2, opts["treat_degree"] + 1)]
    terms += ["GPS"] + [f"GPS^{j}" for j in range(2, opts["gps_degree"] + 1)]
    terms += ["T*GPS"] if opts["interaction"] else []
    names = list(covariate_names or [f"x{j + 1}" for j in range(X.shape[1])])
    info.update(
        method="hirano_imbens",
        dose_range=(float(doses.min()), float(doses.max())),
        n_dose_points=K,
        avg_marginal_effect=float(np.mean(marg)),
        effect_25_to_75=effect,
        dose_25=float(quartiles[0]),
        dose_75=float(quartiles[1]),
        headline_doses="25th and 75th percentiles of the observed treatment",
        curve_monotone=bool(np.all(np.diff(curve) > 0) or np.all(np.diff(curve) < 0)),
        outcome_coefficients=dict(zip(terms, (fit.gamma / fit.scale).tolist())),
        treatment_coefficients=dict(zip(["Intercept", *names], fit.gps.beta.tolist())),
        sigma=fit.gps.sigma,
        density_sd=opts.get("density_sd", "ml"),
        transform=opts["transform"],
        transform_params=fit.gps.transform_params,
        outcome_type=opts["outcome_type"],
        delta=delta,
    )
    return CausalResult(
        method="Dose-Response (GPS regression, Hirano & Imbens 2004)",
        estimand="E[Y(t75)] - E[Y(t25)]",
        estimate=effect,
        se=se_eff,
        pvalue=(
            float(2 * stats.norm.sf(abs(effect / se_eff))) if se_eff > 0 else np.nan
        ),
        ci=(effect - z * se_eff, effect + z * se_eff),
        alpha=alpha,
        n_obs=n,
        detail=detail,
        model_info=info,
        _citation_key="dose_response",
    )
