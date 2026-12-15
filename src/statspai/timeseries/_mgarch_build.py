"""From validated input to :class:`MGARCHResult`, one function per
estimation route of :func:`statspai.mgarch`."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..exceptions import NumericalInstability
from . import _mgarch_factor as _mf
from . import _mgarch_fit as _fit
from . import _mgarch_forecast as _fc
from ._mgarch_input import FutureRegressors
from ._mgarch_models import (
    Bekk,
    CorrelationModel,
    Design,
    DiagonalVech,
    corr_names,
    corr_vector,
)
from ._mgarch_results import MGARCHResult


@dataclass
class Job:
    """One call of ``sp.mgarch`` after validation."""

    Y: np.ndarray
    series: List[str]
    index: pd.Index
    X: List[np.ndarray]
    X_full: List[np.ndarray]
    x_names: List[List[str]]
    Z: List[np.ndarray]
    z_names: List[List[str]]
    mean: bool
    model: str
    p: int
    q: int
    dist: str
    presample: str
    constraints: str
    vce: Optional[str]
    ssc: Optional[str]
    window: Optional[int]
    lam: Optional[float]

    @property
    def T(self) -> int:
        return int(self.Y.shape[0])

    @property
    def k(self) -> int:
        return int(self.Y.shape[1])


class GarchVariances:
    """Variance forecasts of GARCH(p, q) equations side by side."""

    def __init__(
        self,
        omega: np.ndarray,
        alpha: np.ndarray,
        beta: np.ndarray,
        e: np.ndarray,
        h: np.ndarray,
    ) -> None:
        keep = max(alpha.shape[0], beta.shape[0], 1)
        self.omega, self.alpha, self.beta = omega, alpha, beta
        self.e, self.h = e[-keep:].copy(), h[-keep:].copy()

    def __call__(self, h: int, omega: Optional[np.ndarray] = None) -> np.ndarray:
        om = np.tile(self.omega, (h, 1)) if omega is None else omega
        return _fc.garch_variance_forecast(
            om, self.alpha, self.beta, self.e, self.h, h
        )  # fmt: skip


class FittedVariances:
    """Variance forecasts of univariate :func:`statspai.garch` fits."""

    def __init__(self, fits: Sequence[Any]) -> None:
        self.fits = list(fits)

    def __call__(self, h: int) -> np.ndarray:
        return np.column_stack([f.forecast(h) for f in self.fits])


class CopulaDraw:
    """Draws of the standardised vector of the next date."""

    def __init__(
        self, R: np.ndarray, nu: Optional[float], marginals: Sequence[Any], pit: bool
    ) -> None:
        self.L, self.nu, self.pit = np.linalg.cholesky(R), nu, pit
        self.margins = [(m.dist, m.dist_params(m.theta)) for m in marginals]

    def __call__(self, rng: np.random.Generator, n: int) -> np.ndarray:
        from scipy.stats import norm
        from scipy.stats import t as student

        from . import _garch_dists as _gd

        x = rng.standard_normal((n, self.L.shape[0])) @ self.L.T
        if self.nu is not None:
            x = x / np.sqrt(rng.chisquare(self.nu, n) / self.nu)[:, None]
        if not self.pit:
            nu = float(self.nu or np.inf)
            return np.asarray(x * np.sqrt((nu - 2.0) / nu), float)
        u = norm.cdf(x) if self.nu is None else student.cdf(x, self.nu)
        out = np.empty_like(x)
        for i, (dist, extra) in enumerate(self.margins):
            if dist == "normal":
                out[:, i] = norm.ppf(u[:, i])
            elif dist == "t":
                nu_i = extra[0]
                scale = np.sqrt((nu_i - 2.0) / nu_i)
                out[:, i] = student.ppf(u[:, i], nu_i) * scale
            else:
                # the skewed t quantile is a root search: interpolate it
                grid = np.concatenate(
                    [10.0 ** np.arange(-8.0, -2.0, 0.25), np.linspace(0.01, 0.99, 197)]
                )
                grid = np.unique(np.concatenate([grid, 1.0 - grid]))
                val = [_gd.quantile(float(g), dist, extra) for g in grid]
                out[:, i] = np.interp(u[:, i], grid, val)
        return out


def _result(
    job: Job,
    names: Sequence[str],
    theta: np.ndarray,
    vcov: Optional[np.ndarray],
    loglik: float,
    H: np.ndarray,
    e: np.ndarray,
    n_params: int,
    *,
    vce: Optional[str],
    estimation: str,
    method: str,
    converged: bool,
    forecaster: Any,
    mean: Any,
    nu: Optional[float] = None,
    skip: int = 0,
    n_obs: Optional[int] = None,
    extra: Optional[Dict[str, Any]] = None,
    diagnostics: Optional[Dict[str, Any]] = None,
    reader: Any = None,
    draw: Any = None,
) -> MGARCHResult:
    names = list(names)
    T = H.shape[0] if n_obs is None else n_obs
    V = None
    se = np.full(len(names), np.nan)
    if vcov is not None and len(names):
        if vce == "robust" and job.ssc == "stata":
            vcov = vcov * T / (T - 1.0)
        V = pd.DataFrame(vcov, index=names, columns=names)
        with np.errstate(invalid="ignore"):
            se = np.sqrt(np.diag(vcov))
    res = MGARCHResult(
        model=job.model,
        series=job.series,
        params=pd.Series(np.asarray(theta, float), index=names, name="coef"),
        std_errors=pd.Series(se, index=names, name="std_error"),
        vcov=V,
        vce=vce if len(names) else None,
        log_likelihood=float(loglik),
        aic=float(-2.0 * loglik + 2.0 * n_params),
        bic=float(-2.0 * loglik + np.log(T) * n_params),
        n_params=int(n_params),
        n_obs=int(H.shape[0]),
        covariances=H,
        residuals=pd.DataFrame(e, index=job.index[skip:], columns=job.series),
        dist=job.dist,
        nu=nu,
        p=job.p,
        q=job.q,
        estimation=estimation,
        presample=job.presample,
        converged=converged,
        extra=dict(extra or {}),
        diagnostics={"method": method, **(diagnostics or {})},
    )
    res._forecaster, res._mean = forecaster, mean
    res._reader, res._draw = reader, draw
    return res


def _demeaned(job: Job) -> Tuple[np.ndarray, Any]:
    mu = job.Y.mean(axis=0) if job.mean else np.zeros(job.k)
    mean = FutureRegressors(
        mu, [np.zeros(0)] * job.k, [[] for _ in job.series], job.series, "exog"
    )
    return job.Y - mu, mean


def fit_joint(job: Job, structure: str, targeting: bool) -> MGARCHResult:
    """CCC, DCC, VCC, diagonal VECH and BEKK by maximum likelihood."""
    x_names = [(["mu"] if job.mean else []) + ns for ns in job.x_names]
    d = Design(
        job.Y,
        job.series,
        job.X_full,
        x_names,
        job.Z,
        job.z_names,
        job.p,
        job.q,
        job.dist,
        job.presample,
        job.constraints == "stationary",
    )
    model: Any
    if job.model == "dvech":
        model = DiagonalVech(d, targeting)
    elif job.model == "bekk":
        model = Bekk(d, structure, targeting)
    else:
        model = CorrelationModel(d, job.model, job.window)
    fit = _fit.maximize(model)
    theta = fit["theta"]
    vce = job.vce or "oim"
    edge = _fit.at_bounds(model, theta)
    cov = _fit.covariance(model, theta, vce, edge)
    ok = _fit.warn_fit("mgarch", model.names, edge, cov)
    ev = model.evaluate(theta)
    H = np.ascontiguousarray(model.covariance(ev))
    coefs = [model.block(theta, f"mean{i}") for i in range(d.k)]
    const = np.array([c[0] if job.mean else 0.0 for c in coefs])
    slopes = [c[int(job.mean) :] for c in coefs]
    mean = FutureRegressors(const, slopes, job.x_names, job.series, "exog")
    extra: Dict[str, Any] = {}
    reader = None
    n_par = theta.size
    if job.model in ("dvech", "bekk"):
        extra = {"const": ev["const"], "A": ev["A"], "B": ev["B"]}
        if targeting:
            n_par += d.k * (d.k + 1) // 2
        if job.model == "bekk":
            from ._mgarch_models import persistence_bekk

            extra["persistence"] = persistence_bekk(ev["A"], ev["B"])
        forecaster: Any = _fc.LinearCovariance(
            ev["const"], ev["A"], ev["B"], ev["e"], H, job.model == "dvech"
        )
    else:
        om = np.array([model.block(theta, f"omega{i}")[0] for i in range(d.k)])
        al = np.column_stack([model.block(theta, f"alpha{i}") for i in range(d.k)])
        be = np.column_stack([model.block(theta, f"beta{i}") for i in range(d.k)])
        variances = GarchVariances(om, al, be.reshape(d.p, d.k), ev["e"], ev["h"])
        if d.het:
            gam = [model.block(theta, f"het{i}") for i in range(d.k)]
            reader = FutureRegressors(
                om, gam, job.z_names, job.series, "variance_exog", exponential=True
            )
        extra["target"] = ev["target"]
        R1, rho = _next_correlation(job.model, ev["Q_next"], ev["target"])
        if job.model != "ccc":
            rho = float(model.block(theta, "a")[0] + model.block(theta, "b")[0])
        forecaster = _fc.CorrelationForecast(variances, R1, ev["target"], rho)
    return _result(
        job,
        model.names,
        theta,
        cov["vcov"],
        fit["loglik"],
        H,
        ev["e"],
        n_par,
        vce=vce,
        estimation="ml",
        method="maximum likelihood",
        converged=ok,
        forecaster=forecaster,
        mean=mean,
        nu=model.nu_of(theta),
        extra=extra,
        diagnostics={"convergence_measure": cov["decrement"]},
        reader=reader,
    )


def _next_correlation(
    kind: str, state: Optional[np.ndarray], target: np.ndarray
) -> Tuple[np.ndarray, float]:
    from ._mgarch_twostep import cov2cor

    if kind == "ccc" or state is None:
        return target, 0.0
    return (cov2cor(state) if kind == "dcc" else state), 0.0


def fit_two_step(job: Job, variance_model: str, copula: str) -> MGARCHResult:
    """Univariate GARCH models, then the correlations or the copula."""
    from ._mgarch_angles import AngleCopula
    from ._mgarch_twostep import (
        CopulaStep,
        CorrelationStep,
        Marginal,
        cov2cor,
        first_step_state,
        sample_cov,
        two_step_vcov,
    )

    is_cop = job.model == "copula"
    margins = [
        Marginal(
            job.Y[:, i],
            s,
            job.X[i],
            job.x_names[i],
            job.mean,
            job.p,
            job.q,
            job.presample,
            job.constraints,
            variance_model,
            job.dist if is_cop else "normal",
        )
        for i, s in enumerate(job.series)
    ]
    thetas = [m.theta for m in margins]
    names = [n for m in margins for n in m.names]
    theta1 = np.concatenate(thetas)
    ll1 = float(sum(m.fit.log_likelihood for m in margins))
    pit = is_cop and copula != "angles"
    state = first_step_state(margins, thetas, pit)
    k = job.k
    step: Any
    if is_cop and copula == "angles":
        step = AngleCopula(state, job.window or max(k, k * (k - 1) // 2) + 1)
    elif is_cop:
        step = CopulaStep(state, copula)
    else:
        window = job.window or k + 1
        step = CorrelationStep(state, job.model, job.dist, job.presample, window)
    if step.names:
        fit = _fit.maximize(step)
        theta2, ll2 = fit["theta"], fit["loglik"]
    else:
        theta2, ll2 = np.zeros(0), float(np.sum(step.terms(np.zeros(0))))
    edge = _fit.at_bounds(step, theta2)
    vce = job.vce or ("oim" if copula == "angles" else "robust")
    if copula == "angles" and vce != "oim":
        _refuse_vce(vce, "copula='angles'")
    if vce == "opg":
        _refuse_vce(vce, "estimation='two_step'")
    irregular = [m.name for m in margins if not m.regular]
    if irregular:
        warnings.warn(
            f"mgarch: the univariate fits of {irregular} are not interior "
            "maxima; standard errors of the two-step estimator are not "
            "computed.",
            RuntimeWarning,
            stacklevel=4,
        )
        cov: Dict[str, Any] = {"vcov": None, "decrement": 0.0}
        ok = False
    elif copula == "angles":
        cov = _angle_vcov(margins, step, theta2, edge)
        ok = _fit.warn_fit("mgarch", step.names, edge, cov)
    else:
        cov = two_step_vcov(margins, step, theta2, vce, edge)
        ok = _fit.warn_fit("mgarch", step.names, edge, cov)
    theta = np.concatenate([theta1, theta2])
    names += step.names
    vcov = cov["vcov"]
    S2 = np.column_stack([m.filter(m.theta)[0] for m in margins])
    e = np.column_stack([m.filter(m.theta)[1] for m in margins])
    sd = np.sqrt(S2)
    variances = FittedVariances([m.fit for m in margins])
    n_par = theta.size
    if copula == "angles":
        R = step.correlations(theta2)[:-1]
        path = step.angle_path(theta2)
        rho = float(theta2[0] + theta2[1])
        forecaster: Any = _fc.AngleForecast(variances, path[-1], theta2[3:], rho, k)
        extra: Dict[str, Any] = {"angles": path[:-1], "window": step.window}
    else:
        x = step.data(theta2, state)
        tau = sample_cov(x)
        R, nxt = step.path(theta2, x, tau)
        target = cov2cor(tau)
        R1, _ = _next_correlation(step.kind, nxt, target)
        rho = float(theta2[0] + theta2[1]) if step.kind != "ccc" else 0.0
        forecaster = _fc.CorrelationForecast(variances, R1, target, rho)
        extra = {"target": target, "target_covariance": tau}
        n_par += k * (k - 1) // 2
    if step.kind == "ccc":
        # the constant correlations are parameters: report them
        theta = np.concatenate([theta, corr_vector(extra["target"])])
        m1 = vcov.shape[0] if vcov is not None else 0
        names = names + corr_names(job.series)
        if vcov is not None:
            vcov = _append_rho(vcov, cov, m1, job.T, extra["target"], state)
    H = R * sd[:, :, None] * sd[:, None, :]
    if is_cop:
        ll = ll1 + ll2
    else:
        ll = ll2 - float(np.sum(np.log(sd)))
    mean = _margin_mean(job, margins)
    nu = step.nu_of(theta2) if hasattr(step, "nu_of") else float(theta2[2])
    draw = None
    if is_cop:
        R_next = forecaster.correlation(1)[0]
        draw = CopulaDraw(R_next, nu, margins, pit)
    extra["copula"] = copula if is_cop else None
    if not is_cop:
        extra.pop("copula")
    return _result(
        job,
        names,
        theta,
        vcov,
        ll,
        np.ascontiguousarray(H),
        e,
        n_par,
        vce=vce,
        estimation="two_step",
        method="univariate GARCH models, then the "
        + ("copula" if is_cop else "correlations"),
        converged=ok,
        forecaster=forecaster,
        mean=mean,
        nu=nu,
        extra=extra,
        diagnostics={
            "convergence_measure": cov["decrement"],
            "loglik_margins": ll1,
            "loglik_second_step": ll2,
        },
        draw=draw,
    )


def _refuse_vce(vce: str, where: str) -> None:
    from ..exceptions import MethodIncompatibility

    raise MethodIncompatibility(
        f"mgarch: vce={vce!r} is not available with {where}.",
        recovery_hint="Use vce='oim'" + ("." if "angles" in where else " or 'robust'."),
    )


def _append_rho(
    vcov: np.ndarray,
    cov: Dict[str, Any],
    m: int,
    T: int,
    R: np.ndarray,
    z: np.ndarray,
) -> np.ndarray:
    """Covariance with the rows of the constant correlations added."""
    r = corr_vector(R).size
    out = np.full((m + r, m + r), np.nan)
    out[:m, :m] = vcov
    if "rho_vcov" in cov:
        out[m:, m:] = cov["rho_vcov"]
        free = np.flatnonzero(np.isfinite(np.diag(vcov)))
        out[np.ix_(np.arange(m, m + r), free)] = cov["rho_cross"]
        out[np.ix_(free, np.arange(m, m + r))] = cov["rho_cross"].T
    else:
        # Gaussian information of sample correlations with z as given
        from ._mgarch_models import corr_matrix, ll_terms

        from . import _garch_numerics as _gn  # isort: skip

        k = R.shape[0]

        def nll(v: np.ndarray) -> float:
            C = corr_matrix(v, k)
            q = np.einsum("ti,ij,tj->t", z, np.linalg.inv(C), z)
            ld = np.full(T, np.linalg.slogdet(C)[1])
            return float(-np.sum(ll_terms(ld, q, k, None)))

        rho = corr_vector(R)
        Hess = _gn.numeric_hessian(nll, rho, np.ones(r), richardson=True)
        out[m:, m:] = np.linalg.inv(Hess)
        out[m:, :m] = 0.0
        out[:m, m:] = 0.0
    return out


def _angle_vcov(
    margins: Sequence[Any], step: Any, theta2: np.ndarray, edge: List[int]
) -> Dict[str, Any]:
    sub = _fit.covariance(step, theta2, "oim", edge)
    if sub["vcov"] is None:
        return {"vcov": None, "decrement": np.nan}
    K1 = sum(m.theta.size for m in margins)
    n = K1 + theta2.size
    out = np.zeros((n, n))
    pos = 0
    for m in margins:
        V = np.asarray(m.fit.vcov, float)
        size = m.theta.size
        out[pos : pos + size, pos : pos + size] = V
        pos += size
    out[K1:, K1:] = sub["vcov"]
    return {"vcov": out, "decrement": sub["decrement"]}


def _margin_mean(job: Job, margins: Sequence[Any]) -> FutureRegressors:
    const = np.array([m.theta[0] if job.mean else 0.0 for m in margins])
    slopes = [m.theta[m.layout.j_x : m.layout.j_psi] for m in margins]
    return FutureRegressors(const, slopes, job.x_names, job.series, "exog")


def fit_ewma(job: Job) -> MGARCHResult:
    e, mean = _demeaned(job)
    model = _mf.Ewma(e, job.dist)
    vce = job.vce or "oim"
    n_mean = job.k if job.mean else 0
    fixed_lam = job.lam is not None
    if fixed_lam and job.dist == "normal":
        theta = np.array([job.lam])
        ll = float(np.sum(model.terms(theta)))
        names: List[str] = []
        report, vcov, ok, dec = np.zeros(0), None, True, 0.0
    else:
        if fixed_lam:
            model.bounds[0] = (job.lam, job.lam)
            model.starts = lambda: [  # type: ignore[method-assign]
                np.array([job.lam, nu]) for nu in (5.0, 8.0, 20.0)
            ]
        fit = _fit.maximize(model)
        theta, ll = fit["theta"], fit["loglik"]
        edge = [0] if fixed_lam else _fit.at_bounds(model, theta)
        cov = _fit.covariance(model, theta, vce, edge)
        ok = _fit.warn_fit("mgarch", model.names, [] if fixed_lam else edge, cov)
        names, report, vcov = model.names, theta, cov["vcov"]
        dec = cov["decrement"]
        if fixed_lam:
            names, report = names[1:], theta[1:]
            vcov = None if vcov is None else vcov[1:, 1:]
    lam = float(theta[0])
    H = model.path(lam)
    k = job.k
    one = np.ones((1, k, k))
    forecaster = _fc.LinearCovariance(
        np.zeros((k, k)), (1.0 - lam) * one, lam * one, e, H[:-1], True
    )
    return _result(
        job,
        names,
        report,
        vcov,
        ll,
        np.ascontiguousarray(H[:-1]),
        e,
        len(names) + n_mean + k * (k + 1) // 2,
        vce=vce if names else None,
        estimation="ml",
        method="decay "
        + ("given" if fixed_lam else "by maximum likelihood")
        + ", from the second date",
        converged=ok,
        forecaster=forecaster,
        mean=mean,
        nu=float(theta[1]) if job.dist == "t" else None,
        n_obs=job.T - 1,
        extra={"lam": lam},
        diagnostics={"convergence_measure": dec},
    )


def _component_fits(
    job: Job, comps: np.ndarray, labels: Sequence[str]
) -> Tuple[List[Any], List[str], np.ndarray, np.ndarray]:
    from .garch import garch

    vce = job.vce or "oim"
    fits = [
        garch(
            comps[:, i],
            p=job.p,
            q=job.q,
            mean=False,
            presample=job.presample,
            vce=vce,
            constraints=job.constraints,  # type: ignore[arg-type]
        )
        for i in range(comps.shape[1])
    ]
    names = [f"{s}:{n}" for s, f in zip(labels, fits) for n in (f.param_names or [])]
    theta = np.concatenate([np.asarray(f.coef, float) for f in fits])
    size = theta.size // len(fits)
    vcov = np.zeros((theta.size, theta.size))
    for i, f in enumerate(fits):
        sl = slice(i * size, (i + 1) * size)
        vcov[sl, sl] = np.nan if f.vcov is None else f.vcov.to_numpy()
    return fits, names, theta, vcov


def _loading_arrays(fits: Sequence[Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    om = np.array([f.omega for f in fits])
    al = np.column_stack([np.asarray(f.alpha, float) for f in fits])
    be = np.column_stack([np.asarray(f.beta, float) for f in fits])
    return om, al, be.reshape(-1, len(fits))


def fit_cholesky(job: Job) -> MGARCHResult:
    e, mean = _demeaned(job)
    size = job.window or 36
    b, L = _mf.cholesky_components(e, size, 0.96 if job.lam is None else job.lam)
    labels = [job.series[0]] + [
        f"{s}|{','.join(job.series[:i])}" for i, s in enumerate(job.series) if i
    ]
    fits, names, theta, vcov = _component_fits(job, b, labels)
    V = np.column_stack([f.sigma2 for f in fits])
    H = np.einsum("tij,tj,tkj->tik", L, V, L)
    _, al, be = _loading_arrays(fits)
    forecaster = _fc.FactorForecast(L[-1], FittedVariances(fits), al, be)
    # the triangular matrices have unit determinant
    ll = float(sum(f.log_likelihood for f in fits))
    return _result(
        job,
        names,
        theta,
        vcov,
        ll,
        np.ascontiguousarray(H),
        e[size:],
        theta.size + (job.k if job.mean else 0),
        vce=job.vce or "oim",
        estimation="two_step",
        method=f"recursive regressions from date {size + 1}, then GARCH models",
        converged=True,
        forecaster=forecaster,
        mean=mean,
        skip=size,
        extra={
            "components": pd.DataFrame(b, index=job.index[size:], columns=labels),
            "cholesky": L,
            "component_variances": V,
            "window": size,
        },
    )


def fit_gogarch(job: Job, rotation: Any, seed: Optional[int]) -> MGARCHResult:
    e, mean = _demeaned(job)
    T, k = e.shape
    S = e.T @ e / T
    root, inv_root = _mf.sym_roots(S)
    z = np.ascontiguousarray(e @ inv_root)
    logdet = float(np.linalg.slogdet(root)[1])
    labels = [f"f{i + 1}" for i in range(k)]
    ok, dec = True, 0.0
    if isinstance(rotation, str) and rotation in ("ica", "ml"):
        U = _mf.order_factors(_mf.ica_rotation(z, seed), root)
    else:
        U = _mf.user_rotation(rotation, k)
    vce = job.vce or "oim"
    if isinstance(rotation, str) and rotation == "ml":
        r0 = max(job.p, job.q) if job.presample == "rugarch" else 0
        model = _mf.GoGarchLikelihood(z, logdet, job.p, job.q, r0, U)
        fit = _fit.maximize(model, max_starts=4)
        U_hat, g = model.unpack(fit["theta"])
        # report the angles of the ordered, signed factors
        U = _mf.order_factors(U_hat, root)
        perm = [int(np.argmax(np.abs(U_hat.T @ U[:, i]))) for i in range(k)]
        U = _mf._proper(U)
        theta = np.concatenate([_mf.givens_angles(U), g[perm].ravel()])
        edge = _fit.at_bounds(model, theta)
        cov = _fit.covariance(model, theta, vce, edge)
        ok = _fit.warn_fit("mgarch", model.names, edge, cov)
        dec, vcov, names = cov["decrement"], cov["vcov"], model.names
        ll = float(np.sum(model.terms(theta)))
        f, V = model.factors(theta)
        om, al, be = g[perm, 0], g[perm, 1 : 1 + job.q].T, g[perm, 1 + job.q :].T
        n_par = theta.size
    else:
        f = np.ascontiguousarray(z @ U)
        fits, names, theta, vcov = _component_fits(job, f, labels)
        V = np.column_stack([x.sigma2 for x in fits])
        ll = float(sum(x.log_likelihood for x in fits)) - T * logdet
        om, al, be = _loading_arrays(fits)
        n_par = theta.size + k * (k - 1) // 2
    if not np.all(np.isfinite(V)):  # pragma: no cover - guarded by the fits
        raise NumericalInstability("mgarch: a factor variance is not finite.")
    A = root @ U
    H = np.einsum("ik,tk,jk->tij", A, V, A)
    denom = 1.0 - al.sum(axis=0) - be.sum(axis=0)
    uncond = om / denom if np.min(denom) > 1e-10 else None
    variances = GarchVariances(om, al, be.reshape(job.p, k), f, V)
    forecaster = _fc.FactorForecast(A, variances, al, be.reshape(job.p, k), uncond)
    return _result(
        job,
        names,
        theta,
        vcov,
        ll,
        np.ascontiguousarray(H),
        e,
        n_par + k * (k + 1) // 2 + (k if job.mean else 0),
        vce=vce,
        estimation="two_step",
        method="rotation "
        + (
            "by maximum likelihood"
            if isinstance(rotation, str) and rotation == "ml"
            else "by FastICA" if isinstance(rotation, str) else "given"
        )
        + ", factor GARCH models",
        converged=ok,
        forecaster=forecaster,
        mean=mean,
        extra={
            "loadings": pd.DataFrame(A, index=job.series, columns=labels),
            "rotation": U,
            "factors": pd.DataFrame(f, index=job.index, columns=labels),
            "factor_variances": V,
        },
        diagnostics={"convergence_measure": dec},
    )
