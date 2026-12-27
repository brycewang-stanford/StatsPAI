"""
GLMMs with several random-effects terms: nested levels or crossed factors.

``sp.meglm(..., group=["cluster", "mom"])`` is Stata ``melogit y x ||
cluster: || mom:`` and lme4 ``glmer(y ~ x + (1 | cluster/mom))``;
``crossed=True`` makes every column of ``group`` a factor of its own (Stata
``|| _all: R.a || b:``, lme4 ``(1 | a) + (1 | b)``).

Nested models are integrated by the joint Laplace approximation
(``nAGQ=1``) or by nested adaptive Gauss-Hermite quadrature
(:mod:`._glmm_tree`); crossed factors by the joint Laplace approximation
(:class:`._glmm_problem.SparseLaplace`), as in Stata and lme4, where
quadrature over crossed factors is not feasible either.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ..exceptions import ConvergenceWarning, DataInsufficient, MethodIncompatibility
from ._core import _initial_theta, _n_cov_params, _unpack_G
from ._glmm_problem import FamilyKernel, SparseLaplace, TreeLikelihood
from ._glmm_robust import cluster_scores, robust_covariance, unit_clusters
from ._lmm_spec import per_level
from ._ranef_system import RanefTerm, build_system

__all__ = ["meglm_multilevel", "MarginalModel", "MAX_NODES"]

#: largest number of quadrature nodes per observation
MAX_NODES = 20000


#: trailing parameters -> (labels, values) to report with the variances
TailNatural = Callable[[np.ndarray], Tuple[List[str], List[float]]]


@dataclass
class MarginalModel:
    """Marginal likelihood of one specification as a function of ``theta``.

    ``theta = (beta, covariance parameters by level, dispersion)``; rows of
    ``X`` / ``kernel data`` are in the evaluator's order.
    """

    lik: Any
    X: np.ndarray
    off: np.ndarray
    qs: List[int]
    cov_types: List[str]
    make_kernel: Callable[[np.ndarray], Any]  # trailing parameters -> Kernel
    n_extra: int
    extra_scale: Optional[np.ndarray] = None  # relative steps of the trailing ones

    @property
    def p(self) -> int:
        return int(self.X.shape[1])

    @property
    def n_cov(self) -> int:
        return sum(_n_cov_params(q, ct) for q, ct in zip(self.qs, self.cov_types))

    def unpack(
        self, theta: np.ndarray
    ) -> Tuple[np.ndarray, List[np.ndarray], np.ndarray]:
        k = self.p
        Gs = []
        for q, ct in zip(self.qs, self.cov_types):
            nc = _n_cov_params(q, ct)
            Gs.append(_unpack_G(theta[k : k + nc], q, ct))
            k += nc
        return theta[: self.p], Gs, theta[k:]

    def unit_loglik(self, theta: np.ndarray) -> Optional[np.ndarray]:
        beta, Gs, extra = self.unpack(theta)
        out = self.lik.unit_loglik(
            self.X @ beta + self.off, Gs, self.make_kernel(extra)
        )
        return None if out is None else np.asarray(out)

    def objective(self, theta: np.ndarray) -> float:
        ll = self.unit_loglik(theta)
        return 1e12 if ll is None else -float(np.sum(ll))

    def steps(self, base: float) -> np.ndarray:
        """Difference steps that move the linear predictor equally."""
        from ._glmm_grad import parameter_steps

        out = parameter_steps(self.X, self.n_cov + self.n_extra, base)
        if self.extra_scale is not None:
            out[self.p + self.n_cov :] *= self.extra_scale
        return out

    def maximise(
        self, theta0: np.ndarray, maxiter: int, tol: float, polish: bool = True
    ) -> Tuple[np.ndarray, bool]:
        """Quasi-Newton then Newton on coefficients in comparable units
        (``polish=False``: the first stage only, for starting values)."""
        scale = 1e-4 / self.steps(1e-4)

        def scaled(z: np.ndarray) -> float:
            return self.objective(z / scale)

        res = minimize(
            scaled,
            theta0 * scale,
            method="L-BFGS-B",
            options={"maxiter": maxiter, "ftol": tol, "gtol": tol},
        )
        if not polish:
            return np.asarray(res.x / scale), bool(res.success)
        z, polished = _chord_polish(scaled, res.x)
        return np.asarray(z / scale), bool(res.success) or polished

    def restart_zero_variances(self, theta: np.ndarray) -> Optional[np.ndarray]:
        """``theta`` with every near-zero variance set to a moderate value;
        ``None`` when there is none."""
        start, k = theta.copy(), self.p
        tiny = False
        for q, ct, G in zip(self.qs, self.cov_types, self.unpack(theta)[1]):
            nc = _n_cov_params(q, ct)
            if float(np.min(np.diag(G))) < 1e-3:
                start[k : k + nc] = _initial_theta(q, ct, s2_init=0.1)
                tiny = True
            k += nc
        return start if tiny else None

    def escape_zero_variances(
        self, theta: np.ndarray, maxiter: int, tol: float
    ) -> Optional[Tuple[np.ndarray, bool]]:
        """Second start for levels whose variance the search drove to zero.

        The likelihood is flat in the log of a variance near zero, so a
        search that steps there stops; when the maximum is at a small
        positive variance a start at a moderate one finds it.  ``None``
        when there is nothing to try or nothing better.
        """
        start = self.restart_zero_variances(theta)
        if start is None:
            return None
        again, ok = self.maximise(start, maxiter, tol)
        gain = self.objective(theta) - self.objective(again)
        return (again, ok) if gain > 1e-8 else None

    def information_inverse(self, theta: np.ndarray) -> Optional[np.ndarray]:
        from .glmm import _numerical_oim_cov

        scale = 1e-4 / self.steps(1e-4)
        cov = _numerical_oim_cov(lambda z: self.objective(z / scale), theta * scale)
        return None if cov is None else np.asarray(cov / np.outer(scale, scale))


def _chord_polish(
    f: Callable[[np.ndarray], float], z: np.ndarray, max_steps: int = 25
) -> Tuple[np.ndarray, bool]:
    """Newton steps that reuse the Hessian while they keep contracting.

    Each likelihood is a nested quadrature, and a numerical Hessian costs
    ``2 k**2`` of them against ``2 k`` for the gradient.  ``False`` when a
    Hessian is not positive definite (``z`` is then the last good point).
    """
    from .glmm import _numerical_gradient, _numerical_hessian

    def gradient(at: np.ndarray) -> np.ndarray:
        # rounding / step, against a curvature that is small for a variance
        # near zero: a wide step, with its truncation error extrapolated away
        return (
            np.asarray(
                4.0 * _numerical_gradient(f, at, step=1e-3)
                - _numerical_gradient(f, at, step=2e-3)
            )
            / 3.0
        )

    z = np.asarray(z, dtype=float).copy()
    f0, last, H = float(f(z)), np.inf, None
    for _ in range(max_steps):
        if H is None:
            H = _numerical_hessian(f, z)
            try:
                np.linalg.cholesky(H)
            except np.linalg.LinAlgError:
                return z, False
            last = np.inf
        step = np.linalg.solve(H, gradient(z))
        t, f1 = 1.0, float(f(z - step))
        slack = 1e-12 * max(abs(f0), 1.0)
        while not f1 <= f0 + slack and t > 1e-8:
            t *= 0.5
            f1 = float(f(z - t * step))
        if not f1 <= f0 + slack:
            return z, True  # the noise floor of the numerical derivatives
        size = float(np.max(np.abs(t * step)))
        z, f0 = z - t * step, f1
        if size < 1e-9:
            return z, True
        if size > 0.2 * last or t < 1.0:
            H = None
        last = size
    return z, True


def _vc_natural(
    theta_vc: np.ndarray,
    levels: Sequence[str],
    names: Mapping[str, List[str]],
    cov_types: Mapping[str, str],
    tail_natural: "TailNatural",
) -> Tuple[List[str], np.ndarray]:
    """Variance components of every level, labelled ``var(x|level)``."""
    labels: List[str] = []
    values: List[float] = []
    k = 0
    for lev in levels:
        nm = names[lev]
        q = len(nm)
        nc = _n_cov_params(q, cov_types[lev])
        G = _unpack_G(theta_vc[k : k + nc], q, cov_types[lev])
        k += nc
        for i in range(q):
            labels.append(f"var({nm[i]}|{lev})")
            values.append(float(G[i, i]))
        if cov_types[lev] == "unstructured" and q >= 2:
            for i in range(q):
                for j in range(i):
                    den = np.sqrt(G[i, i] * G[j, j])
                    labels.append(f"cov({nm[j]},{nm[i]}|{lev})")
                    values.append(float(G[i, j]))
                    labels.append(f"corr({nm[j]},{nm[i]}|{lev})")
                    values.append(float(G[i, j] / den) if den > 0 else np.nan)
    more_labels, more = tail_natural(theta_vc[k:])
    labels.extend(more_labels)
    values.extend(more)
    return labels, np.asarray(values, dtype=float)


def _delta_se(
    fn: Callable[[np.ndarray], np.ndarray], theta: np.ndarray, cov: np.ndarray
) -> np.ndarray:
    """Delta-method standard errors of ``fn(theta)``."""
    cols = []
    for k in range(theta.size):
        h = 1e-5 * max(1.0, abs(theta[k]))
        e = np.zeros(theta.size)
        e[k] = h
        cols.append((fn(theta + e) - fn(theta - e)) / (2.0 * h))
    J = np.column_stack(cols)
    var = np.einsum("ij,jk,ik->i", J, cov, J)
    return np.asarray(np.sqrt(np.clip(var, 0.0, None)))


def _random_spec(
    levels: List[str],
    x_random: Union[Sequence[str], Mapping[str, Sequence[str]], None],
    cov_type: Union[str, Mapping[str, str]],
    noconstant: Union[bool, Sequence[str]] = False,
    func: str = "meglm",
) -> Tuple[Dict[str, List[str]], Dict[str, str]]:
    """Effect names and covariance type of every level."""
    if isinstance(x_random, Mapping):
        slopes = per_level(x_random, levels, [], "x_random", f"{func}()")
    else:
        slopes = {lev: [] for lev in levels}
        slopes[levels[-1]] = list(x_random or [])
    covs = per_level(cov_type, levels, "unstructured", "cov_type", f"{func}()")
    bad = {k: v for k, v in covs.items() if v not in _COV_TYPES}
    if bad:
        raise MethodIncompatibility(
            f"{func}(): cov_type must be one of {list(_COV_TYPES)}, got {bad}.",
            recovery_hint="Pass one string, or a dict level -> structure.",
        )
    if isinstance(noconstant, bool):
        drop = {levels[-1]} if noconstant else set()
    else:
        drop = {noconstant} if isinstance(noconstant, str) else set(noconstant)
    names = {
        lev: ([] if lev in drop else ["_cons"]) + list(slopes[lev]) for lev in levels
    }
    empty = sorted((drop - set(levels)) | {lev for lev in levels if not names[lev]})
    if empty:
        raise MethodIncompatibility(
            f"{func}(): noconstant={noconstant!r} leaves no random effect at, or "
            f"does not name, the level(s) {empty}.",
            recovery_hint="Name grouping levels that have random slopes.",
            diagnostics={"group": levels},
        )
    return names, covs


def random_designs(
    df: pd.DataFrame, levels: Sequence[str], names: Mapping[str, List[str]]
) -> List[np.ndarray]:
    """Random-effect design of every level (``_cons`` is the intercept)."""
    return [
        df[["__intercept__" if c == "_cons" else c for c in names[lev]]].to_numpy(
            dtype=float
        )
        for lev in levels
    ]


_COV_TYPES = ("unstructured", "diagonal", "identity")


def meglm_multilevel(
    data: pd.DataFrame,
    y: str,
    x_fixed: List[str],
    levels: List[str],
    fam: Any,
    fam_key: str,
    x_random: Union[Sequence[str], Mapping[str, Sequence[str]], None],
    cov_type: Union[str, Mapping[str, str]],
    trials: Optional[str],
    offset: Optional[str],
    maxiter: int,
    tol: float,
    alpha: float,
    nAGQ: int = 1,
    crossed: bool = False,
    vce: str = "oim",
    cluster: Optional[str] = None,
    noconstant: Union[bool, Sequence[str]] = False,
) -> Any:
    """``meglm`` with nested (outermost first) or crossed ``levels``.

    A random intercept enters at every level; a list ``x_random`` adds its
    slopes at the last level, a dict at the levels it names.
    """
    from ._core import _independent_regressors, _prepare_frame
    from .glmm import MEGLMResult, _check_outcome, _irls_init

    if len(set(levels)) != len(levels):
        raise MethodIncompatibility(
            f"meglm(): repeated grouping level in group={levels}.",
            diagnostics={"group": levels},
        )
    names, covs = _random_spec(levels, x_random, cov_type, noconstant)
    check_node_count(nAGQ, names, "meglm")
    slope_cols = sorted({c for v in names.values() for c in v if c != "_cons"})
    extra = [c for c in (trials, offset) if c]
    groups = levels + ([cluster] if cluster and cluster not in levels else [])
    df = _prepare_frame(data, y, x_fixed + extra, groups, slope_cols)
    if len(df) == 0:
        raise DataInsufficient(
            "meglm(): no rows remain after dropping missing values.",
            recovery_hint="Check the outcome, regressors and group columns.",
            diagnostics={"group": levels},
        )
    x_fixed = _independent_regressors(df, x_fixed, "meglm")
    Zs = random_designs(df, levels, names)
    lik: Any
    if crossed:
        lik = SparseLaplace(df, levels, Zs)
    else:
        lik = TreeLikelihood(df, levels, Zs, 1)
    df = df.iloc[lik.order]
    X = df[["__intercept__"] + x_fixed].to_numpy(dtype=float)
    yv = df[y].to_numpy(dtype=float)
    w = df[trials].to_numpy(dtype=float) if trials else np.ones(len(df))
    off = df[offset].to_numpy(dtype=float) if offset else np.zeros(len(df))
    _check_outcome(fam_key, y, yv, w, trials)

    def make_kernel(tail: np.ndarray) -> FamilyKernel:
        disp = fam.parse_dispersion(tail) if fam.n_disp_params else None
        return FamilyKernel(fam, yv, w, disp)

    model = MarginalModel(
        lik=lik,
        X=X,
        off=off,
        qs=[len(names[lev]) for lev in levels],
        cov_types=[covs[lev] for lev in levels],
        make_kernel=make_kernel,
        n_extra=fam.n_disp_params,
    )
    beta0 = _irls_init(X, yv, w, off, fam)
    disp0 = fam.initial_dispersion()
    if fam_key == "gaussian":
        r0 = yv - (X @ beta0 + off)
        disp0 = np.array([np.log(max(float(np.var(r0)), 1e-6))])
    fixed_names = ["_cons"] + x_fixed
    layout = Layout(levels, names, covs, crossed, fixed_names)
    theta = np.concatenate([beta0, initial_covariances(layout), disp0])

    def tail_natural(tail: np.ndarray) -> Tuple[List[str], List[float]]:
        if not fam.n_disp_params:
            return [], []
        label = {"gaussian": "var(Residual)", "gamma": "dispersion(phi)"}.get(
            fam_key, "dispersion(alpha)"
        )
        return [label], [float(fam.parse_dispersion(tail))]

    fit = fit_marginal(
        model,
        theta,
        df,
        layout,
        nAGQ,
        maxiter,
        tol,
        vce,
        cluster,
        tail_natural,
        "meglm",
    )
    extra_pars = model.unpack(fit.theta)[2]
    return MEGLMResult(
        family=fam_key,
        link=fam.link,
        _x_fixed=x_fixed,
        _y_name=y,
        _cov_type=cov_type if isinstance(cov_type, str) else str(dict(covs)),
        _alpha=alpha,
        _offset_name=offset,
        _dispersion=(fam.parse_dispersion(extra_pars) if fam.n_disp_params else None),
        **fit.fields,
    )


@dataclass
class Layout:
    """Names behind the parameter vector and the random-effects terms."""

    levels: List[str]
    names: Mapping[str, List[str]]  # effects per level, "_cons" first
    covs: Mapping[str, str]
    crossed: bool
    fixed_names: List[str]


@dataclass
class MarginalFit:
    """Maximiser, covariance of all parameters, and result fields."""

    theta: np.ndarray
    cov_full: Optional[np.ndarray]
    fields: Dict[str, Any]


def initial_covariances(layout: Layout) -> np.ndarray:
    return np.concatenate(
        [
            _initial_theta(len(layout.names[lev]), layout.covs[lev], s2_init=0.3)
            for lev in layout.levels
        ]
    )


def check_node_count(nAGQ: int, names: Mapping[str, List[str]], func: str) -> None:
    """Refuse rules with more than :data:`MAX_NODES` nodes per row."""
    q = sum(len(v) for v in names.values())
    if nAGQ > 1 and nAGQ**q > MAX_NODES:
        raise MethodIncompatibility(
            f"{func}(): nAGQ={nAGQ} over {q} random effects per observation "
            f"needs {nAGQ**q} quadrature nodes (limit {MAX_NODES}).",
            recovery_hint="Use fewer points, or nAGQ=1 (Laplace).",
            diagnostics={"nAGQ": nAGQ},
        )


def _robust_step(
    model: MarginalModel,
    theta: np.ndarray,
    cov: Optional[np.ndarray],
    df: pd.DataFrame,
    layout: Layout,
    vce: str,
    cluster: Optional[str],
    func: str,
) -> Tuple[Optional[np.ndarray], str, int]:
    """Sandwich covariance, the cluster column and the number of clusters."""
    name = str(cluster) if vce == "cluster" else layout.levels[0]
    codes, c = unit_clusters(model.lik.unit_of_row, df[name], name, func)
    if cov is None:
        return None, name, c
    S = cluster_scores(model.unit_loglik, theta, model.steps(1e-3), codes, c)
    return robust_covariance(cov, S, func), name, c


def fit_marginal(
    model: MarginalModel,
    theta: np.ndarray,
    df: pd.DataFrame,
    layout: Layout,
    nAGQ: int,
    maxiter: int,
    tol: float,
    vce: str,
    cluster: Optional[str],
    tail_natural: TailNatural,
    func: str,
) -> MarginalFit:
    """Maximise (Laplace first, then quadrature) and collect the results.

    ``df`` holds the estimation rows in the evaluator's order.
    """
    lik = model.lik
    theta, converged = model.maximise(theta, maxiter, tol, polish=nAGQ == 1)
    if nAGQ > 1:
        from ._glmm_problem import quadrature_rule

        lik.nodes, lik.log_weights = quadrature_rule(nAGQ)
        start = model.restart_zero_variances(theta)
        theta, converged = model.maximise(
            theta if start is None else start, maxiter, min(tol, 1e-10)
        )
    better = model.escape_zero_variances(theta, maxiter, min(tol, 1e-10))
    if better is not None:
        theta, converged = better
    cov_full = model.information_inverse(theta)
    if cov_full is None:
        warnings.warn(
            f"{func}(): the observed information is not positive definite at the "
            "optimum (a variance component at the boundary?); standard errors "
            "are not reported.",
            RuntimeWarning,
            stacklevel=4,
        )
    vce_method = vce if cov_full is not None else "unavailable"
    cluster_name: Optional[str] = None
    n_clusters: Optional[int] = None
    if vce != "oim":
        cov_full, cluster_name, n_clusters = _robust_step(
            model, theta, cov_full, df, layout, vce, cluster, func
        )

    ll = -model.objective(theta)
    beta, Gs, tail = model.unpack(theta)
    inner_ok = bool(lik.converged)
    if not converged or not inner_ok:
        warnings.warn(
            f"{func}(): the optimiser did not certify convergence"
            + ("." if inner_ok else " (a search for conditional modes failed)."),
            ConvergenceWarning,
            stacklevel=4,
        )
    p, levels, names = model.p, layout.levels, layout.names

    def natural(tv: np.ndarray) -> np.ndarray:
        return _vc_natural(tv, levels, names, layout.covs, tail_natural)[1]

    labels, vals = _vc_natural(theta[p:], levels, names, layout.covs, tail_natural)
    vc_se: Dict[str, float] = {}
    cov_beta: np.ndarray = np.full((p, p), np.nan)
    if cov_full is not None:
        cov_beta = cov_full[:p, :p]
        se_vc = _delta_se(natural, theta[p:], cov_full[p:, p:])
        vc_se = dict(zip(labels, (float(v) for v in se_vc)))

    # conditional modes and the system behind predictions ---------------------
    terms: List[RanefTerm] = []
    for i, lev in enumerate(levels):
        terms.append(
            RanefTerm(
                level=lev,
                key_cols=[lev] if layout.crossed else levels[: i + 1],
                names=names[lev],
                labels=lik.labels[i],
                G=Gs[i],
                b=lik.modes()[i],
            )
        )
    eta = model.X @ beta + model.off
    for t in terms:
        eta = eta + np.einsum("nq,nq->n", t.z(df), t.b[t.codes(df)])
    system = build_system(
        df, terms, model.X, model.make_kernel(tail).curv_score(eta)[0]
    )
    blups: Dict[Any, np.ndarray] = {}
    rows, idx = [], []
    for t in terms:
        for lab, b in zip(t.labels, t.b):
            blups[(t.level, lab)] = b.copy()
            rows.append(dict(zip(t.names, b)))
            idx.append((t.level, lab))
    # Group keys mix scalars (outer level) and tuples (inner levels), so
    # the index holds ``(level, key)`` pairs rather than a MultiIndex.
    index = pd.Index(idx, tupleize_cols=False, name="level, group")
    cols = list(dict.fromkeys(n for lev in levels for n in names[lev]))
    se = np.sqrt(np.clip(np.diag(cov_beta), 0.0, None))
    last = levels[-1]
    fields = dict(
        fixed_effects=pd.Series(beta, index=layout.fixed_names, dtype=float),
        random_effects=pd.DataFrame(rows, columns=cols, index=index),
        variance_components=dict(zip(labels, (float(v) for v in vals))),
        blups=blups,
        n_obs=len(df),
        n_groups=len(terms[-1].labels),
        log_likelihood=float(ll),
        _se_fixed=pd.Series(se, index=layout.fixed_names, dtype=float),
        _cov_fixed=cov_beta,
        _cov_fixed_conditional=system.cov_beta,
        _cov_full=cov_full,
        variance_components_se=vc_se,
        _vce_method=vce_method,
        _vce=vce,
        _cluster=cluster_name,
        _n_clusters=n_clusters,
        _G=Gs[-1],
        _x_random=[c for c in names[last] if c != "_cons"],
        _group_col=last,
        _fixed_names=layout.fixed_names,
        _random_names=list(names[last]),
        _converged=bool(converged and inner_ok),
        _method="laplace" if nAGQ == 1 else f"AGHQ(nAGQ={nAGQ})",
        _n_cov_params=model.n_cov,
        _nested_groups={t.level: len(t.labels) for t in terms},
        _crossed=layout.crossed,
        _system=system,
    )
    return MarginalFit(theta, cov_full, fields)
