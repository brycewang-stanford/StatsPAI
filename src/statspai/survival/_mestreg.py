"""Parametric survival models with Gaussian random effects (Stata
``mestreg``): normal frailty in the log hazard or log time, random slopes,
and one nested outer level. The quadrature is in :mod:`._mestreg_core`.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._deferred import stats
from ..core._call_record import records_call
from ..core._joint_wald import wald_or_nan
from ..exceptions import (
    AssumptionWarning,
    ColumnNotFound,
    ConvergenceFailure,
    ConvergenceWarning,
    DataInsufficient,
    MethodIncompatibility,
)
from . import _families as fam
from . import _param_common as pc
from ._mestreg_core import FrailtyLikelihood, Nodes
from ._mestreg_result import MEStregResult
from ._validate import check_duration_event

__all__ = ["mestreg", "MEStregResult"]

_DISTS = ("weibull", "exponential", "lognormal", "loglogistic", "gamma", "gompertz")
_COVS = ("unstructured", "diagonal", "identity")
_METHODS = ("mvaghermite", "mcaghermite", "laplace")
_MAX_NODES = 20000


def _unpack_cov(omega: np.ndarray, q: int, cov_type: str) -> np.ndarray:
    """Lower-triangular ``L`` with ``G = L L'`` from its free parameters."""
    L = np.zeros((q, q), dtype=omega.dtype)
    if cov_type == "identity":
        L[np.arange(q), np.arange(q)] = np.exp(omega[0])
    elif cov_type == "diagonal" or q == 1:
        L[np.arange(q), np.arange(q)] = np.exp(omega)
    else:
        L[np.arange(q), np.arange(q)] = np.exp(omega[:q])
        L[np.tril_indices(q, -1)] = omega[q:]
    return L


def _cov_size(q: int, cov_type: str) -> int:
    if cov_type == "identity":
        return 1
    return q if cov_type == "diagonal" or q == 1 else q * (q + 1) // 2


def _as_groups(group: Union[str, Sequence[str], None]) -> List[str]:
    groups = pc.as_list(group)
    if len(groups) not in (1, 2):
        raise MethodIncompatibility(
            "mestreg: group= names one grouping column, or two nested ones "
            f"with the outer level first; got {group!r}.",
            recovery_hint="Use group='hospital' or group=['hospital', 'patient'].",
        )
    return groups


@records_call("mestreg")
@accepts_aliases(robust="vce")
def mestreg(
    formula: Optional[str] = None,
    data: Optional[pd.DataFrame] = None,
    duration: Optional[str] = None,
    event: Optional[str] = None,
    x: Optional[List[str]] = None,
    group: Union[str, Sequence[str], None] = None,
    x_random: Optional[List[str]] = None,
    dist: str = "weibull",
    metric: Optional[str] = None,
    cov_type: str = "unstructured",
    start: Optional[str] = None,
    truncation: str = "marginal",
    intmethod: str = "mvaghermite",
    intpoints: int = 7,
    vce: str = "nonrobust",
    cluster: Optional[str] = None,
    maxiter: int = 100,
    alpha: float = 0.05,
) -> MEStregResult:
    """
    Multilevel parametric survival model with Gaussian random effects.

    Shared lognormal frailty, random slopes and nested random intercepts,
    estimated by maximum likelihood with adaptive Gauss-Hermite quadrature.
    Stata's ``mestreg x1 x2 || group: z, distribution(weibull)``.

    Parameters
    ----------
    formula : str, optional
        ``'time ~ x1 + C(g)'`` with ``event=``, ``'time + event ~ x1'`` or
        ``'Surv(time, event) ~ x1'`` (``'Surv(start, time, event) ~ x1'``
        with delayed entry). The data may also come first.
    data : pd.DataFrame
    duration : str, optional
        Duration column (instead of the formula).
    event : str, optional
        Event indicator, 0/1. Without it every row is an event.
    x : list of str, optional
        Fixed-effect covariates (instead of the formula).
    group : str or list of two str
        Column of the groups that share the random effects, or two nested
        levels, outer first (``['hospital', 'patient']``, Stata ``||
        hospital: || patient:``). The outer level has a random intercept.
    x_random : list of str, optional
        Covariates with a random slope, at the (inner) group level. The
        random intercept is always there.
    dist : {'weibull', 'exponential', 'lognormal', 'loglogistic', \
'gamma', 'gompertz'}
        Distribution of the duration given the random effects. ``'gamma'``
        has mean ``exp(x'b + u)`` and shape ``1 / s^2``, as in Stata.
        ``'gompertz'`` is not offered by Stata's ``mestreg``.
    metric : {'aft', 'ph'}, optional
        ``'ph'`` is the default for the Weibull, exponential and Gompertz,
        so a random intercept is a normal log frailty on the hazard, as in
        Stata; ``'aft'`` (Stata ``time``) is available for the first two
        and the only form of the others.
    cov_type : {'unstructured', 'diagonal', 'identity'}
        Covariance matrix of the random effects of a group. Stata's
        default is ``'diagonal'`` (``covariance(independent)``).
    start : str, optional
        Entry times for delayed entry (``0 <= start < duration``); Stata's
        ``mestreg`` does not allow them.
    truncation : {'marginal', 'conditional'}
        Likelihood of delayed entries. ``'marginal'`` divides the
        likelihood of a group by the probability that its late entrants
        survive to their entry, averaged over the random effects: the
        sample only holds survivors, whose random effects are selected (R
        ``parfm``; also the rule of ``sp.survreg(frailty=, start=)``).
        ``'conditional'`` divides inside the integral, given the random
        effects: for records of one subject split at ``start`` (time-varying
        covariates), or an entry unrelated to them.
    intmethod : {'mvaghermite', 'mcaghermite', 'laplace'}
        Mean-variance adaptive quadrature (Stata's default),
        mode-curvature adaptive quadrature, or the Laplace approximation.
    intpoints : int, default 7
        Quadrature points per random effect. Increase it until the
        estimates do not change.
    vce : str, default 'nonrobust'
        ``'nonrobust'`` (observed information), ``'robust'`` (sandwich
        over the top-level groups) or ``'cluster g'`` with groups nested
        in clusters. ``robust=`` is an alias.
    cluster : str, optional
        Cluster column.
    maxiter : int, default 100
        Maximum number of Newton steps, each with refreshed nodes.
    alpha : float, default 0.05

    Returns
    -------
    MEStregResult
        ``params`` (fixed effects and the ancillary parameter),
        ``variance_components``, ``random_effects``, the likelihood-ratio
        test against the model without random effects in ``model_info``, and
        ``predict()``. The log-likelihood uses the density of ``t``, as
        :func:`sp.survreg` and Stata's ``mestreg``.

    Notes
    -----
    Coefficients are conditional on the random effects. In the
    proportional-hazards metric the marginal hazards are not proportional.
    At each Newton step the quadrature nodes are held fixed while the
    likelihood is differentiated and refreshed afterwards, so at few points
    the estimates are those of Stata's rule, and the choice between
    ``'mvaghermite'`` and ``'mcaghermite'`` matters only by the quadrature
    error. The likelihood-ratio test puts the variance on the boundary: with
    one random effect the p-value is half the chi-squared(1) tail, with
    more it is the conservative chi-squared tail.

    The Laplace estimates agree with Stata's; the standard errors are the
    curvature of the Laplace likelihood itself, from which the ones Stata
    prints can differ by a percent. With two nested levels the rule places
    its points differently from Stata's and the two agree as ``intpoints``
    grows (to 1e-8 at 15).

    .. versionchanged:: 1.62.0
        Estimates and standard errors no longer depend on the units of the
        covariates; the standard errors of a model with random slopes did.

    References
    ----------
    [@crowther2014multilevel], [@liu1994note], [@munda2012parfm]

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(2)
    >>> g = np.repeat(np.arange(50), 6)
    >>> x1 = rng.normal(size=300)
    >>> u = rng.normal(0, 0.8, 50)[g]
    >>> t = (rng.exponential(size=300) / np.exp(-1 + 0.5 * x1 + u)) ** (1 / 1.5)
    >>> df = pd.DataFrame({"t": np.minimum(t, 4), "d": (t < 4) * 1, "x1": x1,
    ...                    "hosp": g})
    >>> fit = sp.mestreg("t ~ x1", data=df, event="d", group="hosp")
    >>> list(fit.params.index)
    ['_cons', 'x1', 'ln_p']
    >>> bool(fit.variance_components.loc["var(_cons[hosp])", "estimate"] > 0.2)
    True
    """
    from ..core._collinear import drop_collinear_names
    from ..core._units import column_scales, unscale_matrix
    from ..core._vcov import ml_vcov
    from ..core._vcov_spec import parse_se_request
    from ..regression._optim_helpers import (
        inverse_information,
        ml_scores_hessian,
        newton_converged,
        require_two_clusters,
        se_from_vcov,
    )

    if isinstance(formula, pd.DataFrame):
        formula, data = (data if isinstance(data, str) else None), formula
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility("mestreg: data must be a DataFrame.")
    rhs: Optional[str] = None
    if formula is not None:
        if x is not None or duration is not None:
            raise MethodIncompatibility(
                "mestreg: pass formula= or duration= / x=, not both."
            )
        lhs, rhs = pc.split_formula(formula, "mestreg")
        if len(lhs) == 3:
            start, duration, event = lhs
        elif len(lhs) == 2:
            duration, event = lhs
        else:
            duration = lhs[0]
        data, x = pc.expand_rhs(rhs, data, "mestreg")
    if duration is None or group is None:
        raise MethodIncompatibility(
            "mestreg: the duration and the grouping column are needed.",
            recovery_hint="Pass formula='time ~ x1', event='d' and group='g'. "
            "Without groups use sp.survreg.",
        )
    groups = _as_groups(group)
    nested = len(groups) == 2
    family = fam.canonical_dist(dist)
    if family not in _DISTS:
        raise MethodIncompatibility(
            f"mestreg: dist={dist!r} is not available; use one of {list(_DISTS)}."
        )
    if metric is None:
        metric = "ph" if family in fam.PH_FAMILIES else "aft"
    if metric not in ("aft", "ph") or family not in (
        fam.PH_FAMILIES if metric == "ph" else fam.AFT_FAMILIES
    ):
        raise MethodIncompatibility(
            f"mestreg: the {family} model has no metric={metric!r} form.",
            recovery_hint="Leave metric unset.",
            diagnostics={"dist": family, "metric": metric},
        )
    if truncation not in ("marginal", "conditional"):
        raise MethodIncompatibility(
            "mestreg: truncation must be 'marginal' or 'conditional', got "
            f"{truncation!r}."
        )
    if cov_type not in _COVS or intmethod not in _METHODS:
        raise MethodIncompatibility(
            f"mestreg: cov_type must be one of {list(_COVS)} and intmethod one "
            f"of {list(_METHODS)}; got {cov_type!r} and {intmethod!r}."
        )
    if int(intpoints) != intpoints or intpoints < 1:
        raise MethodIncompatibility("mestreg: intpoints must be a positive integer.")
    intpoints = int(intpoints)
    x_random = pc.as_list(x_random)
    q = len(x_random) + 1
    size = intpoints ** (q + int(nested))
    if intmethod != "laplace" and size > _MAX_NODES:
        raise MethodIncompatibility(
            f"mestreg: {intpoints} points for {q + int(nested)} random effects "
            f"need {size} nodes per group (limit {_MAX_NODES}).",
            recovery_hint="Use fewer points or intmethod='laplace'.",
        )
    if nested and intmethod != "mvaghermite":
        raise MethodIncompatibility(
            "mestreg: two nested levels are integrated by mean-variance "
            "adaptive quadrature only.",
            recovery_hint="Drop intmethod=.",
        )
    se_req = parse_se_request(
        vce,
        cluster,
        function="mestreg",
        supported=("nonrobust", "robust", "cluster"),
    )
    se_kind, cluster = se_req.kind, se_req.cluster

    # ---- sample ------------------------------------------------------------
    x = pc.as_list(x)
    covariates = list(dict.fromkeys(x + x_random))
    other = [duration] + [c for c in (event, start) if c]
    used = other + groups + ([cluster] if cluster else [])
    missing = [c for c in used if c not in data.columns]
    if missing:
        raise ColumnNotFound.from_missing(
            missing, list(data.columns), context="mestreg"
        )
    pc.numeric_columns(data, covariates, "mestreg")
    df = pc.complete_rows(data, covariates + used, "mestreg")
    pc.require_finite(df, other, function="mestreg")
    t_all = df[duration].to_numpy(dtype=float)
    ev_all = np.ones(len(df)) if event is None else df[event].to_numpy(dtype=float)
    check_duration_event(t_all, ev_all, "mestreg")
    if np.any(t_all <= 0):
        raise DataInsufficient(
            f"mestreg: {int(np.sum(t_all <= 0))} durations are zero.",
            recovery_hint="Drop those rows or shift the time origin.",
        )
    if ev_all.sum() == 0:
        raise DataInsufficient(
            "mestreg: no event is observed, the hazard is not identified.",
            recovery_hint="Check the coding of event= (1 = the event happened).",
        )
    # sort by group; a nested inner label only has to be unique in its outer
    codes = [pd.factorize(df[g], sort=True)[0] for g in groups]
    order = np.lexsort(codes[::-1])
    df = df.iloc[order]
    codes = [c[order] for c in codes]
    change = np.zeros(len(df), dtype=bool)
    change[0] = True
    for c in codes:
        change[1:] |= c[1:] != c[:-1]
    starts = np.flatnonzero(change)
    outer_starts = None
    if nested:
        outer_of = codes[0][starts]
        outer_starts = np.flatnonzero(np.append(True, outer_of[1:] != outer_of[:-1]))
    n_top = len(starts) if outer_starts is None else len(outer_starts)
    if n_top < 2 or len(starts) == len(df):
        raise DataInsufficient(
            f"mestreg: {n_top} top-level group(s) and {len(starts)} groups for "
            f"{len(df)} rows; the variance of the random effects needs several "
            "groups with repeated rows.",
            recovery_hint="Use sp.survreg(frailty=) for one frailty per row.",
            diagnostics={"n_groups": int(len(starts)), "n_rows": int(len(df))},
        )
    x, omitted = drop_collinear_names(df, x, "mestreg") if x else ([], [])
    X = pc.design(df, x)
    # Newton's stopping rule and eigenvalue floor are in coefficient units, so
    # the covariates are brought to a size near 1 and mapped back below.
    s_x = column_scales(X)
    X = X / s_x
    Z = np.column_stack(
        [df[v].to_numpy(dtype=float) for v in x_random] + [np.ones(len(df))]
    )
    # A common variance for all random effects is not closed under rescaling.
    s_z = np.ones(q) if cov_type == "identity" else column_scales(Z)
    Z = Z / s_z
    t = df[duration].to_numpy(dtype=float)
    ev = np.ones(len(df)) if event is None else df[event].to_numpy(dtype=float)
    t0 = None if start is None else df[start].to_numpy(dtype=float)
    if t0 is not None and not np.all((t0 >= 0) & (t0 < t)):
        raise MethodIncompatibility(
            "mestreg: entry times must satisfy 0 <= start < duration.",
            recovery_hint="Drop or fix those rows.",
        )
    clusters = None
    if cluster is not None:
        labels = pd.factorize(df[cluster])[0]
        top = starts if outer_starts is None else starts[outer_starts]
        clusters = labels[top]
        width = np.diff(np.append(top, len(df)))
        if np.any(np.repeat(clusters, width) != labels):
            raise MethodIncompatibility(
                f"mestreg: the groups of {groups[0]!r} are not nested in the "
                f"clusters of {cluster!r}.",
                recovery_hint="Cluster at the top grouping level or above it.",
            )
        require_two_clusters(clusters, "mestreg")

    late = t0 is not None and bool(np.any(t0 > 0))
    outside = late and truncation == "marginal"

    def likelihood(
        times: np.ndarray, events: np.ndarray, entry: Optional[np.ndarray]
    ) -> FrailtyLikelihood:
        return FrailtyLikelihood(
            family,
            metric,
            times,
            events,
            entry,
            Z,
            starts,
            outer_starts,
            intpoints,
            intmethod,
            intpoints,
        )

    engine = likelihood(t, ev, None if outside else t0)
    survivors = None
    if outside and t0 is not None:
        _warn_split_records(t, t0, np.cumsum(change) - 1)
        # survival to entry; a row at risk from 0 on has log S = 0
        survivors = likelihood(np.where(t0 > 0, t0, 1e-300), np.zeros(len(t)), None)
    p, n_anc = X.shape[1], fam.n_ancillary(family)
    n_om = _cov_size(q, cov_type)

    def split(theta: np.ndarray) -> Tuple[Any, ...]:
        anc = tuple(theta[p + j] for j in range(n_anc))
        L = _unpack_cov(theta[p + n_anc : p + n_anc + n_om], q, cov_type)
        sd = np.exp(theta[-1]) if nested else None
        return theta[:p], anc, L, sd

    # ---- model without random effects: start and LR test -----------------
    centre, spread = X.mean(axis=0), X.std(axis=0)
    M = np.eye(p)
    for j in range(1, p):
        M[j, j], M[0, j] = 1.0 / spread[j], -centre[j] / spread[j]

    def pooled(theta: np.ndarray) -> np.ndarray:
        anc = tuple(theta[p + j] for j in range(n_anc))
        eta = X @ (M @ theta[:p])
        rows = engine.rows(eta, anc)
        return rows if survivors is None else rows - survivors.rows(eta, anc)

    first = np.zeros(p + n_anc)
    rate = float(np.log(ev.sum() / t.sum()))
    first[0] = rate if metric == "ph" else -rate
    null, ll_null = pc.quasi_newton(pooled, first)
    null[:p] = M @ null[:p]

    # ---- maximise -----------------------------------------------------------
    parts = [engine] if survivors is None else [engine, survivors]

    def nodes_at(theta: np.ndarray) -> List[Nodes]:
        beta, anc, L, sd = split(theta)
        return [part.adapt(X @ beta, L, anc, sd) for part in parts]

    def fixed(theta: np.ndarray, nodes: List[Nodes]) -> np.ndarray:
        beta, anc, L, sd = split(theta)
        ll = [e.loglik(X @ beta, L, anc, sd, at) for e, at in zip(parts, nodes)]
        return ll[0] if len(ll) == 1 else ll[0] - ll[1]

    scale_u = 1.0
    if metric == "aft" and n_anc:
        scale_u = float(np.exp(null[p]))
    z_rms = np.sqrt(np.mean(Z**2, axis=0))
    omega = np.zeros(n_om)
    free = 1 if cov_type == "identity" else q
    omega[:free] = np.log(0.5 * scale_u / (z_rms if free == q else 1.0))
    theta = np.concatenate([null, omega, [np.log(0.5 * scale_u)] if nested else []])

    def value(th: np.ndarray) -> float:
        try:
            v = float(np.sum(fixed(th, nodes_at(th))))
        except (np.linalg.LinAlgError, FloatingPointError):
            return -float("inf")
        return v if np.isfinite(v) else -float("inf")

    n_sd = list(range(p + n_anc, p + n_anc + free)) + ([len(theta) - 1] * nested)
    ll = value(theta)
    if not np.isfinite(ll):
        raise ConvergenceFailure(
            "mestreg: the likelihood cannot be evaluated at the starting values.",
            recovery_hint="Rescale the time variable or the random-slope "
            "covariates.",
        )
    converged = False
    scores = H = None
    for iteration in range(1, maxiter + 1):
        nodes = nodes_at(theta)
        scores, H = ml_scores_hessian(
            lambda th: fixed(th, nodes), theta, extrapolate=False
        )
        g = scores.sum(axis=0)
        eigval, eigvec = np.linalg.eigh(-H)
        curvature = float(np.max(np.abs(eigval)))
        # Newton; where the likelihood is not concave, curvature by modulus
        safe = np.maximum(np.abs(eigval), 1e-7 * curvature)
        step = eigvec @ ((eigvec.T @ g) / safe)
        big = np.max(np.abs(step[n_sd]))
        if big > 2.0:  # log standard deviations move at most 2 per step
            step = step * (2.0 / big)
        size_step = float(np.max(np.abs(step) / (1.0 + np.abs(theta))))
        if size_step < 1e-8 and eigval.min() > 0:
            theta = theta + step
            converged = True
            break
        for _half in range(30):
            ll_new = value(theta + step)
            # the refreshed nodes move the likelihood by the quadrature error
            if ll_new >= ll - 1e-7 * (1.0 + abs(ll)):
                break
            step = 0.5 * step
        else:
            break
        theta, ll = theta + step, ll_new
        if np.min(theta[n_sd]) < np.log(1e-4 * scale_u):
            break  # a variance has run to zero
    nodes = nodes_at(theta)
    ll = float(np.sum(fixed(theta, nodes)))
    boundary = bool(
        np.min(theta[n_sd]) < np.log(1e-3 * scale_u) or ll <= ll_null + 1e-7
    )
    scores, H = ml_scores_hessian(lambda th: fixed(th, nodes), theta)
    beta, anc, L, sd_outer = split(theta)
    G = L @ L.T
    eb = engine.posterior(X @ beta, L, anc, sd_outer, nodes[0])

    # ---- covariance matrix --------------------------------------------------
    keep = np.ones(len(theta), dtype=bool)
    if boundary:
        for j in n_sd:
            keep[j] = theta[j] >= np.log(1e-3 * scale_u)
        if cov_type == "unstructured" and q > 1 and not keep.all():
            keep[p + n_anc : p + n_anc + n_om] = False
        if ll <= ll_null + 1e-7:
            keep[p + n_anc :] = False
        warnings.warn(
            ConvergenceWarning(
                "mestreg: a variance of the random effects is estimated at its "
                "boundary (zero); it has no standard error.",
                recovery_hint="Drop that random effect, or use sp.survreg for "
                "the model without random effects.",
                diagnostics={"log_sd": theta[n_sd].tolist()},
            ),
            stacklevel=2,
        )
        converged = True
    sub = np.ix_(keep, keep)
    V = np.full((len(theta), len(theta)), np.nan)
    V[sub] = ml_vcov(
        inverse_information(H[sub]),
        scores[:, keep] if se_kind != "nonrobust" else None,
        kind=se_kind,
        clusters=clusters,
    )
    converged = converged and (boundary or newton_converged(scores, H))
    if not converged:
        warnings.warn(
            ConvergenceWarning(
                "mestreg: Newton's method did not reach a maximum "
                f"(largest score {np.max(np.abs(scores.sum(axis=0))):.3g}); the "
                "estimates and standard errors are not those of a maximum.",
                recovery_hint="Use more quadrature points, a simpler "
                "cov_type, or fewer random slopes.",
            ),
            stacklevel=2,
        )

    D = np.ones(len(theta))
    D[:p] = 1.0 / s_x
    D[p + n_anc + q : p + n_anc + n_om] = 1.0 / s_z[np.tril_indices(q, -1)[0]]
    theta, V, X, beta = D * theta, unscale_matrix(V, D), X * s_x, beta / s_x
    if cov_type != "identity":
        theta[p + n_anc : p + n_anc + q] -= np.log(s_z)
    G = G / np.outer(s_z, s_z)
    eb = [eb[0] / s_z, eb[1] / s_z, *eb[2:]]

    names = [pc.INTERCEPT] + x + list(fam.ancillary_names(family, metric))
    k_fix = p + n_anc
    table, V_full = _variance_table(
        theta, V, k_fix, n_om, q, cov_type, x_random, groups, nested, alpha, names
    )
    se = se_from_vcov(V[:k_fix, :k_fix])
    free_params = int(keep.sum())
    lr = max(0.0, 2.0 * (ll - ll_null))
    lr_df = n_om + int(nested)
    lr_p = (0.5 if lr_df == 1 else 1.0) * float(stats.chi2.sf(lr, lr_df))
    wald = float("nan")
    if p > 1:
        b1 = theta[1:p]
        wald = wald_or_nan(b1, V[1:p, 1:p])  # blank in Stata's header too
    info: Dict[str, Any] = {
        "model_type": f"Mixed-effects {family} survival regression",
        "method": (
            "Proportional hazards" if metric == "ph" else "Accelerated failure time"
        )
        + f" - ML, {intmethod}"
        + ("" if intmethod == "laplace" else f" ({intpoints} points)"),
        "distribution": family,
        "metric": metric,
        "frailty": "lognormal" if metric == "ph" else "normal (log time)",
        "group": groups if nested else groups[0],
        "cov_type": cov_type,
        "intmethod": intmethod,
        "intpoints": 1 if intmethod == "laplace" else intpoints,
        "vce": se_kind,
        "robust": se_kind if se_kind != "cluster" else f"cluster({cluster})",
        "cluster": cluster,
        "alpha": alpha,
        "ll": ll,
        "ll_no_random_effects": ll_null,
        "lr_chi2": lr,
        "lr_df": lr_df,
        "lr_pvalue": 1.0 if lr == 0 else lr_p,
        "lr_rule": "chibar2(01)" if lr_df == 1 else "conservative",
        "wald_chi2": wald,
        "wald_df": p - 1,
        "wald_pvalue": float(stats.chi2.sf(wald, p - 1)) if p > 1 else float("nan"),
        "converged": converged,
        "boundary": boundary,
        "iterations": iteration,
        "n_groups": int(len(starts)),
        "n_groups_outer": None if outer_starts is None else int(len(outer_starts)),
        "omitted": omitted,
        "delayed_entry": late,
        "truncation": truncation if late else None,
    }
    result = MEStregResult(
        params=pd.Series(theta[:k_fix], index=names, name="coef"),
        std_errors=pd.Series(se, index=names, name="se"),
        model_info=info,
        data_info={
            "nobs": len(df),
            "n_events": int(ev.sum()),
            "dependent_var": duration,
            "event_var": event,
            "df_resid": np.inf,
            "var_cov": V[:k_fix, :k_fix],
            "n_params": free_params,
            "factor_levels": pc.factor_levels(x, df),
        },
        diagnostics={
            "Log-likelihood": ll,
            "AIC": -2 * ll + 2 * free_params,
            "BIC": -2 * ll + np.log(len(df)) * free_params,
            "Groups": int(len(starts)),
            "Events": int(ev.sum()),
        },
    )
    result.variance_components = table
    result.vcov_full = V_full
    re_names = x_random + [pc.INTERCEPT]
    index: Any = (
        pd.Index(df[groups[0]].to_numpy()[starts], name=groups[0])
        if not nested
        else pd.MultiIndex.from_frame(df[groups].iloc[starts])
    )
    result.random_effects = pd.DataFrame(
        np.column_stack([eb[0], eb[1]]),
        index=index,
        columns=re_names + [f"sd({v})" for v in re_names],
    )
    outer_means = None
    if nested and outer_starts is not None:
        outer_means = pd.Series(
            eb[2],
            index=pd.Index(
                df[groups[0]].to_numpy()[starts[outer_starts]], name=groups[0]
            ),
        )
        info["random_effects_outer"] = outer_means.to_frame("_cons").assign(
            **{"sd(_cons)": eb[3]}
        )
    back = np.argsort(order, kind="stable")
    result._state = {
        "family": family,
        "metric": metric,
        "beta": beta,
        "anc": anc,
        "G": G,
        "var_outer": 0.0 if sd_outer is None else float(sd_outer) ** 2,
        "x": x,
        "x_random": x_random,
        "groups": groups,
        "rhs": rhs,
        "levels": pc.factor_levels(x, df),
        "re_columns": re_names,
        "outer_means": outer_means,
        "X": X[back],
        "frame": df.iloc[back][list(dict.fromkeys(x_random + groups))],
    }
    return result


def _warn_split_records(t: np.ndarray, t0: np.ndarray, group: np.ndarray) -> None:
    """Entries at the end time of another row of the group look like the
    split records of one subject."""
    ends = set(zip(group.tolist(), t.tolist()))
    entered = t0 > 0
    hits = sum(k in ends for k in zip(group[entered].tolist(), t0[entered].tolist()))
    if hits > 0.5 * int(entered.sum()):
        warnings.warn(
            AssumptionWarning(
                f"mestreg: {hits} of {int(entered.sum())} entry times are the end "
                "time of another row of the same group, as when a subject is "
                "split into several records. truncation='marginal' treats every "
                "row as a subject selected by its survival.",
                recovery_hint="Use truncation='conditional' for split records.",
                diagnostics={"n_matching": int(hits)},
            ),
            stacklevel=3,
        )


def _variance_table(
    theta: np.ndarray,
    V: np.ndarray,
    k_fix: int,
    n_om: int,
    q: int,
    cov_type: str,
    x_random: List[str],
    groups: List[str],
    nested: bool,
    alpha: float,
    names: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Variances and covariances with delta-method standard errors and the
    covariance matrix of (fixed effects, ancillary, variances). Intervals
    of variances are computed on the log scale, as Stata does."""
    inner = groups[-1]
    if nested:
        inner = f"{groups[0]}>{groups[1]}"
    labels = x_random + [pc.INTERCEPT]

    def components(th: np.ndarray) -> np.ndarray:
        L = _unpack_cov(th[k_fix : k_fix + n_om], q, cov_type)
        G = L @ L.T
        if cov_type == "identity":
            out = [G[0, 0]]
        elif cov_type == "diagonal" or q == 1:
            out = [G[j, j] for j in range(q)]
        else:
            out = [G[j, j] for j in range(q)]
            out += [G[i, j] for i in range(q) for j in range(i)]
        if nested:
            out = [np.exp(2.0 * th[-1])] + out
        return np.asarray(out)

    if cov_type == "identity" and q > 1:
        rows = [f"var({' '.join(labels)}[{inner}])"]
    else:
        rows = [f"var({v}[{inner}])" for v in labels]
        if cov_type == "unstructured" and q > 1:
            rows += [
                f"cov({labels[j]}[{inner}],{labels[i]}[{inner}])"
                for i in range(q)
                for j in range(i)
            ]
    if nested:
        rows = [f"var(_cons[{groups[0]}])"] + rows
    est = components(theta)
    J = np.zeros((k_fix + len(est), len(theta)))
    J[:k_fix, :k_fix] = np.eye(k_fix)
    for j in range(k_fix, len(theta)):
        tc = theta.astype(complex)
        tc[j] += 1e-30j
        J[k_fix:, j] = np.imag(components(tc)) / 1e-30
    lost = ~np.isfinite(np.diag(V))
    full = J @ np.where(np.isfinite(V), V, 0.0) @ J.T
    if lost.any():
        hit = np.any(np.abs(J[:, lost]) > 0, axis=1)
        full[hit, :] = np.nan
        full[:, hit] = np.nan
    with np.errstate(invalid="ignore"):
        se = np.sqrt(np.diag(full)[k_fix:])
    z = float(stats.norm.ppf(1 - alpha / 2))
    var = np.array([r.startswith("var") for r in rows])
    with np.errstate(all="ignore"):
        half = np.where(var, z * se / est, z * se)
        lower = np.where(var, est * np.exp(-half), est - half)
        upper = np.where(var, est * np.exp(half), est + half)
    table = pd.DataFrame(
        {"estimate": est, "se": se, "lower": lower, "upper": upper}, index=rows
    )
    labels_all = names + rows
    return table, pd.DataFrame(full, index=labels_all, columns=labels_all)
