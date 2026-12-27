"""Generalized structural equation models (Stata ``gsem``)."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._input_validation import drops_zero_weights, require_choice
from ..core._call_record import records_call
from ..exceptions import ColumnNotFound, DataInsufficient, MethodIncompatibility
from ._erm_build import _covariance, _design, _vce, _words
from ._gsem_build import FAMILIES, Layout, Response, make_response
from ._gsem_parse import GsemSpec, parse_gsem
from ._gsem_predict import GsemPredictor
from ._latent_ml import LatentModel, check_points, jacobian, maximise_latent
from ._latent_result import LatentResult, warn_boundary
from ._ml_engine import information_inverse
from ._optim_helpers import se_from_vcov


@records_call("gsem")
@drops_zero_weights("gsem", recorded=False)
def gsem(
    model: Union[str, Sequence[str]],
    data: pd.DataFrame,
    *,
    family: Union[str, Mapping[str, str]] = "gaussian",
    latent: Optional[Union[str, Sequence[str]]] = None,
    group: Optional[str] = None,
    dispersion: str = "mean",
    ll: Optional[float] = None,
    ul: Optional[float] = None,
    intpoints: int = 7,
    vce: Optional[str] = None,
    cluster: Optional[str] = None,
    weights: Optional[str] = None,
    weights_as: Optional[str] = None,
    maxiter: int = 300,
    tol: float = 1e-8,
    alpha: float = 0.05,
) -> LatentResult:
    """
    Generalized structural equation model with Gaussian latent variables
    (Stata ``gsem``).

    Several responses, each with its own family and link, linked by latent
    variables they share: a Poisson or logit model with unobserved
    heterogeneity, an endogenous regressor in a nonlinear outcome equation, a
    factor measured by binary, ordinal and count items, or random intercepts
    common to several outcomes. The latent variables are integrated out by
    adaptive quadrature and all parameters estimated by maximum likelihood.

    Parameters
    ----------
    model : str or list of str
        One statement per line (or list element, or separated by ``;``):

        * ``"y ~ x1 + C(g) + L"``: a response on observed covariates (any
          formula terms) and latent variables. ``"y1 + y2 ~ x"`` gives two
          responses the same right-hand side.
        * ``"L =~ y1 + y2 + y3"``: the latent variable ``L`` measured by
          three responses; same as adding ``L`` to each equation.
        * ``"L ~ x + K"``: an equation for a latent variable.
        * ``"L ~~ 1*L"`` fixes a variance, ``"L ~~ 0*K"`` a covariance at
          zero, ``"y ~~ a*y"`` labels an error variance.
        * ``"2*L"`` fixes a coefficient, ``"a*x"`` labels it; parameters with
          the same label are equal.

        An observed response may be a covariate of another equation (a
        recursive system).
    data : pd.DataFrame
        Each response uses the rows where it and its covariates are observed.
    family : str or dict, default "gaussian"
        Density of every response, or a dict by response: ``"gaussian"``,
        ``"logit"``, ``"probit"``, ``"cloglog"``, ``"poisson"``, ``"nbreg"``,
        ``"gamma"`` (log link), ``"tobit"``, ``"ologit"``, ``"oprobit"``,
        ``"mlogit"``.
    latent : str or list of str, optional
        Names of the latent variables. Those defined by ``=~`` need not be
        listed.
    group : str, optional
        Column whose values share one draw of the latent variables (Stata
        ``L[group]``): random intercepts. Omitted, every row has its own.
    dispersion : {"mean", "constant"}, default "mean"
        Negative binomial variance for ``"nbreg"`` responses: NB2 or NB1.
    ll, ul : float, optional
        Censoring limits of ``"tobit"`` responses.
    intpoints : int, default 7
        Points per latent dimension of the mean-variance adaptive
        Gauss-Hermite quadrature. Refit with more to check the estimates.
    vce : {"oim", "robust", "cluster"}, optional
        Inverse observed information (default), sandwich (by ``group`` when
        there is one), or cluster sandwich.
    cluster : str, optional
        Cluster identifier; groups must be nested in clusters.
    weights : str, optional
        Column of non-negative weights, constant within ``group``.
    weights_as : {"frequency", "sampling"}, optional
        How to read ``weights``; ``"sampling"`` needs a robust covariance and
        selects it.
    maxiter : int, default 300
        Iterations.
    tol : float, default 1e-8
        Convergence criterion on ``g'(-H)^{-1}g``.
    alpha : float, default 0.05
        Level of the reported intervals.

    Returns
    -------
    LatentResult
        ``params`` (``"y:x"``, loadings ``"y:L"``, ``"/var(L)"``,
        ``"/cov(L,K)"``, ``"/var(e.y)"``, ``"/y:cut1"``, ...),
        ``std_errors``, ``tidy()``, ``summary()``, ``latent`` (empirical
        Bayes means), ``predict()`` and ``margins()``.

    Notes
    -----
    A latent variable has no scale of its own. Unless its variance or one of
    its paths is fixed, the first path listed is fixed at one. Latent
    variables without an equation covary freely with each other. The choice
    of the path fixed at one changes the reported loadings and variance, not
    the fit; Stata anchors the first one in the order of its own equation
    table.

    Finite mixtures of several responses, Stata's ``gsem, lclass()``, are in
    :func:`statspai.fmm`; linear models with only Gaussian responses are fast
    in :func:`statspai.path_analysis`, which needs no quadrature.

    Examples
    --------
    A count with a binary regressor that shares its unobserved
    determinants:

    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x, z, u, v = rng.normal(size=(4, 1500))
    >>> d = (0.3 * x + z + u + v > 0).astype(int)
    >>> y = rng.poisson(np.exp(0.2 + 0.4 * x + 0.5 * d + 0.6 * u))
    >>> df = pd.DataFrame({"y": y, "d": d, "x": x, "z": z})
    >>> res = sp.gsem(["y ~ d + x + L", "d ~ x + z + L"], df,
    ...               family={"y": "poisson", "d": "probit"}, latent="L")
    >>> bool(abs(res.params["y:d"] - 0.5) < 0.25)
    True
    """
    require_choice(
        dispersion, ("mean", "constant"), argument="dispersion", function="gsem"
    )
    who = "gsem"
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(f"{who}: data must be a DataFrame.")
    if not 0.0 < float(alpha) < 1.0:
        raise MethodIncompatibility(f"{who}: alpha must lie in (0, 1).")
    from ..core._agent_summary import resolve_weights_as

    w_read = resolve_weights_as(
        weights_as, has_weights=weights is not None, native="frequency", entry="sp.gsem"
    )
    vce_key = _vce(who, vce, cluster, w_read == "sampling")
    spec = parse_gsem(model, [str(c) for c in data.columns], latent)
    if not spec.latent:
        raise MethodIncompatibility(
            f"{who}: the model has no latent variable.",
            recovery_hint="Name it in latent=, or fit the equations one by one.",
        )
    family_of = _families(family, list(spec.terms))
    points = check_points(intpoints, len(spec.latent), who)
    frame, W, wterms, gamma, need, latent_rhs = _latent_design(
        spec, data, [c for c in (group, cluster, weights) if c is not None]
    )
    options = {"dispersion": dispersion, "ll": ll, "ul": ul}
    uses_w = _loads_on_covariates(spec)
    responses = [
        make_response(
            name,
            family_of[name],
            terms,
            frame,
            need if name in uses_w else np.ones(len(frame), dtype=bool),
            options,
        )
        for name, terms in spec.terms.items()
    ]
    responses, frame, W, used = _compact(responses, frame, W)
    layout = Layout(spec, responses, W, wterms, gamma)
    n = len(frame)
    codes: np.ndarray
    if group is None:
        codes, units = np.arange(n), frame.index
    else:
        codes, uniques = pd.factorize(frame[group], sort=True)
        units = pd.Index(uniques, name=group)
        _constant_within(frame, wterms, W, codes, group)
    C = int(codes.max()) + 1
    w = _cluster_values(frame, weights, codes, group, "weights=")
    if w is None:
        w = np.ones(C)
    w = np.asarray(w, dtype=float)
    if np.any(w < 0) or not np.all(np.isfinite(w)) or w.sum() <= 0:
        raise MethodIncompatibility(
            f"{who}: weights must be finite and non-negative with a positive sum.",
            recovery_hint="Drop or fix the rows with negative weights.",
        )
    n_free = len(layout.free_names)
    if C <= len(spec.latent) + 1 or n <= n_free:
        raise DataInsufficient(
            f"{who}: {n} rows in {C} groups for {n_free} parameters.",
            recovery_hint="Simplify the model.",
        )
    engine = LatentModel(layout.blocks(), layout.Q, codes, w, points)
    fit = maximise_latent(
        engine,
        layout.reduced,
        layout.start(w[codes]),
        maxiter=int(maxiter),
        tol=float(tol),
        who=who,
    )
    bread = information_inverse(fit.hessian, who)
    clusters = _cluster_values(frame, cluster, codes, group, "cluster=")
    V = _covariance(bread, fit.scores, w, vce_key, w_read == "sampling", clusters)
    J = jacobian(layout.report, fit.theta)
    Vr = J @ V @ J.T
    names = pd.Index(layout.names)
    spread = [float(np.var(r.y)) for r in responses if r.family == "gaussian"]
    warn_boundary(who, names, np.real(layout.report(fit.theta)), min([1.0] + spread))
    predictor = GsemPredictor(
        layout, engine, fit, V, frame.index, float(alpha), codes, frame, latent_rhs
    )
    frequency = weights is not None and w_read != "sampling"
    return LatentResult(
        command=who,
        params=pd.Series(np.real(layout.report(fit.theta)), index=names),
        std_errors=pd.Series(se_from_vcov(Vr), index=names),
        vcov=pd.DataFrame(Vr, index=names, columns=names),
        loglik=fit.ll,
        n_obs=int(round(w[codes].sum())) if frequency else n,
        n_groups=int(round(w.sum())) if frequency else C,
        equations=[r.name for r in responses],
        vce=vce_key,
        alpha=float(alpha),
        converged=fit.converged,
        iterations=fit.n_iter,
        n_free=n_free,
        latent=predictor.latent_table(units),
        model_info={
            "model_type": "Generalized structural equation model",
            "model": model if isinstance(model, str) else "\n".join(model),
            "family": family_of,
            "latent": list(spec.latent),
            "group": group,
            "intpoints": points,
            "cluster": cluster,
            "weights": weights,
            "weights_as": w_read,
        },
        _post=predictor,
    )


def _families(
    family: Union[str, Mapping[str, str]], names: List[str]
) -> Dict[str, str]:
    if isinstance(family, str):
        out = {n: family for n in names}
    else:
        unknown = [k for k in family if k not in names]
        if unknown:
            raise MethodIncompatibility(
                f"gsem: family= names {unknown}, not responses of the model.",
                recovery_hint=f"The responses are {names}.",
            )
        out = {n: family.get(n, "gaussian") for n in names}
    alias = {"normal": "gaussian", "bernoulli": "logit", "ordinal": "ologit"}
    out = {k: alias.get(str(v).lower(), str(v).lower()) for k, v in out.items()}
    bad = sorted({v for v in out.values() if v not in FAMILIES})
    if bad:
        raise MethodIncompatibility(
            f"gsem: family must be one of {list(FAMILIES)}; got {bad[0]!r}.",
            recovery_hint="Use a dict {'y1': 'poisson', 'y2': 'logit'} for "
            "different families.",
        )
    return out


def _loads_on_covariates(spec: GsemSpec) -> set:
    """Responses whose index depends on the covariates of a latent
    variable, directly or through other latent variables."""
    reached = set(spec.latent_terms)
    while True:
        more = {d for d, lat, _ in spec.paths if d in spec.latent and lat in reached}
        if more <= reached:
            break
        reached |= more
    return {d for d, lat, _ in spec.paths if lat in reached and d not in spec.latent}


def _latent_design(
    spec: GsemSpec, data: pd.DataFrame, named: List[str]
) -> Tuple[Any, ...]:
    """The covariates of the latent variables, one union design without a
    constant, and the rows where they are observed."""
    texts = [t for terms in spec.latent_terms.values() for t, _ in terms]
    texts += [t for terms in spec.terms.values() for t, _ in terms]
    lost = [c for c in named if c not in data.columns]
    unknown = [
        c
        for c in dict.fromkeys(_words(" + ".join(texts)))
        if c not in data.columns
        and f"{c}(" not in " ".join(texts).replace(" ", "")
        and c not in ("np", "C", "Treatment", "log", "exp", "sqrt")
    ]
    if lost or unknown:
        raise ColumnNotFound(
            f"gsem: {lost + unknown} not in data.",
            recovery_hint="Name latent variables in latent=, and check the "
            "spelling of the columns.",
            diagnostics={"missing": lost + unknown},
        )
    frame = data
    if named:
        frame = data.loc[data[named].notna().all(axis=1)]
    need = np.ones(len(frame), dtype=bool)
    gamma: List[Any] = []
    columns: Dict[str, np.ndarray] = {}
    latent_rhs: Dict[str, Tuple[str, Any]] = {}
    for lat, terms in spec.latent_terms.items():
        if not terms:
            continue
        rhs = " + ".join(t for t, _ in terms)
        cols = [c for c in _words(rhs) if c in frame.columns]
        ok = frame[cols].notna().all(axis=1).to_numpy()
        need &= ok
        X, names, info = _design(rhs, frame.loc[ok], False, "gsem")
        latent_rhs[lat] = (rhs, info)
        mods = {t.strip("`"): m for t, m in terms if m is not None}
        for j, nm in enumerate(names):
            full = np.full(len(frame), np.nan)
            full[ok] = X[:, j]
            columns[nm] = full
            gamma.append((lat, nm, mods.get(nm)))
    wterms = list(columns)
    W = (
        np.column_stack([columns[c] for c in wterms])
        if wterms
        else np.zeros((len(frame), 0))
    )
    return frame, W, wterms, gamma, need, latent_rhs


def _compact(
    responses: List[Response], frame: pd.DataFrame, W: np.ndarray
) -> Tuple[List[Response], pd.DataFrame, np.ndarray, np.ndarray]:
    """Drop the rows no response uses."""
    used = np.unique(np.concatenate([r.rows for r in responses]))
    new = np.full(len(frame), -1)
    new[used] = np.arange(used.size)
    for r in responses:
        r.rows = new[r.rows]
    W = np.nan_to_num(W[used])
    return responses, frame.iloc[used], W, used


def _constant_within(
    frame: pd.DataFrame,
    wterms: List[str],
    W: np.ndarray,
    codes: np.ndarray,
    group: str,
) -> None:
    for j, nm in enumerate(wterms):
        g = pd.Series(W[:, j]).groupby(codes)
        if float((g.max() - g.min()).max()) > 1e-9 * max(1.0, np.abs(W[:, j]).max()):
            raise MethodIncompatibility(
                f"gsem: {nm!r} explains a latent variable that is constant within "
                f"{group!r} but varies within it.",
                recovery_hint="Move it to the equations of the responses.",
            )


def _cluster_values(
    frame: pd.DataFrame,
    name: Optional[str],
    codes: np.ndarray,
    group: Optional[str],
    what: str,
) -> Optional[np.ndarray]:
    """One value of a column per group of rows."""
    if name is None:
        return None
    g = frame[name].groupby(codes)
    if group is not None and (g.nunique() > 1).any():
        raise MethodIncompatibility(
            f"gsem: {what} varies within {group!r}.",
            recovery_hint="It must be constant within the groups that share the "
            "latent variables.",
        )
    return np.asarray(g.first())
