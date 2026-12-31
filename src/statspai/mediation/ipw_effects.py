"""Mediation effects by inverse probability weighting (``sp.mediate_ipw``).

Three weighted means of the outcome give the natural effects of a 0/1
treatment ``D`` through a set of mediators ``M`` with covariates ``C``
([@huber2014identifying]):

    E[Y(0, M(0))]   controls, weight 1 / P(D=0 | C)
    E[Y(1, M(1))]   treated,  weight 1 / P(D=1 | C)
    E[Y(1, M(0))]   treated,  weight P(D=0 | C, M) / {P(D=1 | C, M) P(D=0 | C)}

The last weight equals ``P(M | D=0, C) / {P(M | D=1, C) P(D=1 | C)}``, the
ratio-of-mediator-probability form ([@hong2015ratio]), which needs a model of
the mediator in place of a second model of the treatment. Path-specific
effects repeat the calculation for nested sets of ordered mediators, the
controlled direct effect fits a weighted regression, and interventional
effects average the mediator density over a discrete post-treatment
confounder. All means are normalized by the sum of their weights. The
estimators are those of Stata ``cmed ipw`` and R ``cmedR``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .._deferred import stats
from .._input_validation import weight_rule
from ..core._covariates import expands_categorical_covariates as _expands_categorical
from ..core.results import CausalResult
from ..exceptions import IdentificationFailure, MethodIncompatibility
from . import _densities as dens
from . import _med_core as mc

__all__ = ["mediate_ipw"]

_FN = "mediate_ipw"


@dataclass
class _Spec:
    effect: str
    density: str
    m: float
    interaction: bool
    cxd: List[int]
    lxd: bool
    m_family: str
    l_family: str
    censor: Optional[Tuple[float, float]]
    quantile: str


def _ps(X: np.ndarray, md: mc.MedData, what: str) -> np.ndarray:
    """Fitted P(D = 1 | X), bounded away from 0 and 1 or refused."""
    p: np.ndarray = mc.expit(X @ mc.logit_fit(X, md.d, md.w))
    if p.min() < 1e-12 or p.max() > 1 - 1e-12:
        raise IdentificationFailure(
            f"{_FN}: the {what} predicts the treatment perfectly for some rows.",
            recovery_hint="Drop the variable that separates the arms, or use "
            "sp.mediate_linear, which extrapolates with a model instead.",
            diagnostics={"min": float(p.min()), "max": float(p.max())},
        )
    return p


def _cons(*blocks: np.ndarray) -> np.ndarray:
    n = len(blocks[0])
    return np.column_stack([np.ones(n)] + [b for b in blocks])


def _arm_means(
    md: mc.MedData, w: Dict[str, np.ndarray], s: _Spec, keep: Dict[str, Any]
) -> Dict[str, float]:
    """Weighted outcome means after censoring each weight in its own arm."""
    out = {}
    for name, v in w.items():
        arm = md.d == (0.0 if name == "y00" else 1.0)
        v = mc.censor_weights(v, arm & (md.w > 0), s.censor, s.quantile)
        v = np.where(arm, v, 0.0) * md.w
        out[name] = mc.wmean(md.y, v)
        keep.setdefault("weights", {})[name] = v
    return out


def _natural(md: mc.MedData, s: _Spec, upto: int, keep: Dict[str, Any]) -> Any:
    M = md.mediators(upto)
    p = _ps(_cons(md.C), md, "propensity score")
    if s.density == "treatment":
        r = _ps(_cons(M, md.C), md, "treatment model given the mediators")
        cross = (1.0 - r) / (r * (1.0 - p))
    else:
        f = dens.fit_density(_m_design(md, s, md.d), M[:, 0], md.w, s.m_family)
        num = f.pdf(_m_design(md, s, 0.0), M[:, 0])
        cross = num / f.pdf(_m_design(md, s, 1.0), M[:, 0]) / p
    w = {"y00": 1.0 / (1.0 - p), "y11": 1.0 / p, "y10": cross}
    return _arm_means(md, w, s, keep)


def _m_design(
    md: mc.MedData, s: _Spec, d: Any, L: Optional[np.ndarray] = None
) -> np.ndarray:
    """Regressors of the mediator model: D, L, C, D x C, D x L."""
    d = np.broadcast_to(d, (md.n,)).astype(float)[:, None]
    L = md.L if L is None else L
    cols = [d, L, md.C, d * md.C[:, s.cxd]]
    if s.lxd:
        cols.append(d * L)
    return _cons(*cols)


def _l_design(md: mc.MedData, s: _Spec, d: Any) -> np.ndarray:
    d = np.broadcast_to(d, (md.n,)).astype(float)[:, None]
    return _cons(d, md.C, d * md.C[:, s.cxd])


def _cde(md: mc.MedData, s: _Spec, keep: Dict[str, Any]) -> float:
    M, d = md.M[:, 0], md.d
    p = _ps(_cons(md.C), md, "propensity score")
    pd1 = mc.wmean(d, md.w)
    top = dens.fit_density(_cons(d[:, None]), M, md.w, s.m_family)
    bottom = dens.fit_density(_m_design(md, s, d), M, md.w, s.m_family)
    num = top.pdf(_cons(d[:, None]), M) * np.where(d == 1, pd1, 1 - pd1)
    den = bottom.pdf(_m_design(md, s, d), M) * np.where(d == 1, p, 1 - p)
    if (den <= 0).any():
        raise IdentificationFailure(
            f"{_FN}: the fitted mediator model gives probability zero to an "
            "observed mediator value.",
            recovery_hint="Use a mediator_model that covers the mediator's range.",
        )
    w = mc.censor_weights(num / den, md.w > 0, s.censor, s.quantile) * md.w
    cols = [d[:, None], M[:, None]] + ([(d * M)[:, None]] if s.interaction else [])
    X = _cons(*cols)
    mc.check_rank(X, "weighted outcome model", _FN)
    b = mc.wls(X, md.y, w)
    keep["weights"] = {"all": w}
    keep["outcome_coef"] = b
    return float(b[1] + (b[3] * s.m if s.interaction else 0.0))


def _interventional(md: mc.MedData, s: _Spec, keep: Dict[str, Any]) -> Any:
    M, L = md.M[:, 0], md.L[:, 0]
    p = _ps(_cons(md.C), md, "propensity score")
    fl = dens.fit_density(_l_design(md, s, md.d), L, md.w, s.l_family)
    fm = dens.fit_density(_m_design(md, s, md.d), M, md.w, s.m_family)
    levels = np.unique(L)
    if s.l_family == "poisson":
        # Every count the model gives weight to, not only the observed ones:
        # stopping at the largest observed count dropped its upper tail.
        rate = max(float(fl.mean(_l_design(md, s, a)).max()) for a in (0.0, 1.0))
        top = max(float(stats.poisson.isf(1e-16, rate)), float(L.max()))
        levels = np.arange(0.0, top + 1.0)
    marg = {}
    for a in (0.0, 1.0):
        total = np.zeros(md.n)
        for lv in levels:
            at = np.full((md.n, 1), lv)
            total += fm.pdf(_m_design(md, s, a, at), M) * fl.pdf(
                _l_design(md, s, a), at[:, 0]
            )
        marg[a] = total
    own = {a: fm.pdf(_m_design(md, s, a), M) for a in (0.0, 1.0)}
    with np.errstate(divide="ignore", invalid="ignore"):
        w = {
            "y00": marg[0.0] / (own[0.0] * (1.0 - p)),
            "y11": marg[1.0] / (own[1.0] * p),
            "y10": marg[0.0] / (own[1.0] * p),
        }
    for name, v in w.items():
        arm = md.d == (0.0 if name == "y00" else 1.0)
        if not np.isfinite(v[arm]).all():
            raise IdentificationFailure(
                f"{_FN}: the fitted mediator model gives probability zero to "
                "an observed mediator value.",
                recovery_hint="Use a mediator_model that covers its range.",
            )
    return _arm_means(md, w, s, keep)


def _estimate(md: mc.MedData, s: _Spec, keep: Dict[str, Any]) -> Dict[str, float]:
    if s.effect == "cde":
        return {"CDE": _cde(md, s, keep)}
    if s.effect == "paths":
        K, nde, nie = len(md.blocks), [], 0.0
        for k in range(1, K + 1):
            sub: Dict[str, Any] = {}
            e = _natural(md, s, k, sub)
            keep.setdefault("weights_by_set", {})[k] = sub["weights"]
            nde.append(e["y10"] - e["y00"])
            if k == 1:
                nie = e["y11"] - e["y10"]
                keep["po_means"] = e
        return dict(zip(mc.path_names(K), mc.paths_from_natural(nde, nie)))
    if s.effect == "natural":
        e = _natural(md, s, len(md.blocks), keep)
        names = ("NIE", "NDE", "TE")
    else:
        e = _interventional(md, s, keep)
        names = ("IIE", "IDE", "OE")
    keep["po_means"] = e
    vals = (e["y11"] - e["y10"], e["y10"] - e["y00"], e["y11"] - e["y00"])
    return dict(zip(names, vals))


def _robust_cov(md: mc.MedData, s: _Spec) -> np.ndarray:
    """Sandwich of the propensity scores and the weighted means, stacked."""
    X0 = _cons(md.C)
    sets = range(1, len(md.blocks) + 1) if s.effect == "paths" else [len(md.blocks)]
    Xs = [_cons(md.mediators(k), md.C) for k in sets]
    parts = [mc.logit_fit(X0, md.d, md.w)]
    parts += [mc.logit_fit(X, md.d, md.w) for X in Xs]
    plain = _Spec(**{**s.__dict__, "effect": "natural"})
    means: List[float] = []
    for k in sets:
        e = _natural(md, plain, k, {})
        means += [e["y10"]]
    means = [e["y00"], e["y11"]] + means
    sizes = [len(b) for b in parts]
    theta = np.concatenate(parts + [np.array(means)])
    d, y = md.d, md.y

    def moments(th: np.ndarray) -> np.ndarray:
        pos, beta = 0, []
        for k in sizes:
            beta.append(th[pos : pos + k])
            pos += k
        mu = th[pos:]
        p = mc.expit(X0 @ beta[0])
        psi = [X0 * (d - p)[:, None]]
        psi.append(((1 - d) / (1 - p) * (y - mu[0]))[:, None])
        psi.append((d / p * (y - mu[1]))[:, None])
        logit, cross = [], []
        for j, X in enumerate(Xs):
            r = mc.expit(X @ beta[1 + j])
            logit.append(X * (d - r)[:, None])
            v = d * (1 - r) / (r * (1 - p))
            cross.append((v * (y - mu[2 + j]))[:, None])
        out: np.ndarray = np.column_stack([psi[0]] + logit + psi[1:] + cross)
        return np.asarray(out * md.w[:, None])

    phi = mc.stacked_influence(theta, moments)[:, -len(means) :]
    V = mc.influence_cov(phi, md.cluster)
    K = len(Xs)
    unit = np.eye(len(means))
    y00, y11, y10 = unit[0], unit[1], unit[2:]
    if s.effect == "paths":
        rows = mc.paths_from_natural([y10[j] - y00 for j in range(K)], y11 - y10[0])
    else:
        rows = [y11 - y10[0], y10[0] - y00, y11 - y00]
    R = np.vstack(rows)
    cov: np.ndarray = R @ V @ R.T
    return cov


@_expands_categorical("covariates")
@weight_rule("mediate_ipw")
def mediate_ipw(
    data: pd.DataFrame,
    y: str,
    treat: str,
    mediators: mc.Mediators,
    covariates: Optional[List[str]] = None,
    effect: Optional[str] = None,
    post_confounders: Optional[List[str]] = None,
    m: float = 0.0,
    density: str = "treatment",
    mediator_model: Optional[str] = None,
    confounder_model: Optional[str] = None,
    interaction: bool = True,
    treat_by_covariates: mc.BoolOrList = False,
    treat_by_confounders: bool = False,
    censor: Optional[Tuple[float, float]] = None,
    censor_quantile: str = "centile",
    weights: Optional[str] = None,
    cluster: Optional[str] = None,
    inference: str = "bootstrap",
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int = 42,
) -> CausalResult:
    """Mediation effects by inverse probability weighting (Stata ``cmed ipw``).

    No model of the outcome is fitted: the treatment (given covariates, and
    given covariates and mediators) is modelled by logit, and the
    potential-outcome means are weighted averages of ``y``.

    Parameters
    ----------
    data : pd.DataFrame
    y : str
        Outcome.
    treat : str
        Binary treatment (0/1).
    mediators : str or sequence
        The mediator(s). Several are one set, except under
        ``effect='paths'``, where they are in causal order, first cause
        first, and an entry may be a list of columns that form one mediator.
    covariates : list of str, optional
        Baseline confounders, entered linearly in every logit. Text columns
        and ``'I(x**2)'`` terms are expanded.
    effect : {'natural', 'paths', 'cde', 'interventional'}, optional
        Natural effects of the whole set (default), path-specific effects,
        the controlled direct effect at ``m``, or interventional effects
        (default when ``post_confounders`` is given). The last two take one
        mediator.
    post_confounders : list of str, optional
        Mediator-outcome confounders that the treatment affects. One
        discrete variable for ``'interventional'``; any number for ``'cde'``,
        where they enter the mediator model.
    m : float, default 0
        Mediator value of the controlled direct effect.
    density : {'treatment', 'mediator'}, default 'treatment'
        How the weight of the cross-world mean is built for
        ``effect='natural'``: from ``P(D | C, M)``, or from the mediator
        model ``P(M | D, C)`` (ratio-of-mediator-probability weighting, one
        mediator).
    mediator_model : {'logit', 'ologit', 'poisson', 'linear'}, optional
        Model of the mediator for ``'cde'``, ``'interventional'`` and
        ``density='mediator'``. Default: logit for a 0/1 mediator, else
        linear with normal errors.
    confounder_model : {'logit', 'ologit', 'poisson'}, optional
        Model of the post-treatment confounder for ``'interventional'``.
        Default: logit for a 0/1 variable, else ordered logit.
    interaction : bool, default True
        Treatment x mediator product in the weighted outcome regression of
        the controlled direct effect; the other effects have no such
        regression and refuse ``False``.
    treat_by_covariates : bool or list of str, default False
        Treatment x covariate products in the mediator and confounder models
        (``cmed``'s ``cxd``).
    treat_by_confounders : bool, default False
        Treatment x post-treatment confounder products in the mediator model
        (``lxd``).
    censor : (float, float), optional
        Pull the weights back to these two quantiles, e.g. ``(0.01, 0.99)``
        for ``cmed``'s ``censor(1 99)``. Done inside each arm; for the
        controlled direct effect, over all rows. Censoring lowers the
        variance and adds bias.
    censor_quantile : {'centile', 'linear'}, default 'centile'
        Quantile definition: Stata's ``centile`` or R's ``quantile`` (the one
        ``cmedR`` uses).
    weights : str, optional
        Sampling-weight column.
    cluster : str, optional
        Cluster column: whole clusters are resampled.
    inference : {'bootstrap', 'robust'}, default 'bootstrap'
        ``'bootstrap'`` repeats every fit and the censoring on resampled
        rows. ``'robust'`` is the sandwich of the logits and the weighted
        means; it exists for natural and path-specific effects with
        ``density='treatment'`` and without censoring.
    n_boot : int, default 500
    alpha : float, default 0.05
    seed : int, default 42

    Returns
    -------
    CausalResult
        ``detail`` lists ``NIE``, ``NDE``, ``TE``; ``direct``, ``via_M2``,
        ``via_M1``, ..., ``total``; ``CDE``; or ``IIE``, ``IDE``, ``OE``.
        ``model_info['po_means']`` holds the three weighted means,
        ``model_info['weights']`` the final weights (one column per mean) and
        ``model_info['ess']`` the effective sample size behind each.

    Notes
    -----
    Point estimates equal Stata ``cmed ipw`` and R ``cmedR`` on the same data
    (``tests/reference_parity/test_mediation_cmed_parity.py``). The weights
    of the cross-world mean are large where treated and control units have
    different mediator values: read ``model_info['ess']`` and
    ``['max_weight_share']`` before trusting the standard errors.

    References
    ----------
    [@huber2014identifying], [@hong2015ratio], [@wodtke2026causal]

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 2000
    >>> x = rng.normal(size=n)
    >>> d = (0.5 * x + rng.logistic(size=n) > 0).astype(int)
    >>> m = 0.5 * d + 0.3 * x + rng.normal(size=n)
    >>> y = 0.3 * d + 0.5 * m + 0.2 * x + rng.normal(size=n)
    >>> df = pd.DataFrame({"y": y, "d": d, "m": m, "x": x})
    >>> r = sp.mediate_ipw(df, "y", "d", "m", ["x"], censor=(0.01, 0.99),
    ...                    n_boot=50)
    >>> r.detail["effect"].tolist()
    ['NIE', 'NDE', 'TE']
    >>> bool(abs(r.model_info["effects"]["NIE"] - 0.25) < 0.1)
    True
    """
    has_l = bool(post_confounders)
    effect = effect or ("interventional" if has_l else "natural")
    effect = mc.check_choice(
        effect, ("natural", "paths", "cde", "interventional"), "effect", _FN
    )
    density = mc.check_choice(density, ("treatment", "mediator"), "density", _FN)
    inference = mc.check_choice(inference, ("robust", "bootstrap"), "inference", _FN)
    limits = mc.check_censor(censor, censor_quantile, _FN)
    if has_l and effect in ("natural", "paths"):
        raise MethodIncompatibility(
            f"{_FN}: {effect} effects are not identified when a mediator-outcome "
            "confounder is affected by the treatment.",
            recovery_hint="Use effect='interventional' or 'cde'.",
        )
    md = mc.read_data(
        data,
        function=_FN,
        y=y,
        treat=treat,
        mediators=mediators,
        covariates=covariates,
        confounders=post_confounders,
        weights=weights,
        cluster=cluster,
    )
    needs_m = effect in ("cde", "interventional") or density == "mediator"
    if needs_m and md.M.shape[1] != 1:
        raise MethodIncompatibility(
            f"{_FN}: this weight is built from the density of one mediator, got "
            f"{md.M.shape[1]}.",
            recovery_hint="Use density='treatment' with effect='natural' or "
            "'paths', or sp.mediate_linear / sp.mediate_mr.",
        )
    if density == "mediator" and effect != "natural":
        raise MethodIncompatibility(
            f"{_FN}: density='mediator' applies to effect='natural'.",
            recovery_hint="Drop density= for the other effects.",
        )
    if effect == "interventional" and md.L.shape[1] != 1:
        raise MethodIncompatibility(
            f"{_FN}: interventional effects need exactly one discrete "
            f"post-treatment confounder, got {md.L.shape[1]}.",
            recovery_hint="Combine the confounders into one category, or use "
            "sp.mediate_linear, which takes several.",
        )
    mc.refuse_unused(
        _FN,
        f"for effect={effect!r} with density={density!r}",
        {
            "m": m != 0 and effect != "cde",
            "interaction=False": not interaction and effect != "cde",
            "mediator_model": mediator_model is not None and not needs_m,
            "treat_by_covariates": bool(treat_by_covariates) and not needs_m,
            "treat_by_confounders": bool(treat_by_confounders)
            and not (needs_m and md.l_names),
            "confounder_model": confounder_model is not None
            and effect != "interventional",
        },
    )
    m_family = l_family = ""
    if needs_m:
        m_family = dens.check_family(
            md.M[:, 0],
            mediator_model or dens.default_family(md.M[:, 0]),
            md.m_names[0],
            _FN,
        )
    if effect == "interventional":
        L = md.L[:, 0]
        default = "logit" if np.isin(L, (0.0, 1.0)).all() else "ologit"
        l_family = confounder_model or default
        if l_family == "linear":
            raise MethodIncompatibility(
                f"{_FN}: the post-treatment confounder must be discrete.",
                recovery_hint="Use confounder_model 'logit', 'ologit' or 'poisson'.",
            )
        l_family = dens.check_family(L, l_family, md.l_names[0], _FN)
    spec = _Spec(
        effect=effect,
        density=density,
        m=float(m),
        interaction=bool(interaction),
        cxd=mc.pick(treat_by_covariates, md.c_names, "treat_by_covariates", _FN),
        lxd=bool(treat_by_confounders),
        m_family=m_family,
        l_family=l_family,
        censor=limits,
        quantile=censor_quantile,
    )
    if inference == "robust" and (
        limits is not None
        or density != "treatment"
        or effect not in ("natural", "paths")
    ):
        raise MethodIncompatibility(
            f"{_FN}: inference='robust' covers natural and path-specific effects "
            "with density='treatment' and censor=None.",
            recovery_hint="Use inference='bootstrap'.",
        )
    keep: Dict[str, Any] = {}
    est = _estimate(md, spec, keep)
    names = list(est)
    eff = np.array([est[k] for k in names])
    info: Dict[str, Any] = {"n_dropped": md.n_dropped}
    if inference == "robust":
        cov = _robust_cov(md, spec)
        detail = mc.effect_table(names, eff, alpha, cov=cov)
    else:
        draws, failed = mc.bootstrap_draws(
            md,
            lambda b: _estimate(b, spec, {}),
            names,
            n_boot=n_boot,
            seed=seed,
            function=_FN,
        )
        cov = np.atleast_2d(np.cov(draws, rowvar=False))
        detail = mc.effect_table(names, eff, alpha, draws=draws)
        info.update(n_boot=int(n_boot), n_boot_failed=failed)
    sets = keep.get("weights_by_set") or {0: keep["weights"]}
    last = sets[max(sets)]
    info.update(
        estimator="inverse probability weighting",
        effect=effect,
        mediators=[[md.m_names[j] for j in b] for b in md.blocks],
        post_confounders=md.l_names,
        density=density,
        mediator_model=m_family or None,
        confounder_model=l_family or None,
        m=float(m) if effect == "cde" else None,
        censor=limits,
        censor_quantile=censor_quantile if limits else None,
        inference=inference,
        vcov_effects=pd.DataFrame(cov, index=names, columns=names),
        po_means=keep.get("po_means"),
        weights=pd.DataFrame(last, index=data.index[md.index]),
        ess={k: float(v.sum() ** 2 / np.sum(v**2)) for k, v in last.items()},
        max_weight_share={k: float(v.max() / v.sum()) for k, v in last.items()},
    )
    headline = {"paths": "total", "cde": "CDE", "interventional": "IIE"}.get(
        effect, "NIE"
    )
    result = mc.make_result(
        detail,
        headline,
        method="Mediation analysis by inverse probability weighting",
        estimand=headline if headline != "total" else "Total effect (paths in detail)",
        alpha=alpha,
        n_obs=md.n,
        model_info=info,
        citation_key="mediate_ipw",
    )
    return mc.provenance(
        result,
        data,
        _FN,
        {
            "y": y,
            "treat": treat,
            "mediators": mediators,
            "covariates": list(covariates or []),
            "effect": effect,
            "post_confounders": list(post_confounders or []),
            "m": float(m),
            "density": density,
            "mediator_model": m_family or None,
            "confounder_model": l_family or None,
            "censor": limits,
            "censor_quantile": censor_quantile,
            "weights": weights,
            "cluster": cluster,
            "inference": inference,
            "n_boot": n_boot,
            "alpha": alpha,
            "seed": seed,
        },
    )


CausalResult._CITATIONS["mediate_ipw"] = (
    "@article{huber2014identifying,\n"
    "  title={Identifying Causal Mechanisms (Primarily) Based on Inverse "
    "Probability Weighting},\n"
    "  author={Huber, Martin},\n"
    "  journal={Journal of Applied Econometrics},\n"
    "  volume={29},\n"
    "  number={6},\n"
    "  pages={920--943},\n"
    "  year={2014},\n"
    "  doi={10.1002/jae.2341}\n"
    "}"
)
