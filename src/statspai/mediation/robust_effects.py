"""Multiply robust mediation effects (``sp.mediate_mr``).

For a 0/1 treatment ``D``, mediators ``M`` and covariates ``C`` the mean of
``Y(a, M(a'))`` has the efficient influence function
([@tchetgen2012semiparametric])

    I(D=a)  / P(a' | C) * P(a' | M, C) / P(a | M, C) * {Y - mu(a, M, C)}
  + I(D=a') / P(a' | C) * {mu(a, M, C) - nu_a(a', C)}
  + nu_a(a', C) - psi(a, a')

with ``mu(a, m, c) = E[Y | D=a, M=m, C=c]`` and
``nu_a(a', c) = E[mu(a, M, c) | D=a', C=c]``. Its average without ``psi`` is
the one-step estimator, consistent when one of three pairs of models is
right. Path-specific effects of ordered mediators use the same score for
nested mediator sets ([@zhou2022semiparametric]).

With working models this is Stata ``cmed mr`` / R ``cmedR``'s ``mrmed`` and
``mrpath``. With learners and cross-fitting it is debiased machine learning
for mediation ([@farbmacher2022causal]; ``cmed dml``, R
``causalweight::medDML``). ``estimator='tmle'`` solves the same equations by
two fluctuations, so each mean stays inside the range of the outcome
([@zheng2012targeted]).

With a discrete confounder ``L`` of mediator and outcome that the treatment
affects, the interventional means have the influence function of
[@diaz2021nonparametric]; :func:`_interventional_scores` writes it out.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .._input_validation import weight_rule
from ..core._covariates import expands_categorical_covariates as _expands_categorical
from ..core.results import CausalResult
from ..exceptions import IdentificationFailure, MethodIncompatibility
from . import _med_core as mc
from . import _nuisance as nu

__all__ = ["mediate_mr"]

_FN = "mediate_mr"
_ARMS = ((1.0, 1.0), (1.0, 0.0), (0.0, 0.0))  # (a, a') of y11, y10, y00
_LABEL = {(1.0, 1.0): "y11", (1.0, 0.0): "y10", (0.0, 0.0): "y00"}


class _Opts:
    """Options of the score that are not nuisance fits."""

    def __init__(
        self,
        effect: str,
        density: str,
        estimator: str,
        censor: Optional[Tuple[float, float]],
        quantile: str,
        normalize: bool,
    ) -> None:
        self.effect, self.density, self.estimator = effect, density, estimator
        self.censor, self.quantile, self.normalize = censor, quantile, normalize


def _check_overlap(p: np.ndarray, rows: np.ndarray, what: str) -> None:
    if rows.any() and float(p[rows].min()) < 1e-12:
        raise IdentificationFailure(
            f"{_FN}: the fitted {what} is zero for some rows.",
            recovery_hint="Drop the variable that separates the arms, or bound "
            "the probabilities with propensity_bounds=(0.01, 0.99).",
        )


def _weight(v: np.ndarray, arm: np.ndarray, md: mc.MedData, o: _Opts) -> np.ndarray:
    """Censor inside the arm; zero elsewhere; optionally mean one."""
    if o.censor is not None:
        v = mc.censor_weights(v, arm & (md.w > 0), o.censor, o.quantile)
    v = np.where(arm, v, 0.0)
    if o.normalize:
        v = v / mc.wmean(v, md.w)
    return v


def _fluctuate(
    target: np.ndarray, init: np.ndarray, weight: np.ndarray, scale: Any
) -> np.ndarray:
    """``expit(logit(init) + eps)`` with ``sum weight (target - .) = 0``."""
    lo, span = scale
    q = np.clip((init - lo) / span, 1e-6, 1 - 1e-6)
    t = (target - lo) / span
    off = np.log(q / (1 - q))
    eps = 0.0
    for _ in range(200):
        p = mc.expit(off + eps)
        info = float(np.sum(weight * p * (1 - p)))
        if info <= 0:
            break
        step = float(np.sum(weight * (t - p))) / info
        eps += float(np.clip(step, -5, 5))
        if abs(step) < 1e-13:
            break
    out: np.ndarray = lo + span * mc.expit(off + eps)
    return out


def _natural_scores(
    md: mc.MedData,
    pl: nu.Plan,
    o: _Opts,
    upto: int,
    g: np.ndarray,
    keep: Dict[str, Any],
) -> Dict[str, Tuple[float, np.ndarray]]:
    """Estimate and uncentred influence values of y11, y10, y00."""
    M, d = md.mediators(upto), md.d
    mu = nu.Outcome(md, M, pl)
    preds = {a: mu(a) for a in (1.0, 0.0)}
    held = {a: nu.held_out(md, pl, preds[a]) for a in preds}
    if o.density == "treatment":
        X = np.column_stack([M, md.C, mc.products(M, md.C[:, pl.cxm])])
        e = nu.held_out(md, pl, nu.prob(md, X, pl, learner=pl.treat_learner))
        ratio = {(1.0, 0.0): (1 - e) / e}
        _check_overlap(e, d == 1, "treatment probability given the mediators")
    else:
        m, c = M[:, 0], md.C
        pm = {}
        for a in (1.0, 0.0):
            D = np.column_stack([d, c, d[:, None] * c[:, pl.cxd]])
            at = np.full(md.n, a)
            Da = np.column_stack([at, c, at[:, None] * c[:, pl.cxd]])
            pm[a] = nu.held_out(md, pl, nu.prob(md, D, pl, v=m, X_at=Da))
        like = {a: np.where(m == 1, pm[a], 1 - pm[a]) for a in pm}
        _check_overlap(like[1.0], d == 1, "mediator probability")
        # P(M|0,C) / P(M|1,C) times P(0|C) / P(1|C): same algebra as above
        ratio = {(1.0, 0.0): like[0.0] / like[1.0] * (1 - g) / g}
    pa = {1.0: g, 0.0: 1 - g}
    scale = (float(md.y.min()), float(np.ptp(md.y)) or 1.0)
    fractional = pl.outcome_model == "logit" and pl.outcome_learner is None
    out = {}
    for a, b in _ARMS:
        r = ratio.get((a, b), 1.0)
        w1 = _weight(r / pa[b], d == a, md, o)
        w2 = _weight(1.0 / pa[b], d == b, md, o)
        if o.density == "treatment":

            def response(k: int, a: float = a) -> np.ndarray:
                return mu.training(k, a, preds[a])

            v = nu.nested(
                md,
                pl,
                response,
                b,
                fractional=fractional,
            )[0]
        else:
            hi = nu.held_out(md, pl, mu(a, M=np.ones_like(M)))
            lo = nu.held_out(md, pl, mu(a, M=np.zeros_like(M)))
            v = hi * pm[b] + lo * (1 - pm[b])
        m_a = held[a]
        if o.estimator == "tmle":
            m_a = _fluctuate(md.y, m_a, w1 * md.w, scale)
            v = _fluctuate(m_a, v, w2 * md.w, scale)
        s = w1 * (md.y - m_a) + w2 * (m_a - v) + v
        est = mc.wmean(v if o.estimator == "tmle" else s, md.w)
        out[_LABEL[(a, b)]] = (est, s)
        keep.setdefault("max_weight", {})[_LABEL[(a, b)]] = float(w1.max())
    return out


def _interventional_scores(
    md: mc.MedData, pl: nu.Plan, o: _Opts, g: np.ndarray, gk: List[np.ndarray]
) -> Dict[str, Tuple[float, np.ndarray]]:
    """Scores of ``E[Y(a, G_{a'})]`` with one discrete confounder ``L``.

    ``G_{a'}`` is a draw from the law of the mediator under ``a'`` given
    ``C``. With ``q_l(a, c) = P(L=l | a, c)`` and ``r_l(a, m, c) =
    P(L=l | a, m, c)``::

        w   = {P(a|C) / P(a'|C)} {q_L(a,C) / r_L(a,M,C)} {P(a'|M,C) / P(a|M,C)}
        u   = E[mu(a, M, L, C) w | D=a, L, C]
        v   = E[sum_l mu(a, M, l, C) q_l(a, C) | D=a', C]
        S   = I(D=a)/P(a|C)  [ w {Y - mu(a,M,L,C)} + u(L,C) - sum_l u(l,C) q_l ]
            + I(D=a')/P(a'|C) [ sum_l mu(a,M,l,C) q_l - v ] + v
    """
    n, d, L, C, M = md.n, md.d, md.L[:, 0], md.C, md.M
    levels = np.unique(L)
    J = len(levels)
    mu = nu.Outcome(md, M, pl, L=_codes(L, levels))
    learner = pl.confounder_learner
    e = nu.prob(md, np.column_stack([M, C]), pl, learner=pl.treat_learner, inner=True)
    folds = pl.splits(n)

    def level_probs(X: np.ndarray, a: float) -> List[np.ndarray]:
        """``n x J`` matrices of P(L = l | D = a, X), one per fold."""
        at = np.full(n, a)
        if learner is None:
            F = np.column_stack([d, X, d[:, None] * C[:, pl.cxd]])
            Fa = np.column_stack([at, X, at[:, None] * C[:, pl.cxd]])
            arm = None
        else:
            F, Fa, arm = X, X, a
        cols = [
            nu.prob(md, F, pl, (L == lv).astype(float), Fa, arm, learner, True)
            for lv in levels[1:]
        ]
        res = []
        for k in range(len(folds)):
            P = np.column_stack([np.zeros(n)] + [c[k] for c in cols])
            if J > 2:
                # one-vs-rest fits for three or more levels: rescale
                P[:, 1:] /= np.maximum(P[:, 1:].sum(axis=1), 1.0)[:, None]
            P[:, 0] = 1.0 - P[:, 1:].sum(axis=1)
            res.append(P)
        return res

    q = {a: level_probs(C, a) for a in (1.0, 0.0)}
    r = {a: level_probs(np.column_stack([M, C]), a) for a in (1.0, 0.0)}
    pos = np.searchsorted(levels, L)
    row = np.arange(n)

    def prob_of(a: float, p1: np.ndarray) -> np.ndarray:
        return p1 if a == 1 else 1 - p1

    out = {}
    for a, b in _ARMS:
        at_obs = mu(a)
        at_l = [mu(a, L=_codes(np.full(n, lv), levels)) for lv in levels]
        wk = []
        for k in range(len(folds)):
            ql, rl = q[a][k][row, pos], r[a][k][row, pos]
            _check_overlap(rl, d == a, "confounder probability")
            w = ql / rl
            if a != b:
                w = w * prob_of(a, gk[k]) * prob_of(b, e[k])
                w = w / (prob_of(b, gk[k]) * prob_of(a, e[k]))
            if o.censor is not None:
                w = mc.censor_weights(w, md.w > 0, o.censor, o.quantile)
            wk.append(w)
        own = _codes(L, levels)
        at = [own] + [_codes(np.full(n, lv), levels) for lv in levels]

        def u_response(k: int, a: float = a, wk: Any = wk, f: Any = at_obs) -> Any:
            return mu.training(k, a, f) * wk[k][folds[k][0]]

        def v_response(k: int, a: float = a, at_l: Any = at_l) -> Any:
            tr = folds[k][0]
            return sum(at_l[j][k][tr] * q[a][k][tr, j] for j in range(J))

        u = nu.nested(md, pl, u_response, a, X_extra=own, at_extra=at)
        v = nu.nested(md, pl, v_response, b)[0]
        qh = np.column_stack(
            [nu.held_out(md, pl, [x[:, j] for x in q[a]]) for j in range(J)]
        )
        m_obs = nu.held_out(md, pl, at_obs)
        m_bar = sum(nu.held_out(md, pl, at_l[j]) * qh[:, j] for j in range(J))
        u_bar = sum(u[1 + j] * qh[:, j] for j in range(J))
        w = nu.held_out(md, pl, wk)
        ga, gb = prob_of(a, g), prob_of(b, g)
        w0 = _weight(w / ga, d == a, md, o)
        w1 = _weight(1 / ga, d == a, md, o)
        w2 = _weight(1 / gb, d == b, md, o)
        s = w0 * (md.y - m_obs) + w1 * (u[0] - u_bar) + w2 * (m_bar - v) + v
        out[_LABEL[(a, b)]] = (mc.wmean(s, md.w), s)
    return out


def _codes(L: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Indicators of every level but the first."""
    out: np.ndarray = (L[:, None] == levels[None, 1:]).astype(float)
    return out


def _estimate(
    md: mc.MedData, pl: nu.Plan, o: _Opts, keep: Dict[str, Any]
) -> Tuple[Dict[str, float], np.ndarray]:
    """Effects and their influence functions (centred, weighted)."""
    inner = o.effect == "interventional"
    gk = nu.prob(md, md.C, pl, learner=pl.treat_learner, inner=inner)
    g = nu.held_out(md, pl, gk)
    _check_overlap(g, md.d == 1, "propensity score")
    _check_overlap(1 - g, md.d == 0, "propensity score")
    if o.effect == "paths":
        K = len(md.blocks)
        nde, dnde = [], []
        nie = dnie = None
        for k in range(1, K + 1):
            s = _natural_scores(md, pl, o, k, g, keep)
            c = {n: x[1] - x[0] for n, x in s.items()}
            nde.append(s["y10"][0] - s["y00"][0])
            dnde.append(c["y10"] - c["y00"])
            if k == 1:
                nie, dnie = s["y11"][0] - s["y10"][0], c["y11"] - c["y10"]
                keep["po_means"] = {n: x[0] for n, x in s.items()}
        names = mc.path_names(K)
        est = dict(zip(names, mc.paths_from_natural(nde, nie)))
        phi = np.column_stack(mc.paths_from_natural(dnde, dnie))
        return est, phi * md.w[:, None]
    if o.effect == "natural":
        s = _natural_scores(md, pl, o, len(md.blocks), g, keep)
        names = ["NIE", "NDE", "TE"]
    else:
        s = _interventional_scores(md, pl, o, g, gk)
        names = ["IIE", "IDE", "OE"]
    keep["po_means"] = {n: x[0] for n, x in s.items()}
    pairs = (("y11", "y10"), ("y10", "y00"), ("y11", "y00"))
    est = {n: s[p][0] - s[q][0] for n, (p, q) in zip(names, pairs)}
    c = {n: x[1] - x[0] for n, x in s.items()}
    phi = np.column_stack([c[p] - c[q] for p, q in pairs])
    return est, phi * md.w[:, None]


@_expands_categorical("covariates")
@weight_rule("mediate_mr", rows=("fold_indices",))
def mediate_mr(
    data: pd.DataFrame,
    y: str,
    treat: str,
    mediators: mc.Mediators,
    covariates: Optional[List[str]] = None,
    effect: Optional[str] = None,
    post_confounders: Optional[List[str]] = None,
    outcome_learner: Any = None,
    treat_learner: Any = None,
    confounder_learner: Any = None,
    nested_learner: Any = None,
    n_folds: Optional[int] = None,
    fold_indices: Any = None,
    nested_folds: int = 2,
    outcome_model: str = "linear",
    density: str = "treatment",
    interaction: bool = True,
    treat_by_covariates: mc.BoolOrList = False,
    mediator_by_covariates: mc.BoolOrList = False,
    estimator: str = "onestep",
    normalize: bool = False,
    propensity_bounds: Optional[Tuple[float, float]] = None,
    censor: Optional[Tuple[float, float]] = None,
    censor_quantile: str = "centile",
    weights: Optional[str] = None,
    cluster: Optional[str] = None,
    inference: str = "influence",
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int = 42,
) -> CausalResult:
    """Multiply robust and debiased-ML mediation effects.

    Natural effects of one or several mediators, path-specific effects of
    ordered mediators, and interventional effects with a treatment-induced
    confounder, from their efficient influence functions. Without learners
    the nuisances are logit and linear working models (Stata ``cmed mr``, R
    ``cmedR``); with learners they are cross-fitted (Stata ``cmed dml``, R
    ``causalweight::medDML``, R ``medoutcon``).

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
        Baseline confounders. Text columns and ``'I(x**2)'`` terms are
        expanded.
    effect : {'natural', 'paths', 'interventional'}, optional
        Default ``'natural'``, or ``'interventional'`` when
        ``post_confounders`` is given.
    post_confounders : list of str, optional
        One discrete mediator-outcome confounder that the treatment affects
        (``effect='interventional'`` only).
    outcome_learner : scikit-learn estimator, optional
        Learner of the outcome given mediators and covariates, fitted inside
        each treatment arm. Default: one regression with a treatment term
        (see ``outcome_model``).
    treat_learner : scikit-learn classifier, optional
        Learner of the treatment given covariates, and given mediators and
        covariates. Default: logit.
    confounder_learner : scikit-learn classifier, optional
        Learner of the post-treatment confounder. Default: logit.
    nested_learner : scikit-learn regressor, optional
        Learner of the second regression, of the predicted outcome on the
        covariates. Default: ``outcome_learner``; required when that is a
        classifier, and refused without an ``outcome_learner``.
    n_folds : int, optional
        Cross-fitting folds. Default 5 when a learner is given, else 1 (no
        sample splitting).
    fold_indices : array-like of int, optional
        Fold of every row of ``data`` (0, ..., K-1), in place of ``n_folds``.
    nested_folds : int, default 2
        With an outcome learner, the responses of the nested regression are
        themselves predicted out of fold inside the training rows, with this
        many folds. ``1`` uses in-sample predictions.
    outcome_model : {'linear', 'logit'}, default 'linear'
        Working model of the outcome when no learner is given; ``'logit'``
        needs a 0/1 outcome.
    density : {'treatment', 'mediator'}, default 'treatment'
        Factorization of the score: through ``P(D | M, C)`` (any mediators),
        or through a logit model of one 0/1 mediator (``cmed mr ..., rmpw``).
    interaction : bool, default True
        Treatment x mediator products in the outcome working model. ``False``
        is refused with an ``outcome_learner``, which has no such product.
    treat_by_covariates : bool or list of str, default False
        Treatment x covariate products in the outcome and nested working
        models (``cxd``).
    mediator_by_covariates : bool or list of str, default False
        Mediator x covariate products in the outcome working model and in the
        logit of the treatment given the mediators (``cxm``).
    estimator : {'onestep', 'tmle'}, default 'onestep'
        ``'tmle'`` fluctuates the outcome regression and then the nested
        regression (natural and path-specific effects). Both have the same
        influence function.
    normalize : bool, default False
        Divide each inverse-probability weight by its mean (``medDML``'s
        ``normalized``).
    propensity_bounds : (float, float), optional
        Limits for every fitted probability. Default: ``(0.01, 0.99)`` with
        a ``treat_learner``, none otherwise.
    censor : (float, float), optional
        Pull the weights back to these quantiles inside each arm, e.g.
        ``(0.01, 0.99)`` for ``cmed``'s ``censor(1 99)``.
    censor_quantile : {'centile', 'linear'}, default 'centile'
        Stata's ``centile`` or R's ``quantile`` (``cmedR``).
    weights : str, optional
        Sampling-weight column, used in every fit and average.
    cluster : str, optional
        Cluster column: clustered standard errors, and whole clusters in a
        fold.
    inference : {'influence', 'bootstrap'}, default 'influence'
        ``'influence'`` is the standard deviation of the influence function
        over ``sqrt(n)``. It is exact to first order when all nuisance
        models are right (or learned fast enough); if only some are, the
        estimate is still consistent and ``'bootstrap'``, which refits the
        working models, is the valid choice. Bootstrap needs working models
        (no learner).
    n_boot : int, default 500
    alpha : float, default 0.05
    seed : int, default 42
        Seed of the folds and of the bootstrap.

    Returns
    -------
    CausalResult
        ``detail`` lists ``NIE``, ``NDE``, ``TE``; ``direct``, ``via_M2``,
        ``via_M1``, ..., ``total``; or ``IIE``, ``IDE``, ``OE``.
        ``model_info['po_means']`` holds ``y11``, ``y10`` and ``y00`` (the
        mean outcome with treatment ``a`` and mediators under ``a'``) and
        ``model_info['influence_functions']`` the per-row values.

    Notes
    -----
    Point estimates with working models equal R ``cmedR`` and Stata ``cmed
    mr``, with and without censoring, and the book's multiply robust program
    for interventional effects
    (``tests/reference_parity/test_mediation_cmed_parity.py``). The
    cross-fitted version is checked against known truth and coverage in
    ``tests/test_mediate_mr.py``.

    With three or more confounder levels the level probabilities are
    one-versus-rest logits, rescaled when they sum to more than one.

    References
    ----------
    [@tchetgen2012semiparametric], [@zhou2022semiparametric],
    [@farbmacher2022causal], [@zheng2012targeted], [@diaz2021nonparametric],
    [@wodtke2026causal]

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 2000
    >>> x = rng.normal(size=n)
    >>> d = (0.5 * x + rng.logistic(size=n) > 0).astype(int)
    >>> m1 = 0.5 * d + 0.3 * x + rng.normal(size=n)
    >>> m2 = 0.4 * d + 0.2 * x + rng.normal(size=n)
    >>> y = 0.3 * d + 0.5 * m1 + 0.5 * m2 + 0.2 * x + rng.normal(size=n)
    >>> df = pd.DataFrame({"y": y, "d": d, "m1": m1, "m2": m2, "x": x})
    >>> r = sp.mediate_mr(df, "y", "d", ["m1", "m2"], ["x"])
    >>> bool(abs(r.model_info["effects"]["NIE"] - 0.45) < 0.1)
    True

    Debiased machine learning: cross-fitted learners.

    >>> from sklearn.linear_model import LassoCV, LogisticRegression
    >>> ml = sp.mediate_mr(df, "y", "d", ["m1", "m2"], ["x"],
    ...                    outcome_learner=LassoCV(cv=3),
    ...                    treat_learner=LogisticRegression(), n_folds=3)
    >>> bool(abs(ml.model_info["effects"]["NDE"] - 0.3) < 0.15)
    True
    """
    has_l = bool(post_confounders)
    effect = effect or ("interventional" if has_l else "natural")
    effect = mc.check_choice(
        effect, ("natural", "paths", "interventional"), "effect", _FN
    )
    density = mc.check_choice(density, ("treatment", "mediator"), "density", _FN)
    estimator = mc.check_choice(estimator, ("onestep", "tmle"), "estimator", _FN)
    inference = mc.check_choice(inference, ("influence", "bootstrap"), "inference", _FN)
    outcome_model = mc.check_choice(
        outcome_model, ("linear", "logit"), "outcome_model", _FN
    )
    limits = mc.check_censor(censor, censor_quantile, _FN)
    if has_l != (effect == "interventional"):
        raise MethodIncompatibility(
            f"{_FN}: post_confounders and effect='interventional' go together.",
            recovery_hint="Natural and path-specific effects are not identified "
            "with a treatment-induced confounder; interventional effects need "
            "post_confounders=['L'].",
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
    learners = [outcome_learner, treat_learner, confounder_learner]
    any_learner = any(v is not None for v in learners)
    _check_options(
        md, effect, density, estimator, inference, outcome_model, any_learner
    )
    if confounder_learner is not None and effect != "interventional":
        raise MethodIncompatibility(
            f"{_FN}: confounder_learner has nothing to fit for effect={effect!r}.",
            recovery_hint="Drop it, or name the treatment-induced confounder in "
            "post_confounders=.",
        )
    if nested_learner is not None and outcome_learner is None:
        raise MethodIncompatibility(
            f"{_FN}: nested_learner needs an outcome_learner; the working models "
            "use least squares (or a logit) for the nested regression.",
            recovery_hint="Pass outcome_learner= as well, or drop nested_learner.",
        )
    if outcome_learner is not None:
        inter = effect == "interventional"
        mc.refuse_unused(
            _FN,
            "with an outcome_learner, which is fitted arm by arm on the plain columns",
            {
                "interaction=False": not interaction,
                "treat_by_covariates": bool(treat_by_covariates)
                and not (inter and confounder_learner is None),
                "mediator_by_covariates": bool(mediator_by_covariates) and inter,
            },
        )
    if (treat_learner is not None or confounder_learner is not None) and (
        md.C.shape[1] == 0
    ):
        raise MethodIncompatibility(
            f"{_FN}: a treatment learner needs covariates.",
            recovery_hint="Pass covariates=, or drop treat_learner.",
        )
    nested_learner = nu.nested_default(outcome_learner, nested_learner, _FN)
    if propensity_bounds is None and treat_learner is not None:
        propensity_bounds = (0.01, 0.99)
    if propensity_bounds is not None:
        lo, hi = propensity_bounds
        if not 0 < lo < hi < 1:
            raise MethodIncompatibility(
                f"{_FN}: propensity_bounds must satisfy 0 < low < high < 1.",
                diagnostics={"propensity_bounds": list(propensity_bounds)},
            )
    if int(nested_folds) < 1:
        raise MethodIncompatibility(f"{_FN}: nested_folds must be at least 1.")
    folds = nu.resolve_folds(
        md, len(data), n_folds, fold_indices, any_learner, seed, _FN
    )
    plan = nu.Plan(
        fn=_FN,
        interaction=bool(interaction),
        cxd=mc.pick(treat_by_covariates, md.c_names, "treat_by_covariates", _FN),
        cxm=mc.pick(mediator_by_covariates, md.c_names, "mediator_by_covariates", _FN),
        outcome_model=outcome_model,
        outcome_learner=outcome_learner,
        treat_learner=treat_learner,
        confounder_learner=confounder_learner,
        nested_learner=nested_learner,
        bounds=propensity_bounds,
        nested_folds=int(nested_folds),
        folds=folds,
        seed=int(seed),
    )
    opts = _Opts(effect, density, estimator, limits, censor_quantile, bool(normalize))
    keep: Dict[str, Any] = {}
    est, phi = _estimate(md, plan, opts, keep)
    names = list(est)
    eff = np.array([est[k] for k in names])
    info: Dict[str, Any] = {"n_dropped": md.n_dropped}
    if inference == "influence":
        cov = mc.influence_cov(phi, md.cluster)
        detail = mc.effect_table(names, eff, alpha, cov=cov)
    else:
        draws, failed = mc.bootstrap_draws(
            md,
            lambda b: _estimate(b, plan, opts, {})[0],
            names,
            n_boot=n_boot,
            seed=seed,
            function=_FN,
        )
        cov = np.atleast_2d(np.cov(draws, rowvar=False))
        detail = mc.effect_table(names, eff, alpha, draws=draws)
        info.update(n_boot=int(n_boot), n_boot_failed=failed)
    info.update(
        estimator=estimator,
        effect=effect,
        density=density,
        mediators=[[md.m_names[j] for j in b] for b in md.blocks],
        post_confounders=md.l_names,
        learners={
            name: None if v is None else type(v).__name__
            for name, v in zip(("outcome", "treatment", "confounder"), learners)
        },
        n_folds=1 if folds is None else int(len(np.unique(folds))),
        normalize=bool(normalize),
        propensity_bounds=propensity_bounds,
        censor=limits,
        inference=inference,
        vcov_effects=pd.DataFrame(cov, index=names, columns=names),
        influence_functions=pd.DataFrame(
            phi, index=data.index[md.index], columns=names
        ),
        **keep,
    )
    headline = {"paths": "total", "interventional": "IIE"}.get(effect, "NIE")
    result = mc.make_result(
        detail,
        headline,
        method=(
            "Debiased machine learning mediation analysis"
            if any_learner
            else "Multiply robust mediation analysis"
        ),
        estimand=headline if headline != "total" else "Total effect (paths in detail)",
        alpha=alpha,
        n_obs=md.n,
        model_info=info,
        citation_key="mediate_mr",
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
            "learners": info["learners"],
            "n_folds": info["n_folds"],
            "outcome_model": outcome_model,
            "density": density,
            "interaction": bool(interaction),
            "estimator": estimator,
            "normalize": bool(normalize),
            "censor": limits,
            "weights": weights,
            "cluster": cluster,
            "inference": inference,
            "alpha": alpha,
            "seed": seed,
        },
    )


def _check_options(
    md: mc.MedData,
    effect: str,
    density: str,
    estimator: str,
    inference: str,
    outcome_model: str,
    any_learner: bool,
) -> None:
    """Combinations that have no estimator."""
    if outcome_model == "logit" and not np.isin(md.y, (0.0, 1.0)).all():
        raise MethodIncompatibility(
            f"{_FN}: outcome_model='logit' needs a 0/1 outcome.",
            recovery_hint="Use outcome_model='linear'.",
        )
    if density == "mediator" and (
        effect != "natural"
        or md.M.shape[1] != 1
        or not np.isin(md.M, (0.0, 1.0)).all()
        or any_learner
    ):
        raise MethodIncompatibility(
            f"{_FN}: density='mediator' is for natural effects through one 0/1 "
            "mediator with working models.",
            recovery_hint="Use density='treatment', which takes any mediators.",
        )
    if effect == "interventional":
        if md.L.shape[1] != 1 or len(np.unique(md.L)) > 12:
            raise MethodIncompatibility(
                f"{_FN}: interventional effects need one discrete post-treatment "
                "confounder with at most 12 levels.",
                recovery_hint="Combine or coarsen the confounders, or use "
                "sp.mediate_linear, which takes several continuous ones.",
            )
        if len(np.unique(md.L)) < 2:
            raise MethodIncompatibility(
                f"{_FN}: the post-treatment confounder does not vary.",
                recovery_hint="Drop it and use effect='natural'.",
            )
        if estimator == "tmle":
            raise MethodIncompatibility(
                f"{_FN}: estimator='tmle' covers natural and path-specific " "effects.",
                recovery_hint="Use estimator='onestep' for interventional effects.",
            )
    if inference == "bootstrap" and any_learner:
        raise MethodIncompatibility(
            f"{_FN}: the bootstrap refits working models; with learners use the "
            "influence-function standard errors.",
            recovery_hint="Use inference='influence'.",
        )


CausalResult._CITATIONS["mediate_mr"] = (
    "@article{tchetgen2012semiparametric,\n"
    "  title={Semiparametric Theory for Causal Mediation Analysis: "
    "Efficiency Bounds, Multiple Robustness and Sensitivity Analysis},\n"
    "  author={{Tchetgen Tchetgen}, Eric J. and Shpitser, Ilya},\n"
    "  journal={The Annals of Statistics},\n"
    "  volume={40},\n"
    "  number={3},\n"
    "  pages={1816--1845},\n"
    "  year={2012},\n"
    "  doi={10.1214/12-AOS990}\n"
    "}"
)
