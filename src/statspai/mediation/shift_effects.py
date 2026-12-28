"""Mediation of an incremental propensity score intervention.

The intervention multiplies every unit's odds of treatment by ``delta``
([@kennedy2019nonparametric]). Its effect on the mean outcome splits into a
part through the mediators and a part that bypasses them
([@diaz2020causal]), without cross-world counterfactuals, and without the
positivity assumption: units certain to be treated, or not, keep their
treatment.

With ``g(w) = P(A=1 | W=w)``, ``e(z, w) = P(A=1 | Z=z, W=w)``,
``m(a, z, w) = E[Y | a, z, w]``, ``phi(w) = E[m(1,Z,w) - m(0,Z,w) | W=w]`` and
``g_d = d g / (d g + 1 - g)``, the mean outcome when the treatment is drawn
from ``g_d`` and the mediators keep their observed values has the efficient
influence function ::

    g_d(A | W) / e(A | Z, W) {Y - m(A, Z, W)}
  + d phi(W) {A - g(W)} / {d g(W) + 1 - g(W)}^2
  + sum_a g_d(a | W) m(a, Z, W)  -  psi(d)

and the mean outcome when the mediators respond as well has that of
[@kennedy2019nonparametric].
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .._input_validation import weight_rule
from ..core._covariates import expands_categorical_covariates as _expands_categorical
from ..core.results import CausalResult
from ..exceptions import MethodIncompatibility
from . import _med_core as mc
from . import _nuisance as nu

__all__ = ["mediate_shift"]

_FN = "mediate_shift"


def _smooth(
    md: mc.MedData, pl: nu.Plan, response: Any, at: Optional[np.ndarray] = None
) -> np.ndarray:
    """Regression of ``response(k)`` on the covariates, all rows."""
    out = np.empty(md.n)
    X = nu.cons(md.C)
    for k, (tr, te) in enumerate(pl.splits(md.n)):
        r = response(k)
        if pl.nested_learner is None:
            out[te] = X[te] @ mc.wls(X[tr], r, md.w[tr])
        else:
            mod = nu.fit_learner(pl.nested_learner, md.C[tr], r, md.w[tr])
            out[te] = nu.predict_learner(mod, md.C[te], False)
    return out


def _fold_mean_one(v: np.ndarray, md: mc.MedData, pl: nu.Plan) -> np.ndarray:
    out = v.copy()
    for _, te in pl.splits(md.n):
        out[te] = v[te] / mc.wmean(v[te], md.w[te])
    return out


def _scores(
    md: mc.MedData, pl: nu.Plan, deltas: np.ndarray, normalize: bool
) -> List[Dict[str, np.ndarray]]:
    """Uncentred influence values of the two shifted means, per delta."""
    a, C = md.d, md.C
    g = nu.held_out(md, pl, nu.prob(md, C, pl, learner=pl.treat_learner))
    X = np.column_stack([md.M, C, mc.products(md.M, C[:, pl.cxm])])
    e = nu.held_out(md, pl, nu.prob(md, X, pl, learner=pl.treat_learner))
    eps = 1e-12
    e = np.clip(e, eps, 1 - eps)
    mu = nu.Outcome(md, md.M, pl)
    p1, p0 = mu(1.0), mu(0.0)
    m1, m0 = nu.held_out(md, pl, p1), nu.held_out(md, pl, p0)
    phi = _smooth(md, pl, lambda k: mu.training(k, 1.0, p1) - mu.training(k, 0.0, p0))
    tot = nu.Outcome(md, np.zeros((md.n, 0)), pl)
    q1 = nu.held_out(md, pl, tot(1.0))
    q0 = nu.held_out(md, pl, tot(0.0))
    out = []
    for dl in deltas:
        den = dl * g + 1 - g
        gd = dl * g / den
        w = np.where(a == 1, gd / e, (1 - gd) / (1 - e))
        if normalize:
            w = _fold_mean_one(w, md, pl)
        direct = (
            w * (md.y - np.where(a == 1, m1, m0))
            + dl * phi * (a - g) / den**2
            + gd * m1
            + (1 - gd) * m0
        )
        total = (
            np.where(a == 1, dl, 1.0) / den * (md.y - np.where(a == 1, q1, q0))
            + dl * (q1 - q0) * (a - g) / den**2
            + gd * q1
            + (1 - gd) * q0
        )
        out.append({"fixed": direct, "both": total})
    return out


@_expands_categorical("covariates")
@weight_rule("mediate_shift", rows=("fold_indices",))
def mediate_shift(
    data: pd.DataFrame,
    y: str,
    treat: str,
    mediators: mc.Mediators,
    covariates: List[str],
    delta: Union[float, Sequence[float]] = 2.0,
    outcome_learner: Any = None,
    treat_learner: Any = None,
    nested_learner: Any = None,
    n_folds: Optional[int] = None,
    fold_indices: Any = None,
    nested_folds: int = 2,
    outcome_model: str = "linear",
    interaction: bool = True,
    mediator_by_covariates: mc.BoolOrList = False,
    normalize: bool = False,
    weights: Optional[str] = None,
    cluster: Optional[str] = None,
    alpha: float = 0.05,
    seed: int = 42,
) -> CausalResult:
    """Direct and indirect effects of shifting the odds of treatment.

    The population intervention effect of multiplying everyone's odds of
    treatment by ``delta``, split into the part through the mediators and
    the rest (R ``medshift``). No unit is forced to a treatment it never
    takes, so positivity is not needed, and the decomposition holds with no
    cross-world assumption.

    Parameters
    ----------
    data : pd.DataFrame
    y : str
        Outcome.
    treat : str
        Binary treatment (0/1).
    mediators : str or sequence of str
        The mediator(s), taken as one set.
    covariates : list of str
        Baseline confounders.
    delta : float or sequence of float, default 2.0
        Odds multipliers. Above one raises the treatment probability, below
        one lowers it, one leaves the world as observed.
    outcome_learner : scikit-learn estimator, optional
        Learner of the outcome, fitted inside each arm. Default: one
        regression with a treatment term.
    treat_learner : scikit-learn classifier, optional
        Learner of the treatment given covariates, and given mediators and
        covariates. Default: logit.
    nested_learner : scikit-learn regressor, optional
        Learner of the regression of ``m(1,Z,W) - m(0,Z,W)`` on the
        covariates. Default: ``outcome_learner``, or least squares.
    n_folds : int, optional
        Cross-fitting folds: 5 with a learner, 1 without, by default.
    fold_indices : array-like of int, optional
        Fold of every row of ``data``, in place of ``n_folds``.
    nested_folds : int, default 2
        Inner folds for the response of the nested regression.
    outcome_model : {'linear', 'logit'}, default 'linear'
        Working model when no outcome learner is given.
    interaction : bool, default True
        Treatment x mediator products in the outcome working model.
    mediator_by_covariates : bool or list of str, default False
        Mediator x covariate products in the working models.
    normalize : bool, default False
        Divide the density ratios by their mean inside each fold, as R
        ``medshift`` does.
    weights : str, optional
        Sampling-weight column.
    cluster : str, optional
        Cluster column for the standard errors and the folds.
    alpha : float, default 0.05
    seed : int, default 42

    Returns
    -------
    CausalResult
        ``detail`` has one row per ``delta`` and effect: ``direct`` (shift
        the treatment, mediators as observed, minus the observed mean),
        ``indirect`` (let the mediators respond as well) and ``total``.
        ``model_info['means']`` holds the two shifted means with standard
        errors. The headline estimate is the first ``indirect``.

    Notes
    -----
    [@diaz2020causal] define the effects as observed minus shifted; here the
    sign is shifted minus observed, so ``total`` is the effect of carrying
    out the shift.

    The shifted mean with fixed mediators equals R ``medshift``'s one-step
    estimate with GLM learners on the same folds
    (``tests/reference_parity/test_mediation_dml_parity.py``). Truth and
    coverage are checked in ``tests/test_mediate_mr.py``.

    References
    ----------
    [@diaz2020causal], [@kennedy2019nonparametric]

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
    >>> r = sp.mediate_shift(df, "y", "d", "m", ["x"], delta=[0.5, 2, 5])
    >>> list(r.detail["effect"][:3])
    ['direct', 'indirect', 'total']
    """
    deltas = np.atleast_1d(np.asarray(delta, dtype=float))
    if deltas.ndim != 1 or not (np.isfinite(deltas) & (deltas > 0)).all():
        raise MethodIncompatibility(
            f"{_FN}: delta must hold positive odds multipliers, got {delta!r}.",
            recovery_hint="delta=2 doubles the odds of treatment.",
        )
    outcome_model = mc.check_choice(
        outcome_model, ("linear", "logit"), "outcome_model", _FN
    )
    if not covariates:
        raise MethodIncompatibility(
            f"{_FN}: at least one covariate is needed to model the treatment.",
            recovery_hint="In a randomized trial, pass the baseline covariates.",
        )
    md = mc.read_data(
        data,
        function=_FN,
        y=y,
        treat=treat,
        mediators=mediators,
        covariates=covariates,
        weights=weights,
        cluster=cluster,
    )
    if outcome_model == "logit" and not np.isin(md.y, (0.0, 1.0)).all():
        raise MethodIncompatibility(
            f"{_FN}: outcome_model='logit' needs a 0/1 outcome.",
            recovery_hint="Use outcome_model='linear'.",
        )
    any_learner = outcome_learner is not None or treat_learner is not None
    if not any_learner:
        mc.refuse_unused(
            _FN,
            "without an outcome_learner or a treat_learner",
            {"nested_learner": nested_learner is not None},
        )
    if outcome_learner is not None:
        mc.refuse_unused(
            _FN,
            "with an outcome_learner, which is fitted arm by arm",
            {"interaction=False": not interaction},
        )
    nested_learner = nu.nested_default(outcome_learner, nested_learner, _FN)
    folds = nu.resolve_folds(
        md, len(data), n_folds, fold_indices, any_learner, seed, _FN
    )
    plan = nu.Plan(
        fn=_FN,
        interaction=bool(interaction),
        cxd=[],
        cxm=mc.pick(mediator_by_covariates, md.c_names, "mediator_by_covariates", _FN),
        outcome_model=outcome_model,
        outcome_learner=outcome_learner,
        treat_learner=treat_learner,
        confounder_learner=None,
        nested_learner=nested_learner,
        bounds=(0.001, 0.999) if treat_learner is not None else None,
        nested_folds=int(nested_folds),
        folds=folds,
        seed=int(seed),
    )
    natural = mc.wmean(md.y, md.w)
    d0 = (md.y - natural) * md.w
    names = ["direct", "indirect", "total"]
    tables, phis, means = [], [], []
    for dl, s in zip(deltas, _scores(md, plan, deltas, bool(normalize))):
        fixed, both = mc.wmean(s["fixed"], md.w), mc.wmean(s["both"], md.w)
        df, db = (s["fixed"] - fixed) * md.w, (s["both"] - both) * md.w
        phi = np.column_stack([df - d0, db - df, db - d0])
        est = np.array([fixed - natural, both - fixed, both - natural])
        tab = mc.effect_table(names, est, alpha, cov=mc.influence_cov(phi, md.cluster))
        tab.insert(0, "delta", dl)
        tables.append(tab)
        phis.append(phi)
        se = np.sqrt(np.diag(mc.influence_cov(np.column_stack([df, db]), md.cluster)))
        means.append(
            {
                "delta": dl,
                "mediators_observed": fixed,
                "se_mediators_observed": se[0],
                "mediators_respond": both,
                "se_mediators_respond": se[1],
            }
        )
    detail = pd.concat(tables, ignore_index=True)
    first = tables[0].set_index("effect").loc["indirect"]
    result = CausalResult(
        method="Mediation of an incremental propensity score intervention",
        estimand=f"Indirect effect of multiplying the treatment odds by {deltas[0]:g}",
        estimate=float(first["estimate"]),
        se=float(first["se"]),
        pvalue=float(first["pvalue"]),
        ci=(float(first["ci_lower"]), float(first["ci_upper"])),
        alpha=alpha,
        n_obs=md.n,
        detail=detail,
        model_info={
            "delta": deltas.tolist(),
            "natural_mean": natural,
            "means": pd.DataFrame(means),
            "mediators": md.m_names,
            "n_folds": 1 if folds is None else int(len(np.unique(folds))),
            "normalize": bool(normalize),
            "n_dropped": md.n_dropped,
            "influence_functions": dict(zip(deltas.tolist(), phis)),
        },
        _citation_key="mediate_shift",
    )
    return mc.provenance(
        result,
        data,
        _FN,
        {
            "y": y,
            "treat": treat,
            "mediators": mediators,
            "covariates": list(covariates),
            "delta": deltas.tolist(),
            "n_folds": n_folds,
            "outcome_model": outcome_model,
            "interaction": bool(interaction),
            "normalize": bool(normalize),
            "weights": weights,
            "cluster": cluster,
            "alpha": alpha,
            "seed": seed,
        },
    )


CausalResult._CITATIONS["mediate_shift"] = (
    "@article{diaz2020causal,\n"
    "  title={Causal Mediation Analysis for Stochastic Interventions},\n"
    "  author={D{\\'i}az, Iv{\\'a}n and Hejazi, Nima S.},\n"
    "  journal={Journal of the Royal Statistical Society: Series B "
    "(Statistical Methodology)},\n"
    "  volume={82},\n"
    "  number={3},\n"
    "  pages={661--683},\n"
    "  year={2020},\n"
    "  doi={10.1111/rssb.12362}\n"
    "}"
)
