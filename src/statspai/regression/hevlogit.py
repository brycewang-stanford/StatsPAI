"""``sp.hevlogit``: the heteroskedastic extreme-value choice model."""

from __future__ import annotations

import functools
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._deferred import stats
from ..core._call_record import records_call
from ..core.results import EconometricResults
from ..exceptions import ConvergenceWarning, DataInsufficient, MethodIncompatibility
from ._choice_data import ChoiceData, prepare_choice, to_cube
from ._hev_likelihood import MIN_RATIO, HevProblem, bind, hev_probabilities
from ._ml_engine import (
    check_enough,
    likelihood_result,
    ml_covariance,
    newton_maximise,
    warn_not_converged,
)
from .multinomial import _parse_inputs

__all__ = ["hevlogit"]


def _predict_hev(
    beta: np.ndarray,
    scale: np.ndarray,
    state: Dict[str, Any],
    laguerre: Optional[int],
    fitted: pd.Series,
    data: Optional[pd.DataFrame] = None,
) -> pd.Series:
    """Choice probabilities, one per row of ``data`` (long format)."""
    if data is None:
        return fitted.copy()
    from ..exceptions import ColumnNotFound
    from ._choice_design import build_choice_columns

    group, alt = state["group"], state["alt"]
    need = list(dict.fromkeys([group, alt, *state["alt_vars"], *state["case_vars"]]))
    missing = [c for c in need if c not in data.columns]
    if missing:
        raise ColumnNotFound.from_missing(
            missing, list(data.columns), context="hevlogit predict"
        )
    position = {lev: j for j, lev in enumerate(state["levels"])}
    ok = data[need].notna().all(axis=1)
    frame = data.loc[ok.to_numpy()]
    unseen = sorted(set(frame[alt]) - set(position), key=str)
    if unseen:
        raise MethodIncompatibility(
            f"hevlogit predict: alternative(s) {unseen} were not in the "
            "estimation sample, so they have no constant and no scale.",
            recovery_hint=f"The fitted alternatives are {list(position)}.",
        )
    if frame.duplicated([group, alt]).any():
        raise MethodIncompatibility(
            "hevlogit predict: an alternative appears twice within a case.",
            recovery_hint="Each case needs one row per alternative.",
        )
    if not ok.all():
        warnings.warn(
            f"hevlogit predict: {int((~ok).sum())} row(s) with a missing "
            "value get a missing prediction.",
            UserWarning,
            stacklevel=2,
        )
    out = np.full(len(data), np.nan)
    if len(frame):
        X, _ = build_choice_columns(frame, state)
        case = pd.factorize(frame[group])[0]
        a = frame[alt].map(position).to_numpy()
        n, J = int(case.max()) + 1, len(position)
        present = np.zeros((n, J), bool)
        present[case, a] = True
        V = to_cube(X, case, a, n, J) @ beta
        out[ok.to_numpy()] = hev_probabilities(V, present, scale, laguerre)[case, a]
    return pd.Series(out, index=data.index)


def _at_boundary(scales: np.ndarray) -> bool:
    """One error (nearly) vanishes next to another; the base scale is 1."""
    low, high = min(1.0, float(scales.min())), max(1.0, float(scales.max()))
    return low < 2.0 * MIN_RATIO * high


def _fit(
    cd: ChoiceData, laguerre: Optional[int], maxiter: int, tol: float
) -> Tuple[Any, float, List[int]]:
    from ._score_models import clogit_derivatives

    K = cd.X.shape[2]
    homo = newton_maximise(
        lambda b: clogit_derivatives(b, cd.X, cd.present, cd.chosen),
        np.zeros(K),
        who="hevlogit",
    )
    base = cd.levels.index(cd.state["base"])
    free = [j for j in range(len(cd.levels)) if j != base]
    problem = HevProblem(cd.X, cd.present, cd.chosen, free, laguerre)
    start = np.r_[homo.theta, np.ones(len(free))]
    fit = newton_maximise(
        bind(problem),
        start,
        maxiter=maxiter,
        tol=tol,
        who="hevlogit",
        boundary=lambda theta: _at_boundary(theta[K:]),
    )
    return fit, homo.ll, free


@records_call("hevlogit")
@accepts_aliases(covariates="x", robust="vce")
def hevlogit(
    formula: Optional[str] = None,
    data: Optional[pd.DataFrame] = None,
    y: Optional[str] = None,
    x: Optional[List[str]] = None,
    group: Optional[str] = None,
    alt: Optional[str] = None,
    case_vars: Optional[List[str]] = None,
    base: Any = None,
    alt_constants: bool = True,
    n_points: Optional[int] = None,
    vce: Optional[str] = None,
    cluster: Optional[str] = None,
    maxiter: int = 200,
    tol: float = 1e-8,
    alpha: float = 0.05,
) -> EconometricResults:
    """
    Heteroskedastic logit: a choice model with one error scale per alternative.

    The errors of the conditional logit keep their Gumbel distribution but
    each alternative has its own scale (Bhat's heteroskedastic extreme-value
    model). The scale of the base alternative is one. Equivalent to R
    ``mlogit(choice ~ x | z, heterosc = TRUE)``.

    Parameters
    ----------
    formula : str, optional
        ``"choice ~ price + time"``, the alternative-specific variables; or
        give ``y`` and ``x``.
    data : pd.DataFrame
        Long format, one row per case and alternative.
    y : str, optional
        1 for the chosen alternative, 0 for the others.
    x : list of str, optional
        Alternative-specific variables.
    group : str
        Case identifier.
    alt : str
        Alternative identifier.
    case_vars : list of str, optional
        Variables constant within a case; each gets one coefficient per
        non-base alternative.
    base : optional
        Base alternative: no constant, scale one. Default: the first in sort
        order.
    alt_constants : bool, default True
        Alternative-specific constants.
    n_points : int, optional
        Default: a quadrature rule accurate to about 1e-12. A number asks for
        that many Gauss-Laguerre points instead; ``n_points=40`` is what R
        ``mlogit`` uses.
    vce : {None, 'nonrobust', 'opg', 'robust', 'cluster'}, optional
        The case is the unit of the sandwich. ``None``: observed information.
        ``'opg'`` inverts the outer product of the scores of the cases, which
        is what R ``mlogit(heterosc = TRUE)`` reports.
    cluster : str, optional
        Cluster variable; cases must be nested in the clusters.
    maxiter : int, default 200
    tol : float, default 1e-8
        Newton stops at ``g' (-H)^{-1} g < tol``, then takes up to three
        further steps.
    alpha : float, default 0.05

    Returns
    -------
    EconometricResults
        The coefficients followed by one ``scale:<alternative>`` per non-base
        alternative (on the natural scale, as in R). ``model_info`` holds the
        likelihood-ratio test of equal scales (``lr_homoskedastic``, its
        ``lr_homoskedastic_df`` and ``lr_homoskedastic_pvalue``).
        ``predicted_probs`` and ``predict(data=...)`` give the choice
        probabilities.

    Notes
    -----
    A scale is compared with one, not with zero: the printed z statistic of a
    ``scale:`` row answers a question nobody asks, and the hypothesis of
    interest is ``sp.test(fit, "scale:b = 1")`` or the likelihood-ratio test
    above. Unlike the conditional logit the model does not have the
    independence of irrelevant alternatives property. A fit whose scale runs
    to zero has no interior maximum; it ends in an error or in a
    non-convergence warning.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(3)
    >>> n = 800
    >>> d = pd.DataFrame({"id": np.repeat(np.arange(n), 3),
    ...                   "mode": np.tile(["bus", "car", "train"], n),
    ...                   "cost": rng.normal(size=3 * n)})
    >>> scale = np.tile([1.0, 2.0, 1.0], n)
    >>> u = -1.0 * d.cost + scale * rng.gumbel(size=3 * n)
    >>> d["choice"] = (u == u.groupby(d.id).transform("max")).astype(int)
    >>> fit = sp.hevlogit("choice ~ cost", data=d, group="id", alt="mode")
    >>> list(fit.params.index[-2:])
    ['scale:car', 'scale:train']
    >>> bool(fit.params["scale:car"] > 1.3)
    True

    References
    ----------
    [@bhat1995heteroscedastic], [@train2009discrete]
    """
    if data is None or group is None or alt is None:
        raise MethodIncompatibility(
            "hevlogit: data=, group= (the case) and alt= (the alternative) are "
            "required.",
            recovery_hint="The data are in long form, one row per case and "
            "alternative.",
        )
    if n_points is not None and not 2 <= int(n_points) <= 150:
        raise MethodIncompatibility(
            f"hevlogit: n_points={n_points!r} is out of range.",
            recovery_hint="Use 2 to 150 points, or None for the accurate rule.",
        )
    from ..core._vcov_spec import parse_se_request
    from ._count_vce import opg_vcov, split_opg_request

    kind, is_opg = split_opg_request(vce, cluster, None, "hevlogit")
    req = parse_se_request(
        kind, cluster, function="hevlogit", supported=("nonrobust", "robust", "cluster")
    )
    from ..core.utils import refuse_no_intercept

    if alt_constants:
        refuse_no_intercept(
            formula,
            "hevlogit",
            "Pass alt_constants=False to leave out the constants of the "
            "alternatives.",
        )
    names: List[str]
    if formula is not None and formula.split("~", 1)[-1].strip() in ("", "1"):
        y_name, names = formula.split("~", 1)[0].strip(), []
    else:
        y_name, names = _parse_inputs(formula, data, y, x)
    cd = prepare_choice(
        data,
        y_name,
        names,
        group,
        alt,
        case_vars,
        base,
        alt_constants,
        req.cluster,
        "hevlogit",
    )
    n, J, K = cd.X.shape
    if J < 3:
        raise DataInsufficient(
            "hevlogit: with two alternatives only the sum of the two error "
            "variances matters, so a second scale is not identified.",
            recovery_hint="Use sp.clogit.",
        )
    check_enough(n, K + J - 1, "hevlogit", "cases")
    laguerre = None if n_points is None else int(n_points)
    fit, ll_homo, free = _fit(cd, laguerre, maxiter, tol)
    beta, scale = fit.theta[:K], np.ones(J)
    scale[free] = fit.theta[K:]
    at_boundary = not fit.converged and _at_boundary(fit.theta[K:])
    if at_boundary:
        small = cd.levels[int(np.argmin(scale))]
        warnings.warn(
            f"hevlogit: the likelihood keeps rising as the error scale of "
            f"{small!r} goes to zero relative to the largest one "
            f"({scale.min():.3g} against {scale.max():.3g}): there is no interior "
            "maximum. The values reported are where the search stopped, without "
            "standard errors. Use another base or a simpler error structure "
            "(sp.clogit, sp.nlogit), or test the scales with sp.score_test.",
            ConvergenceWarning,
            stacklevel=2,
        )
        V = np.full((fit.theta.size, fit.theta.size), np.nan)
    else:
        if not fit.converged:
            warn_not_converged("hevlogit", fit.n_iter)
        if is_opg:
            V = opg_vcov(fit.scores, "hevlogit")
        else:
            V = ml_covariance(fit, req.kind, cd.clusters, "hevlogit")
    prob = hev_probabilities(cd.X @ beta, cd.present, scale, laguerre)
    prob_rows = pd.Series(prob[cd.case_code, cd.alt_code], index=cd.frame.index)
    lr = 2.0 * (fit.ll - ll_homo)
    info: Dict[str, Any] = {
        "model_type": "Heteroskedastic Logit",
        "method": "MLE (heteroskedastic extreme value)",
        "quadrature": "trapezoid" if laguerre is None else f"laguerre({laguerre})",
        "group_var": group,
        "n_cases": n,
        "n_groups": n,
        "n_rows": len(cd.frame),
        "base_alternative": cd.state["base"],
        "alternatives": list(cd.levels),
        "ll_homoskedastic": float(ll_homo),
        "lr_homoskedastic": float(lr),
        "lr_homoskedastic_df": len(free),
        "lr_homoskedastic_pvalue": float(stats.chi2.sf(max(lr, 0.0), len(free))),
        "converged": fit.converged,
        "at_boundary": at_boundary,
        "n_iter": fit.n_iter,
        "iterations": fit.n_iter,
        "robust": (
            "opg"
            if is_opg
            else req.kind if req.cluster is None else f"cluster({req.cluster})"
        ),
    }
    result = likelihood_result(
        names=cd.names + [f"scale:{cd.levels[j]}" for j in free],
        theta=fit.theta,
        vcov=V,
        model_info=info,
        data_info={
            "dependent_var": y_name,
            "n_obs": len(cd.frame),
            "nobs": len(cd.frame),
            "df_resid": n - fit.theta.size,
            "fitted_values": prob_rows.to_numpy(),
            "sample_index": cd.frame.index,
        },
        ll=fit.ll,
        # every alternative equally likely
        ll_null=float(-np.log(cd.present.sum(axis=1)).sum()),
        df_lr=fit.theta.size,
        n_params=fit.theta.size,
        n_bic=n,
        alpha=alpha,
        extra_diagnostics={
            "n_obs": len(cd.frame),
            "n_groups": n,
            "LR test of equal scales": float(lr),
        },
    )
    setattr(result, "predicted_probs", prob_rows)
    setattr(
        result,
        "predict",
        functools.partial(
            _predict_hev, beta, scale, dict(cd.state), laguerre, prob_rows
        ),
    )
    return result
