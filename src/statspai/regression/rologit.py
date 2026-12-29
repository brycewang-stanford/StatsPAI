"""``sp.rologit``: the rank-ordered (exploded) logit."""

from __future__ import annotations

import functools
import warnings
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from ..core._call_record import records_call
from ..core._linalg import matrix_rank as _matrix_rank
from ..core.results import EconometricResults
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._ml_engine import (
    check_enough,
    group_constant,
    likelihood_result,
    ml_covariance,
    newton_maximise,
    warn_not_converged,
)
from ._rank_likelihood import build_rank_data, rank_derivatives
from .multinomial import _parse_inputs

__all__ = ["rologit"]

_TIES = ("exact", "efron", "breslow", "none")


@records_call("rologit")
@accepts_aliases(covariates="x", robust="vce")
def rologit(
    formula: Optional[str] = None,
    data: Optional[pd.DataFrame] = None,
    y: Optional[str] = None,
    x: Optional[List[str]] = None,
    group: Optional[str] = None,
    ties: str = "exact",
    reverse: bool = False,
    incomplete: Optional[float] = 0,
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
    Rank-ordered logit for rankings of alternatives, ties included.

    Each case ranks its alternatives; the ranking is read as a sequence of
    choices from the alternatives still unranked (the exploded logit).
    Equivalent to Stata's ``rologit y x, group(id)`` / ``cmrologit``. With
    one preferred alternative and ``incomplete`` for the others it is
    :func:`sp.clogit`.

    Parameters
    ----------
    formula : str, optional
        ``"rank ~ price + quality"``; or give ``y`` and ``x``.
    data : pd.DataFrame
        Long format: one row per case and alternative.
    y : str, optional
        The rank variable. The **highest** value is the most preferred
        alternative, as in Stata; use ``reverse=True`` when 1 is the best.
        Equal values within a case are ties.
    x : list of str, optional
        Regressors that vary over the alternatives.
    group : str
        Case identifier.
    ties : {'exact', 'efron', 'breslow', 'none'}, default 'exact'
        Likelihood of tied ranks. ``'exact'`` is the probability that the
        tied alternatives are ranked above the lower ones in any order
        (Stata's default ``exactm``), ``'efron'`` and ``'breslow'`` its
        approximations, ``'none'`` refuses data with ties.
    reverse : bool, default False
        The lowest value is the most preferred.
    incomplete : float or None, default 0
        Value of ``y`` for the alternatives a case did not rank: they are
        known only to be below every ranked one. ``None``: every value is a
        rank.
    alt : str, optional
        Alternative identifier; adds alternative-specific constants and the
        ``case_vars`` interactions, as :func:`sp.clogit` does.
    case_vars : list of str, optional
        Variables constant within a case; needs ``alt=``.
    base : optional
        Base alternative. Default: the first in sort order.
    alt_constants : bool, default True
        Constants for the alternatives when ``alt=`` is given.
    n_points : int, optional
        Gauss-Laguerre points for the exact likelihood of a tie. Default: a
        rule that is exact to rounding error. ``n_points=15`` is the rule of
        Stata's ``rologit, ties(exactm)``.
    vce : {None, 'nonrobust', 'robust', 'cluster'}, optional
        The case is the unit of the sandwich.
    cluster : str, optional
        Cases must be nested in the clusters.
    maxiter : int, default 200
    tol : float, default 1e-8
    alpha : float, default 0.05

    Returns
    -------
    EconometricResults
        ``predicted_probs`` is the probability of being ranked first
        (Stata ``predict, pr``), also on new data through ``predict()``.

    Notes
    -----
    Cases that carry no information (one alternative, or every alternative
    with the same rank) are dropped with a warning. The exact likelihood of
    a tie is a one-dimensional integral evaluated to rounding error,
    whatever the number of tied alternatives. Stata evaluates it with 15
    Gauss-Laguerre points, so its estimates differ a little from these ones
    (third digit in the test data); ``n_points=15`` reproduces them. Tied
    alternatives in last place contribute nothing to the exact likelihood,
    while the Efron and Breslow formulas still give them a term, as Stata's
    do. Stata's ``rologit`` switches to ``ties(efron)`` when a robust or
    clustered covariance is asked for; here ``ties`` stays what it was.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> d = pd.DataFrame({"id": np.repeat(np.arange(n), 4),
    ...                   "price": rng.normal(size=4 * n)})
    >>> u = -0.8 * d.price + rng.gumbel(size=4 * n)
    >>> d["rank"] = u.groupby(d.id).rank()          # 4 = the best
    >>> fit = sp.rologit("rank ~ price", data=d, group="id")
    >>> bool(abs(fit.params["price"] + 0.8) < 0.2)
    True

    References
    ----------
    [@beggs1981assessing], [@allison1994logit]
    """
    if data is None or group is None:
        raise MethodIncompatibility(
            "rologit: data= and group= (the case identifier) are required.",
            recovery_hint="The data are in long form, one row per case and "
            "alternative.",
        )
    ties = str(ties).lower()
    ties = {"exactm": "exact"}.get(ties, ties)
    if ties not in _TIES:
        raise MethodIncompatibility(
            f"rologit: ties={ties!r} is not available.",
            recovery_hint=f"Use one of {list(_TIES)}.",
        )
    if n_points is not None and not 2 <= int(n_points) <= 100:
        raise MethodIncompatibility(
            f"rologit: n_points={n_points!r} is out of range.",
            recovery_hint="Use 2 to 100 points, or None for the exact value.",
        )
    from ..core._vcov_spec import parse_se_request

    req = parse_se_request(
        vce, cluster, function="rologit", supported=("nonrobust", "robust", "cluster")
    )
    kind, cluster = req.kind, req.cluster
    if alt is None and (case_vars or base is not None):
        raise MethodIncompatibility(
            "rologit: case_vars= and base= need alt=.",
            recovery_hint="Pass alt='<alternative column>'.",
        )
    names: List[str]
    if formula is not None and formula.split("~", 1)[1].strip() in ("", "1"):
        y_name, names = formula.split("~", 1)[0].strip(), []
    else:
        y_name, names = _parse_inputs(formula, data, y, x)
    needed = [y_name, group, *names] + ([cluster] if cluster else [])
    missing = [c for c in needed if c not in data.columns]
    if missing:
        from ..exceptions import ColumnNotFound

        raise ColumnNotFound.from_missing(
            missing, list(data.columns), context="rologit"
        )
    choice_state = None
    if alt is not None:
        from ._choice_design import expand_choice_design

        data, names, choice_state = expand_choice_design(
            data, y_name, group, alt, names, case_vars, base, alt_constants
        )
    if not names:
        raise MethodIncompatibility(
            "rologit: the model has no regressor.",
            recovery_hint="Give alternative-specific variables, or alt=.",
        )
    from .._input_validation import require_finite
    from ..core.utils import refuse_label_columns

    refuse_label_columns(data, [y_name, *names], function="rologit")
    cols = list(dict.fromkeys([y_name, group, *names] + ([cluster] if cluster else [])))
    df = data[cols].dropna()
    require_finite(df, [y_name, *names], function="rologit")
    codes = pd.factorize(df[group], sort=True)[0]
    order = np.argsort(codes, kind="stable")
    df, codes = df.iloc[order], codes[order]
    rank = df[y_name].to_numpy(dtype=float)
    ranked = np.ones(len(df), bool) if incomplete is None else rank != float(incomplete)
    level = -rank if reverse else rank
    # an unranked alternative is below every ranked one, whatever its code
    level = np.where(ranked, level, -np.inf)
    g = pd.Series(level).groupby(codes)
    informative = (g.transform("nunique") > 1).to_numpy()
    n_drop = len(np.unique(codes[~informative]))
    if n_drop:
        warnings.warn(
            f"rologit: {n_drop} case(s) dropped: one alternative, or the same "
            "rank for every alternative.",
            UserWarning,
            stacklevel=2,
        )
    if not informative.any():
        raise DataInsufficient(
            "rologit: no case ranks one alternative above another.",
            recovery_hint="Check group=, the rank variable and incomplete=.",
        )
    df, codes = df.iloc[informative], codes[informative]
    level, ranked = level[informative], ranked[informative]
    starts = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1]])
    tied = pd.DataFrame({"c": codes, "v": level})[ranked].duplicated().any()
    if tied and ties == "none":
        raise MethodIncompatibility(
            "rologit: the rankings have ties and ties='none'.",
            recovery_hint="Use ties='exact'.",
        )
    X = df[names].to_numpy(dtype=float)
    within = X - (
        np.add.reduceat(X, starts, axis=0) / np.diff(np.r_[starts, len(X)])[:, None]
    ).repeat(np.diff(np.r_[starts, len(X)]), axis=0)
    flat = [
        v
        for j, v in enumerate(names)
        if np.abs(within[:, j]).max() <= 1e-12 * max(1.0, np.abs(X[:, j]).max())
    ]
    if flat or _matrix_rank(within) < X.shape[1]:
        raise MethodIncompatibility(
            "rologit: "
            + (
                f"{flat} do not vary within any case."
                if flat
                else "the regressors are collinear within cases."
            ),
            recovery_hint="A variable that is constant within cases has no "
            "coefficient; interact it with the alternatives (case_vars=).",
            diagnostics={"constant_within_case": flat},
        )
    check_enough(len(starts), X.shape[1], "rologit", "cases")
    stages = build_rank_data(level, ranked, starts, ties, n_points)
    if not len(stages.rows) and not stages.exact:
        raise DataInsufficient("rologit: the rankings carry no information.")

    def derivs(b: np.ndarray) -> Any:
        return rank_derivatives(b, X, stages)

    zero = np.zeros(X.shape[1])
    ll_null = derivs(zero)[0]
    fit = newton_maximise(derivs, zero, maxiter=maxiter, tol=tol, who="rologit")
    if not fit.converged:
        warn_not_converged("rologit", fit.n_iter)
    clusters = (
        group_constant(df[cluster].to_numpy(), starts, "rologit") if cluster else None
    )
    V = ml_covariance(fit, kind, clusters, "rologit")
    sizes = np.diff(np.r_[starts, len(X)])
    info: Dict[str, Any] = {
        "model_type": "Rank-Ordered Logit",
        "method": "MLE (exploded logit)",
        "ties": ties,
        "n_tied_stages": len(stages.exact),
        "reverse": bool(reverse),
        "incomplete": incomplete,
        "group_var": group,
        "n_cases": len(starts),
        "n_groups": len(starts),
        "n_groups_dropped": n_drop,
        "n_rows": len(X),
        "alts_per_case": (int(sizes.min()), float(sizes.mean()), int(sizes.max())),
        "converged": fit.converged,
        "n_iter": fit.n_iter,
        "iterations": fit.n_iter,
        "robust": kind if cluster is None else f"cluster({cluster})",
    }
    from ._clogit_predict import bound_clogit_predict, group_softmax

    prob = group_softmax(X @ fit.theta, codes)
    if choice_state is not None:
        info["base_alternative"] = choice_state["base"]
        info["alternatives"] = list(choice_state["levels"])
    result = likelihood_result(
        names=names,
        theta=fit.theta,
        vcov=V,
        model_info=info,
        data_info={
            "dependent_var": y_name,
            "n_obs": len(X),
            "nobs": len(X),
            "df_resid": len(starts) - X.shape[1],
            "fitted_values": prob,
            "sample_index": df.index,
        },
        ll=fit.ll,
        ll_null=ll_null,
        df_lr=X.shape[1],
        n_params=X.shape[1],
        n_bic=len(starts),
        alpha=alpha,
        extra_diagnostics={"n_obs": len(X), "n_groups": len(starts)},
    )
    setattr(result, "predicted_probs", pd.Series(prob, index=df.index))
    setattr(
        result,
        "predict",
        functools.partial(
            bound_clogit_predict,
            np.asarray(fit.theta, dtype=float),
            tuple(str(v) for v in names),
            group,
            None if choice_state is None else dict(choice_state),
            X,
            df[group].to_numpy(),
        ),
    )
    return result
