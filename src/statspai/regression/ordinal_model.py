"""``sp.ordinal_model``: cumulative, sequential and adjacent-category models."""

from __future__ import annotations

import functools
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from ..core._call_record import records_call
from ..core._linalg import matrix_rank as _matrix_rank
from ..core.results import EconometricResults
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._ml_engine import (
    check_enough,
    likelihood_result,
    ml_covariance,
    newton_maximise,
    warn_not_converged,
)
from ._ordinal_family import (
    FAMILIES,
    LINKS,
    OrdinalProblem,
    average_effects,
    parameter_names,
)
from .multinomial import _design_for_new_data, _formula_design, outcome_categories

__all__ = ["ordinal_model"]

_LABELS = {
    "cumulative": "Cumulative",
    "continuation": "Continuation-ratio",
    "stopping": "Stopping-ratio",
    "adjacent": "Adjacent-category",
}


def _free_columns(
    parallel: Union[bool, str, Sequence[str]], names: List[str], family: str
) -> List[int]:
    """Positions of the regressors whose slope differs by cut."""
    if parallel is True:
        return []
    if family == "cumulative":
        raise MethodIncompatibility(
            "ordinal_model: the cumulative model is fitted with parallel "
            f"slopes only; got parallel={parallel!r}.",
            recovery_hint="sp.gologit fits the cumulative logit and probit "
            "with slopes that differ by cut.",
        )
    if parallel is False:
        return list(range(len(names)))
    keep = [parallel] if isinstance(parallel, str) else list(parallel)
    unknown = [v for v in keep if v not in names]
    if unknown:
        raise MethodIncompatibility(
            f"ordinal_model: parallel= names {unknown}, not regressors of the "
            "model.",
            recovery_hint=f"The regressors are {names}.",
        )
    return [j for j, v in enumerate(names) if v not in keep]


def _predict(
    problem: OrdinalProblem,
    theta: np.ndarray,
    categories: Sequence[Any],
    names: Sequence[str],
    scale_names: Sequence[str],
    formula: Optional[str],
    fitted: pd.DataFrame,
    data: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """One column of probabilities per category, in sample or on new data."""
    if data is None:
        return fitted.copy()
    X = (
        _design_for_new_data(data, tuple(names), formula)
        if names
        else np.zeros((len(data), 0))
    )
    Z = data[list(scale_names)].to_numpy(dtype=float)
    P = problem.probabilities(theta, X, Z)
    return pd.DataFrame(P, columns=list(categories), index=data.index)


@records_call("ordinal_model")
@accepts_aliases(covariates="x", robust="vce")
def ordinal_model(
    formula: Optional[str] = None,
    data: Optional[pd.DataFrame] = None,
    y: Optional[str] = None,
    x: Optional[List[str]] = None,
    model: str = "cumulative",
    link: str = "logit",
    parallel: Union[bool, str, Sequence[str]] = True,
    scale: Union[str, Sequence[str], None] = None,
    vce: Optional[str] = None,
    cluster: Optional[str] = None,
    maxiter: int = 200,
    tol: float = 1e-8,
    alpha: float = 0.05,
) -> EconometricResults:
    """
    Ordinal regression: cumulative, continuation, stopping, adjacent models.

    One entry point for the ordered models that :func:`sp.ologit` and
    :func:`sp.oprobit` do not cover: other links, a scale equation, and the
    sequential and adjacent-category formulations. With ``u_j = cut_j - x'b``
    and ``F`` the inverse link, the categories being ``1 < ... < J``:

    ==================  ==============================================
    ``model``           meaning
    ==================  ==============================================
    ``"cumulative"``    ``Pr(y <= j) = F(u_j)``, or ``F(u_j / exp(z'g))``
    ``"continuation"``  ``Pr(y > j | y >= j) = F(-u_j)``
    ``"stopping"``      ``Pr(y = j | y >= j) = F(u_j)``
    ``"adjacent"``      ``log[Pr(y = j+1) / Pr(y = j)] = -u_j``
    ==================  ==============================================

    In all four a positive slope moves the outcome to higher categories.

    Parameters
    ----------
    formula : str, optional
        ``"y ~ x1 + C(g)"``; or give ``y`` and ``x``.
    data : pd.DataFrame
    y : str, optional
        Ordinal outcome: numbers, or an ordered ``pd.Categorical``.
    x : list of str, optional
        Regressors.
    model : {'cumulative', 'continuation', 'stopping', 'adjacent'}
        The family, default ``'cumulative'``. The continuation and stopping
        forms are the same model under a symmetric link (logit, probit,
        cauchit).
    link : {'logit', 'probit', 'cloglog', 'loglog', 'cauchit'}
        Default ``'logit'``. ``F(u)`` is ``1 - exp(-exp(u))`` for cloglog and
        ``exp(-exp(-u))`` for loglog. The adjacent model has the logit link
        only.
    parallel : bool, str or list of str, default True
        ``True``: one slope per regressor. ``False``: a slope per cut for
        every regressor. A list keeps only those regressors parallel. The
        cumulative model takes ``True`` only (see :func:`sp.gologit`).
    scale : str or list of str, optional
        Variables of the scale equation ``ln sigma = z'g`` of the cumulative
        model (heteroskedastic ordered model; Stata ``oglm, het()``, R
        ``clm(scale = ~ z)``).
    vce : {None, 'nonrobust', 'robust', 'cluster'}, optional
        Observed information (default) or the sandwich, with Stata's
        ``N/(N-1)`` and ``G/(G-1)`` factors.
    cluster : str, optional
    maxiter : int, default 200
    tol : float, default 1e-8
    alpha : float, default 0.05

    Returns
    -------
    EconometricResults
        ``params``: the slopes (``cut1:x`` ... for those that differ by
        cut), the cutpoints ``/cut1`` ... and ``lnsigma:z``. Also
        ``predicted_probs``, ``predict(data=)``, ``marginal_effects``
        (average marginal effects per category).

    Notes
    -----
    How the parameters map to other software. R ``ordinal::clm`` uses the same
    ``F(cut_j - x'b)``, so link names and signs are the same. Stata's ``oglm``
    writes ``Pr(y > j) = F(x'b - cut_j)``: its ``link(cloglog)`` is
    ``link="loglog"`` here and its ``link(loglog)`` is ``link="cloglog"``,
    with the same coefficients. Stata's ``ocratio`` (STB-44) is
    ``model="stopping"`` with slopes of the opposite sign. In ``VGAM``,
    ``sratio(parallel = TRUE)`` is ``model="stopping"`` with slopes of the
    opposite sign, ``cratio`` is ``model="continuation"`` and ``acat`` is
    ``model="adjacent"``, both with intercepts ``-cut_j``. Standard errors
    here come from the observed information. ``ocratio`` agrees for the logit
    link and uses the expected information for the others; ``VGAM`` uses the
    expected information, which for the sequential models averages over the
    cuts reached and differs slightly even with the logit link.

    The log-likelihood of the cauchit model need not be concave; the fit
    starts from the model without regressors.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> d = pd.DataFrame({"x": rng.normal(size=500)})
    >>> d["y"] = np.digitize(d.x + np.log(rng.exponential(size=500)), [-1, 0, 1])
    >>> fit = sp.ordinal_model("y ~ x", data=d, link="cloglog")
    >>> bool(abs(fit.params["x"] - 1) < 0.2)
    True
    >>> seq = sp.ordinal_model("y ~ x", data=d, model="continuation")
    >>> list(seq.params.index)
    ['x', '/cut1', '/cut2', '/cut3']

    References
    ----------
    [@mccullagh1980regression], [@agresti2010analysis]
    """
    family, link = str(model).lower(), str(link).lower()
    if family not in FAMILIES:
        raise MethodIncompatibility(
            f"ordinal_model: model={model!r} is not available.",
            recovery_hint=f"Use one of {list(FAMILIES)}.",
        )
    if link not in LINKS:
        raise MethodIncompatibility(
            f"ordinal_model: link={link!r} is not available.",
            recovery_hint=f"Use one of {list(LINKS)}.",
        )
    if family == "adjacent" and link != "logit":
        raise MethodIncompatibility(
            "ordinal_model: the adjacent-category model is defined with the "
            f"logit link here; got link={link!r}.",
            recovery_hint="Use link='logit', or another model=.",
        )
    scales = [scale] if isinstance(scale, str) else list(scale or [])
    if scales and family != "cumulative":
        raise MethodIncompatibility(
            "ordinal_model: scale= belongs to the cumulative model.",
            recovery_hint="Use model='cumulative'.",
        )
    from ..core._vcov_spec import parse_se_request

    req = parse_se_request(
        vce,
        cluster,
        function="ordinal_model",
        supported=("nonrobust", "robust", "cluster"),
    )
    kind, cluster = req.kind, req.cluster
    extra = scales + ([cluster] if cluster else [])
    if data is not None:
        missing = [c for c in extra if c not in data.columns]
        if missing:
            from ..exceptions import ColumnNotFound

            raise ColumnNotFound.from_missing(
                missing, list(data.columns), context="ordinal_model"
            )
    Y_raw, X, df, names, y_name = _formula_design(
        formula, data, y, x, add_constant=False, extra_cols=extra
    )
    from .._input_validation import require_finite

    require_finite(pd.DataFrame(X, columns=names), names, function="ordinal_model")
    categories = outcome_categories(
        df[y_name] if y_name in df.columns else pd.Series(Y_raw, name=y_name),
        ordinal=True,
        function="ordinal_model",
    )
    J = len(categories)
    if J < 3:
        raise DataInsufficient(
            f"ordinal_model: the outcome takes {J} value(s); an ordinal model "
            "needs at least three categories.",
            recovery_hint="With two categories use sp.logit, sp.probit or "
            "sp.glm with a binomial family.",
            diagnostics={"n_categories": J},
        )
    y_idx = pd.Index(categories).get_indexer(np.asarray(Y_raw))
    free = _free_columns(parallel, list(names), family)
    Z = df[scales].to_numpy(dtype=float) if scales else None
    if Z is not None:
        require_finite(df, scales, function="ordinal_model")
        if _matrix_rank(np.column_stack([np.ones(len(Z)), Z])) <= len(scales):
            raise MethodIncompatibility(
                "ordinal_model: a scale= variable is constant or collinear; "
                "the overall scale is fixed by the link.",
                recovery_hint="Drop it from scale=.",
            )
    problem = OrdinalProblem(X, y_idx, J, family, link, free, Z)
    check_enough(problem.n, problem.p, "ordinal_model")
    start = problem.start()
    if Z is not None:
        # the model without a scale equation first
        inner = OrdinalProblem(X, y_idx, J, family, link, free)
        first = newton_maximise(
            inner.derivatives(), inner.start(), maxiter=maxiter, who="ordinal_model"
        )
        start[: inner.p] = first.theta
    fit = newton_maximise(
        problem.derivatives(), start, maxiter=maxiter, tol=tol, who="ordinal_model"
    )
    if not fit.converged:
        warn_not_converged("ordinal_model", fit.n_iter)
    clusters = df[cluster].to_numpy() if cluster else None
    V = ml_covariance(fit, kind, clusters, "ordinal_model")
    labels = parameter_names(problem, list(names), scales)
    P = problem.probabilities(fit.theta)
    counts = np.bincount(y_idx, minlength=J).astype(float)
    ll_null = float(np.sum(counts * np.log(counts / problem.n)))
    cuts = problem.cuts(fit.theta)
    info: Dict[str, Any] = {
        "model_type": f"{_LABELS[family]} ordinal model ({link})",
        "method": f"MLE ({link})",
        "model": family,
        "link": link,
        "n_categories": J,
        "categories": list(categories),
        "cutpoints": {f"cut{j + 1}": float(c) for j, c in enumerate(cuts)},
        "parallel": [names[c] for c in problem.common],
        "nonparallel": [names[c] for c in problem.free],
        "scale": scales,
        "converged": fit.converged,
        "n_iter": fit.n_iter,
        "iterations": fit.n_iter,
        "robust": kind if cluster is None else f"cluster({cluster})",
    }
    result = likelihood_result(
        names=labels,
        theta=fit.theta,
        vcov=V,
        model_info=info,
        data_info={
            "dependent_var": y_name,
            "n_obs": problem.n,
            "nobs": problem.n,
            "df_resid": problem.n - problem.p,
            "y": y_idx,
            "llobs": np.log(np.maximum(P[np.arange(problem.n), y_idx], 1e-300)),
            "sample_index": df.index,
        },
        ll=fit.ll,
        ll_null=ll_null,
        df_lr=problem.p - problem.m,
        n_params=problem.p,
        n_bic=problem.n,
        alpha=alpha,
        extra_diagnostics={"n_obs": problem.n},
    )
    fitted = pd.DataFrame(P, columns=list(categories), index=df.index)
    setattr(result, "predicted_probs", fitted)
    setattr(
        result,
        "predict",
        functools.partial(
            _predict,
            problem,
            fit.theta,
            tuple(categories),
            tuple(str(v) for v in names),
            tuple(scales),
            formula,
            fitted,
        ),
    )
    setattr(
        result,
        "marginal_effects",
        average_effects(problem, fit.theta, list(names), scales, list(categories)),
    )
    setattr(result, "cutpoints", cuts)
    setattr(
        result,
        "_ordinal_state",
        {
            "X": X,
            "y": y_idx,
            "J": J,
            "family": family,
            "link": link,
            "free": free,
            "Z": Z,
            "names": list(names),
            "ll": fit.ll,
            "sample_index": df.index,
        },
    )
    return result
