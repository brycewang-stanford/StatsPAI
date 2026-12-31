"""
Nested logit, in the form that is consistent with random utility.

Alternatives are grouped into nests. With ``V_j`` the systematic utility
of alternative ``j`` in nest ``k`` and ``lambda_k`` the nest's
dissimilarity parameter,

    I_k      = log sum_{l in k} exp(V_l / lambda_k)
    P(j | k) = exp(V_j / lambda_k) / exp(I_k)
    P(k)     = exp(lambda_k I_k) / sum_m exp(lambda_m I_m)

``lambda_k = 1`` for every nest is the conditional logit; a value between
0 and 1 means the unobserved utilities within the nest are correlated
(``1 - lambda_k^2`` is roughly that correlation), which relaxes the
independence of irrelevant alternatives across nests.

References
----------
[@heiss2002structural]
"""

import functools
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._deferred import optimize, stats
from .._input_validation import missing_named_columns
from ..core._call_record import records_call
from ..core._reframe import reframe
from ..core._vcov import ml_vcov
from ..core.results import CausalResult, EconometricResults
from ..exceptions import ColumnNotFound, DataInsufficient, MethodIncompatibility
from ._nlogit_predict import bound_nlogit_predict, case_columns
from ._optim_helpers import inverse_information, ml_newton_polish, se_from_vcov

__all__ = ["nlogit"]


def _as_list(value: Union[str, Sequence[str], None]) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return list(value)


@records_call("nlogit")
@accepts_aliases(robust="vce", covariates="x")
def nlogit(
    data: pd.DataFrame,
    y: str,
    x: Union[str, Sequence[str], None] = None,
    chid: Optional[str] = None,
    alt: Optional[str] = None,
    nests: Optional[Mapping[str, Sequence[Any]]] = None,
    constants: bool = True,
    common_lambda: bool = False,
    fixed_lambda: Optional[Mapping[str, float]] = None,
    base: Optional[Any] = None,
    vce: Optional[str] = None,
    cluster: Optional[str] = None,
    alpha: float = 0.05,
    case_vars: Union[str, Sequence[str], None] = None,
) -> EconometricResults:
    """
    Nested logit (random-utility consistent), by maximum likelihood.

    Equivalent to Stata's ``nlogit`` with a two-level tree and to R's
    ``mlogit::mlogit(nests = ...)``.

    Parameters
    ----------
    data : pd.DataFrame
        Long format: one row per choice situation and alternative.
    y : str
        1 for the chosen alternative, 0 otherwise; exactly one 1 per
        choice situation.
    x : str or list of str, optional
        Variables that vary across alternatives, with one coefficient
        each.
    chid : str
        Choice-situation identifier.
    alt : str
        Alternative identifier. Every choice situation must offer every
        alternative.
    nests : dict
        ``{nest name: [alternatives]}``. Every alternative belongs to
        exactly one nest. A nest with a single alternative has no
        dissimilarity parameter (it is fixed at 1).
    constants : bool, default True
        Alternative-specific constants, with ``base`` as the reference.
    common_lambda : bool, default False
        One dissimilarity parameter for all nests.
    fixed_lambda : mapping, optional
        ``{nest: value}``: dissimilarity parameters held at a value and
        not estimated. ``{"TrainBus": 1}`` is Stata's
        ``constraint 1 [/type]TrainBus_tau = 1``; a nest fixed at 1 is
        the same model as one nest per alternative in it.
    base : optional
        The alternative whose constant is zero. Default: the first one
        in sorted order.
    vce : {None, 'robust', 'cluster'}, optional
        Observed information (default), sandwich, or cluster sandwich.
        Scores are summed within a choice situation first.
    cluster : str, optional
    alpha : float, default 0.05
    case_vars : str or list of str, optional
        Variables constant within a choice situation (income, age), each
        with one coefficient per non-base alternative (Stata ``nlogit ... ||
        alt: income, base(...)``).

    Returns
    -------
    EconometricResults
        ``params``: the coefficients of ``x``, those of the case variables
        (``<alt>:<variable>``), the constants
        (``_cons:<alt>``) and the dissimilarity parameters
        (``lambda:<nest>``). ``model_info`` carries the log-likelihood,
        the conditional-logit log-likelihood and the likelihood-ratio
        test that every ``lambda`` equals 1 (``lr_iia_chi2``,
        ``lr_iia_pvalue``).

    Notes
    -----
    A dissimilarity parameter above 1 is not consistent with random
    utility maximisation for all values of the regressors; the estimate
    is returned and a warning says so.

    ``nobs`` counts choice situations (cases). Stata ``nlogit`` reports
    the number of rows, cases times alternatives, as its N, and
    ``sp.clogit``'s ``nobs`` counts rows too. Both counts are in
    ``model_info``: ``n_cases`` (Stata ``e(N_case)``) and ``n_rows``
    (Stata ``e(N)``).

    ``result.predict(what=)`` gives the choice probabilities (``"mean"``),
    the probability given the nest (``"condp"``), that of the nest
    (``"nest"``), the inclusive value (``"iv"``) and the utility
    (``"xb"``). ``sp.margins_at(result, data=df, at={})`` averages the
    probabilities and ``sp.margins`` gives dy/dx by outcome and
    alternative, with delta-method standard errors; Stata's ``margins``
    refuses ``nlogit``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n, modes = 400, ["air", "bus", "car", "train"]
    >>> df = pd.DataFrame({"trip": np.repeat(np.arange(n), 4), "mode": modes * n})
    >>> df["cost"] = rng.normal(size=len(df))
    >>> utility = -0.8 * df["cost"].to_numpy() + rng.gumbel(size=len(df))
    >>> best = utility.reshape(n, 4).argmax(axis=1)
    >>> df["chosen"] = (np.tile(np.arange(4), n) == np.repeat(best, 4)).astype(int)
    >>> res = sp.nlogit(df, y="chosen", x=["cost"], chid="trip", alt="mode",
    ...                 nests={"ground": ["bus", "car", "train"], "air": ["air"]})
    >>> res.model_info["lr_iia_pvalue"]  # doctest: +SKIP

    References
    ----------
    [@heiss2002structural]
    """
    from ..core._vcov_spec import parse_se_request

    req = parse_se_request(
        vce, cluster, function="nlogit", supported=("nonrobust", "robust", "cluster")
    )
    se_kind, cl = req.kind, req.cluster
    xs = _as_list(x)
    cvs = _as_list(case_vars)
    if chid is None or alt is None or not nests:
        raise MethodIncompatibility("nlogit: chid=, alt= and nests= are required.")
    if not xs and not cvs and not constants:
        raise MethodIncompatibility(
            "nlogit: nothing to estimate; give x= or keep constants=True."
        )
    extra = [cl] if isinstance(cl, str) else []
    cols = [y, chid, alt] + xs + cvs + extra
    named = missing_named_columns(
        {
            "y": y,
            "chid": chid,
            "alt": alt,
            "x": x if isinstance(x, str) else xs,
            "case_vars": case_vars if isinstance(case_vars, str) else cvs,
            "cluster": cl if isinstance(cl, str) else None,
        },
        data.columns,
    )
    if named:
        raise ColumnNotFound.from_missing(
            named,
            list(data.columns),
            context="nlogit",
            extra_diagnostics={"missing": list(named.values())},
        )
    df = data[list(dict.fromkeys(cols))].dropna().sort_values([chid, alt])
    alts = sorted(pd.unique(df[alt]).tolist())
    J = len(alts)
    member: Dict[Any, str] = {}
    for name, items in nests.items():
        for a in items:
            if a in member:
                raise MethodIncompatibility(
                    f"nlogit: alternative {a!r} is listed in two nests."
                )
            member[a] = str(name)
    unknown = [a for a in member if a not in alts]
    orphan = [a for a in alts if a not in member]
    if unknown or orphan:
        raise MethodIncompatibility(
            "nlogit: nests= and the alternatives in the data do not match "
            f"(not in data: {unknown}; in no nest: {orphan}).",
            diagnostics={"unknown": unknown, "orphan": orphan},
        )
    sizes = df.groupby(chid, sort=False)[alt].agg(["size", "nunique"])
    if not (sizes["size"].eq(J).all() and sizes["nunique"].eq(J).all()):
        raise MethodIncompatibility(
            "nlogit: every choice situation must list each of the "
            f"{J} alternatives exactly once.",
            diagnostics={"n_incomplete": int((sizes["size"] != J).sum())},
        )
    n = len(sizes)
    Y = df[y].to_numpy(dtype=float).reshape(n, J)
    if not (np.all(np.isin(Y, (0.0, 1.0))) and np.all(Y.sum(axis=1) == 1.0)):
        raise MethodIncompatibility(
            f"nlogit: y={y!r} must mark exactly one chosen alternative per "
            "choice situation."
        )
    X = (
        df[xs].to_numpy(dtype=float).reshape(n, J, len(xs))
        if xs
        else np.zeros((n, J, 0))
    )
    if cvs:
        varies = [c for c in cvs if (df.groupby(chid)[c].nunique() > 1).any()]
        if varies:
            raise MethodIncompatibility(
                f"nlogit: case_vars {varies} vary within a choice situation.",
                recovery_hint="Pass them in x= instead.",
                diagnostics={"varies_within_case": varies},
            )
    kc = J - 1 if constants else 0
    nest_names = [str(k) for k in nests]
    nest_of = np.array([nest_names.index(member[a]) for a in alts])
    fixed = {str(k): float(v) for k, v in (fixed_lambda or {}).items()}
    stray = [k for k in fixed if k not in nest_names]
    if stray or (fixed and common_lambda):
        raise MethodIncompatibility(
            (
                "nlogit: fixed_lambda= names nests that are not in nests= "
                f"({stray})."
                if stray
                else "nlogit: fixed_lambda= cannot be combined with common_lambda=True."
            ),
            recovery_hint=f"Nests: {nest_names}.",
        )
    if base is None:
        base = alts[0]
    if base not in alts:
        raise MethodIncompatibility(
            f"nlogit: base={base!r} is not an alternative.",
            recovery_hint=f"Alternatives: {alts}.",
        )
    state: Dict[str, Any] = {
        "model": "nlogit",
        "levels": alts,
        "base": base,
        "group": chid,
        "alt": alt,
        "y": y,
        "alt_vars": xs,
        "case_vars": cvs,
        "constants": bool(constants),
    }
    X_case, case_names = case_columns(df, np.tile(np.arange(J), n), state)
    if cvs:
        X = np.concatenate([X, X_case.reshape(n, J, -1)], axis=2)
    kx = X.shape[2]
    # Utilities take up a shift of a regressor. BFGS started from zero stops
    # at once on a column in the billions or far from its origin.
    frame = reframe(X.reshape(n * J, kx), "absorbed")
    X = frame.Z.reshape(n, J, kx)
    with_constant = [j for j in range(J) if alts[j] != base]
    free = [
        k
        for k, name in enumerate(nest_names)
        if np.sum(nest_of == k) > 1 and name not in fixed
    ]
    if not free:
        several = [
            name for k, name in enumerate(nest_names) if np.sum(nest_of == k) > 1
        ]
        if several:
            raise MethodIncompatibility(
                "nlogit: fixed_lambda= fixes the dissimilarity parameter of "
                f"every nest with more than one alternative ({several}), so "
                "none is left to estimate.",
                recovery_hint="Leave at least one of them out of "
                "fixed_lambda=; with every parameter fixed at 1 the model "
                "is the conditional logit (sp.clogit).",
                diagnostics={"fixed_lambda": dict(fixed)},
            )
        raise MethodIncompatibility(
            "nlogit: every nest has a single alternative, which is the "
            "conditional logit (sp.clogit)."
        )
    k_lam = 1 if common_lambda else len(free)
    k_total = kx + kc + k_lam
    if n <= k_total:
        raise DataInsufficient(
            f"nlogit: {n} choice situations for {k_total} parameters."
        )
    chosen = np.argmax(Y, axis=1)
    rows = np.arange(n)
    onehot = np.stack([(nest_of == k).astype(float) for k in range(len(nest_names))])

    def utilities(theta: np.ndarray) -> np.ndarray:
        V = X @ theta[:kx] if kx else np.zeros((n, J), dtype=theta.dtype)
        if kc:
            shift = np.zeros(J, dtype=theta.dtype)
            shift[with_constant] = theta[kx : kx + kc]
            V = V + shift
        return V

    def lambdas(theta: np.ndarray) -> np.ndarray:
        lam = np.ones(len(nest_names), dtype=theta.dtype)
        for name, value in fixed.items():
            lam[nest_names.index(name)] = value
        tail = theta[kx + kc :]
        for i, k in enumerate(free):
            lam[k] = tail[0] if common_lambda else tail[i]
        return lam

    def obs(theta: np.ndarray, nested: bool = True) -> np.ndarray:
        theta = np.asarray(theta)
        V = utilities(theta)
        if not nested:
            top = np.max(np.real(V), axis=1, keepdims=True)
            return np.asarray(
                V[rows, chosen] - top[:, 0] - np.log(np.sum(np.exp(V - top), axis=1))
            )
        lam = lambdas(theta)
        S = V / lam[nest_of][None, :]
        top = np.max(np.real(S), axis=1, keepdims=True)
        E = np.exp(S - top)
        # Inclusive values, one per nest (the shared shift is added back).
        IV = np.log(E @ onehot.T) + top
        W = lam[None, :] * IV
        wtop = np.max(np.real(W), axis=1, keepdims=True)
        log_den = wtop[:, 0] + np.log(np.sum(np.exp(W - wtop), axis=1))
        kj = nest_of[chosen]
        return np.asarray(
            S[rows, chosen] - IV[rows, kj] + lam[kj] * IV[rows, kj] - log_den
        )

    def maximise(fn: Any, start: np.ndarray) -> Any:
        def neg(t: np.ndarray) -> float:
            with np.errstate(all="ignore"):
                v = float(np.sum(np.real(fn(t))))
            return -v if np.isfinite(v) else 1e300

        res = optimize.minimize(neg, start, method="BFGS", options={"gtol": 1e-6})
        return ml_newton_polish(fn, np.asarray(res.x, dtype=float))

    # Conditional logit first: the start, and the null of the IIA test.
    k_cl = kx + kc
    th_cl, _, _, _ = maximise(lambda t: obs(t, nested=False), np.zeros(k_cl))
    ll_cl = float(np.sum(np.real(obs(th_cl, nested=False))))
    start = np.concatenate([th_cl, np.ones(k_lam)])
    theta, scores, H, _ = maximise(obs, start)
    ll = float(np.sum(np.real(obs(theta))))
    grad_norm = float(np.max(np.abs(scores.sum(axis=0))))
    clusters = df[cl].to_numpy().reshape(n, J)[:, 0] if se_kind == "cluster" else None
    V = ml_vcov(
        inverse_information(H),
        scores if se_kind != "nonrobust" else None,
        kind=se_kind,
        clusters=clusters,
    )
    llobs = np.real(obs(theta))
    theta, V = frame.coef(theta), frame.vcov(V)
    se = se_from_vcov(V)
    lam_names = (
        ["lambda"] if common_lambda else [f"lambda:{nest_names[k]}" for k in free]
    )
    names = (
        xs
        + case_names
        + [f"_cons:{alts[j]}" for j in with_constant] * bool(kc)
        + lam_names
    )
    lam_hat = theta[kx + kc :]
    if np.any(lam_hat > 1.0) or np.any(lam_hat <= 0.0):
        import warnings

        from ..exceptions import AssumptionWarning

        warnings.warn(
            "nlogit: a dissimilarity parameter is outside (0, 1] "
            f"({dict(zip(lam_names, np.round(lam_hat, 3)))}); the fitted "
            "model is not consistent with random utility maximisation for "
            "all values of the regressors. The nesting structure may be "
            "wrong.",
            AssumptionWarning,
            stacklevel=2,
        )
    lr = 2.0 * (ll - ll_cl)
    info: Dict[str, Any] = {
        "alpha": alpha,
        "model_type": "Nested logit",
        "citation_key": "nlogit",
        "method": "Maximum likelihood (RUM-consistent)",
        "vce": se_kind,
        "cluster": cl if se_kind == "cluster" else None,
        "nests": {str(k): list(v) for k, v in nests.items()},
        "alternatives": alts,
        "common_lambda": bool(common_lambda),
        "fixed_lambda": dict(fixed),
        "base": base,
        "ll": ll,
        "log_likelihood": ll,
        "ll_clogit": ll_cl,
        "lr_iia_chi2": float(lr),
        "lr_iia_df": k_lam,
        "lr_iia_pvalue": float(stats.chi2.sf(lr, k_lam)),
        "aic": -2.0 * ll + 2.0 * k_total,
        "bic": -2.0 * ll + np.log(n) * k_total,
        "gradient_norm": grad_norm,
        "converged": bool(grad_norm < 1e-5 * max(1.0, n**0.5)),
        # both counts: nobs is the cases (choice situations, Stata
        # e(N_case)); the rows, cases times alternatives, are Stata e(N)
        # and what sp.clogit's nobs counts
        "n_cases": int(n),
        "n_rows": int(n * J),
    }
    if clusters is not None:
        info["n_clusters"] = int(pd.unique(clusters).size)
    result = EconometricResults(
        params=pd.Series(theta, index=names),
        std_errors=pd.Series(se, index=names),
        model_info=info,
        data_info={
            "nobs": n,
            "n_alternatives": J,
            "df_model": k_total,
            "df_resid": n - k_total,
            "dependent_var": y,
            "var_cov": V,
            "var_names": names,
            "inference": "z",
            "y": chosen,
            "llobs": llobs,
        },
        diagnostics={
            "Log-Likelihood": ll,
            "Log-Lik. (conditional logit)": ll_cl,
            "LR test of IIA (chi2)": float(lr),
            "Prob > chi2": info["lr_iia_pvalue"],
        },
    )
    state.update(
        frame=df,
        theta=theta,
        vcov=V,
        names=names,
        k_utility=kx + kc,
        nest_names=nest_names,
        nest_of=nest_of,
        free_nests=free,
        common_lambda=bool(common_lambda),
        fixed_lambda=dict(fixed),
    )
    result._choice_state = state  # type: ignore[attr-defined]
    result.predict = functools.partial(  # type: ignore[method-assign]
        bound_nlogit_predict, state
    )
    return result


# Citation: the random-utility-consistent parametrisation used here, set
# against the "non-normalised" one. Mirrors paper.bib.
CausalResult._CITATIONS["nlogit"] = (
    "@article{heiss2002structural,\n"
    "  title={Structural Choice Analysis with Nested Logit Models},\n"
    "  author={Heiss, Florian},\n"
    "  journal={The Stata Journal},\n"
    "  volume={2},\n"
    "  number={3},\n"
    "  pages={227--252},\n"
    "  year={2002},\n"
    "  doi={10.1177/1536867X0200200301}\n"
    "}"
)
