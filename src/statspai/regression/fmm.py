"""
Finite mixture of regressions: ``sp.fmm`` (Stata ``fmm``).

The population is a mixture of ``k`` latent classes. Each class has its own
regression of ``y`` on the same covariates (linear with its own error
variance, binary, categorical, count, positive continuous, censored or
duration), and class membership follows a multinomial logit in optional
class covariates, Stata's ``lcprob()``:

    f(y_i | x_i, z_i) = sum_k pi_k(z_i) f_k(y_i | x_i' b_k).

The parameters are estimated by maximum likelihood [@mclachlan2000finite].
EM [@dempster1977maximum] from several starts supplies start values and
Newton-Raphson on the full likelihood takes the best of them to the
maximum, so the reported point is the MLE and its standard errors come from
the observed information matrix (Stata's default), or a robust / cluster
sandwich.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._input_validation import missing_named_columns, weight_rule
from ..core._call_record import records_call
from ..core._collinear import drop_collinear
from ..core._linalg import matrix_rank as _matrix_rank
from ..core.utils import create_design_matrices
from ..exceptions import (
    ColumnNotFound,
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)
from . import _fmm_core as core
from . import _fmm_families as fams
from ._fmm_inference import (
    _check_outcome,
    _cons,
    covariance,
    make_predictor,
    margins,
    mean_frame,
)
from ._fmm_joint import Joint, joint_setup, split_responses, stack_responses
from ._fmm_margins import FMMMargins
from ._fmm_result import FMMResult
from ._fmm_search import (
    _canonical,
    _check_agreement,
    _check_degenerate,
    _check_starts,
    _ll_tol,
    _multistart,
)
from ._optim_helpers import inverse_information, se_from_vcov

_VCE = ("oim", "robust", "cluster")
_ORDER = ("mean", "share", "none")


@records_call("fmm")
@weight_rule("fmm")
def fmm(
    formula: str,
    data: pd.DataFrame,
    k: int,
    *,
    family: Union[str, Mapping[str, str]] = "gaussian",
    class_covariates: Optional[Union[str, Sequence[str]]] = None,
    weights: Optional[str] = None,
    weights_as: Optional[str] = None,
    vce: Optional[str] = None,
    cluster: Optional[str] = None,
    n_starts: int = 10,
    seed: Optional[int] = None,
    max_iter: int = 200,
    tol: float = 1e-8,
    em_iter: int = 30,
    class_order: str = "mean",
    alpha: float = 0.05,
    dispersion: str = "mean",
    ll: Optional[float] = None,
    ul: Optional[float] = None,
    event: Optional[str] = None,
    metric: Optional[str] = None,
    base_value: Any = None,
    lcbase: int = 1,
) -> FMMResult:
    """
    Finite mixture of regressions (Stata ``fmm``).

    Fits ``fmm k, lcprob(z): <command> y x`` by maximum likelihood, with the
    class density chosen by ``family``: linear, logit, probit, cloglog,
    ordered or multinomial logit, Poisson, negative binomial, gamma, tobit
    or a parametric duration model. Every class has its own coefficients on
    the same right-hand side and its own ancillary parameters (error
    variance, dispersion, shape, cutpoints); the class probabilities follow
    a multinomial logit in ``class_covariates``.

    Parameters
    ----------
    formula : str
        Outcome equation, e.g. ``"y ~ x1 + x2"``. Factors, interactions and
        transformations are allowed; every class uses the same terms.
        ``"y1 + y2 ~ x"`` fits several responses with the same classes and
        right-hand side, independent given the class (Stata ``gsem (y1 y2 <-
        x), lclass(C k)``).
    data : pd.DataFrame
        Rows with a missing value in any variable used are dropped.
    k : int
        Number of latent classes (``k = 1`` is the one-class model, useful
        for a likelihood-ratio or BIC comparison).
    family : str or dict, default "gaussian"
        Class density, with the parameterisation of the Stata command in
        brackets: ``"gaussian"`` [``regress``]; ``"logit"``, ``"probit"``,
        ``"cloglog"`` (0 / 1 outcome); ``"poisson"``; ``"nbreg"`` (see
        ``dispersion``); ``"gamma"`` [``glm, family(gamma) link(log)``], a
        positive outcome with mean ``exp(x'b)`` and shape ``exp(-2 logs)``;
        ``"tobit"`` (see ``ll``, ``ul``); ``"ologit"``, ``"oprobit"``,
        ``"mlogit"`` (three or more categories); and the duration models
        ``"weibull"``, ``"exponential"``, ``"lognormal"`` and
        ``"loglogistic"`` [``streg``] (see ``event``, ``metric``). With
        several responses, one name for all of them or a dict by response,
        from the families before ``"ologit"``.
    class_covariates : str or list of str, optional
        Columns that shift the class probabilities (Stata ``lcprob()``). A
        constant is always included.
    weights : str, optional
        Column of non-negative observation weights.
    weights_as : {"frequency", "sampling"}, optional
        How to read ``weights``. ``"frequency"`` (the default reading,
        Stata ``[fw=]`` / ``[iw=]``): the weighted log-likelihood, the
        information matrix and ``N`` (in BIC) scale with the weights.
        ``"sampling"`` (Stata ``[pw=]``): the same estimates with the robust
        sandwich, ``N`` the number of rows.
    vce : {"oim", "robust", "cluster"}, optional
        Covariance: the inverse observed information (default), the
        Huber-White sandwich times ``N/(N-1)``, or the cluster sandwich
        times ``G/(G-1)``, as Stata. ``None`` means ``"oim"``, ``"robust"``
        under ``weights_as="sampling"`` and ``"cluster"`` when ``cluster``
        is given.
    cluster : str, optional
        Cluster identifier for ``vce="cluster"``.
    n_starts : int, default 10
        Number of starts. The first is deterministic (a quantile split of
        the pooled residual, or of the outcome for logit / Poisson); the
        others split the sample along random directions drawn from
        ``seed``. Every start is taken to a maximum by EM and quasi-Newton,
        and Newton-Raphson polishes the one with the best log-likelihood.
    seed : int, optional
        Seed of the random starts. With well-separated classes the result
        does not depend on it.
    max_iter : int, default 200
        Iterations of the final Newton-Raphson from the best start (each
        start's quasi-Newton run is allowed ``20 * max_iter``).
    tol : float, default 1e-8
        Newton-Raphson stops after a step below ``tol * (1 + max|theta|)``.
    em_iter : int, default 30
        EM iterations per start; quasi-Newton (BFGS) then takes each start
        to its maximum.
    class_order : {"mean", "share", "none"}, default "mean"
        How classes are labelled, which fixes the solution among its ``k!``
        relabellings. ``"mean"``: ascending class-specific marginal mean of
        the outcome (``estat lcmean``); ``"share"``: descending marginal
        class probability (``estat lcprob``); ``"none"``: the labels of the
        best start. Class 1 is the base of the membership equation.
    alpha : float, default 0.05
        Level of the reported intervals.
    dispersion : {"mean", "constant"}, default "mean"
        Negative binomial variance, for ``family="nbreg"``: ``"mean"`` is
        NB2, ``mu (1 + alpha mu)`` with ``/lnalpha`` per class;
        ``"constant"`` is NB1, ``mu (1 + delta)`` with ``/lndelta``.
    ll, ul : float, optional
        Lower and upper censoring limits for ``family="tobit"``; at least
        one is required. Outcomes at or beyond a limit are censored there.
    event : str, optional
        Column that is 1 for a failure and 0 for a right-censored duration,
        for the duration families. Omitted, every duration is a failure.
    metric : {"ph", "aft"}, optional
        Weibull and exponential models in the proportional-hazards metric
        (``"ph"``, the default, as ``streg``) or the accelerated
        failure-time metric (``"aft"``, ``streg, time``). Log-normal and
        log-logistic models exist only in the latter.
    base_value : optional
        Base category of ``family="mlogit"``; the first one when omitted, as
        Stata's ``fmm: mlogit`` (``mlogit`` alone takes the most frequent).
    lcbase : int, default 1
        Base class of the membership equation (Stata ``lcbase()``), counted
        in the order ``class_order`` gives. It changes how the membership
        coefficients are reported, not the fit.

    Returns
    -------
    FMMResult
        Coefficients by class (``coef_table(k)``, ``tidy()``), the class
        membership equation, marginal class probabilities and class means
        with delta-method standard errors (``class_probs``,
        ``class_means``), posterior and prior class probabilities per
        observation (``posterior``, ``prior``), ``loglik``, ``aic``,
        ``bic``, ``predict()``, ``margins()`` (Stata ``margins`` after
        ``fmm``: predictive margins and marginal effects, overall or by
        class) and ``summary()``.

    Raises
    ------
    IdentificationFailure
        A class is (numerically) empty at the maximum, or the information
        matrix is singular there.
    NumericalInstability
        Every start ends in a degenerate solution (a Gaussian class whose
        variance collapses onto a few points, where the likelihood is
        unbounded).
    ConvergenceFailure
        Newton-Raphson did not reach Stata's ``nrtolerance`` criterion.

    Notes
    -----
    The mixture likelihood has local maxima. Each start runs ``em_iter``
    EM iterations and then Newton-Raphson; the start log-likelihoods are
    kept in ``start_logliks``. A ``ConvergenceWarning`` is issued when only
    one start reaches the best value, or when starts that reach it disagree
    on the estimates after relabelling (a flat or non-identified maximum).

    Stata's ``fmm: (pointmass y, lcprob(z)) (nbreg y x)``, a class that is
    always zero next to a count class, is the zero-inflated model of
    :func:`statspai.zinb` and :func:`statspai.zip_model`.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 600
    >>> x = rng.normal(size=n)
    >>> c = rng.uniform(size=n) < 0.4
    >>> y = np.where(c, 6 - x, 1 + 2 * x) + rng.normal(size=n)
    >>> df = pd.DataFrame({"y": y, "x": x})
    >>> res = sp.fmm("y ~ x", df, k=2, seed=1)
    >>> res.class_probs["estimate"].round(1).tolist()
    [0.6, 0.4]
    >>> round(float(res.params["y:1.Class#x"]))
    2

    References
    ----------
    [@mclachlan2000finite; @dempster1977maximum]
    """
    responses, rhs = split_responses(formula)
    joint = None
    metric_key: Optional[str] = None
    disp: Optional[str]
    if len(responses) > 1:
        if event is not None or metric is not None or base_value is not None:
            raise MethodIncompatibility(
                "fmm: event=, metric= and base_value= need a single response.",
                recovery_hint="Drop them, or fit one response.",
            )
        disp = str(dispersion).lower()
        if disp not in ("mean", "constant"):
            raise MethodIncompatibility(
                f"fmm: dispersion must be 'mean' or 'constant'; got {dispersion!r}.",
                recovery_hint="Use 'mean' for NB2 and 'constant' for NB1.",
            )
        joint = joint_setup(responses, family, data.columns, disp, ll, ul)
        fam = "joint"
        formula_fit = f"{responses[0]} ~ {rhs}"
    else:
        if not isinstance(family, str):
            family = str(family.get(responses[0], "gaussian"))
        fam, disp, metric_key = _resolve_family(
            family, dispersion, metric, event, ll, ul
        )
        formula_fit = formula
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) < 1:
        raise MethodIncompatibility(
            f"fmm: k must be a positive integer; got {k!r}.",
            recovery_hint="Pass the number of latent classes, e.g. k=2.",
        )
    K = int(k)
    order_key = str(class_order).lower()
    if order_key not in _ORDER:
        raise MethodIncompatibility(
            f"fmm: class_order must be one of {list(_ORDER)}; got {class_order!r}.",
            recovery_hint="Use class_order='mean', 'share' or 'none'.",
        )
    if isinstance(lcbase, bool) or lcbase not in range(1, K + 1):
        raise MethodIncompatibility(
            f"fmm: lcbase must be a class from 1 to {K}; got {lcbase!r}.",
            recovery_hint="Pass the number of the base class, e.g. lcbase=2.",
        )
    if int(n_starts) < 1:
        raise MethodIncompatibility(
            f"fmm: n_starts must be at least 1; got {n_starts!r}.",
            recovery_hint="Use n_starts=10 or more for a mixture likelihood.",
        )
    if not 0.0 < float(alpha) < 1.0:
        raise MethodIncompatibility(f"fmm: alpha must lie in (0, 1); got {alpha!r}.")

    from ..core._agent_summary import resolve_weights_as

    w_read = resolve_weights_as(
        weights_as, has_weights=weights is not None, native="frequency", entry="sp.fmm"
    )
    sampling = w_read == "sampling"
    vce_key = _resolve_vce(vce, cluster, sampling)

    zcols = (
        [class_covariates]
        if isinstance(class_covariates, str)
        else list(class_covariates or [])
    )
    extra = zcols + [c for c in (weights, cluster, event) if c is not None]
    extra += responses if joint is not None else []
    missing = missing_named_columns(
        {
            "class_covariates": zcols,
            "weights": weights,
            "cluster": cluster,
            "event": event,
        },
        data.columns,
    )
    if missing:
        raise ColumnNotFound(
            f"fmm: column(s) {sorted(map(str, missing.values()))} not in data.",
            recovery_hint="Check the spelling against data.columns.",
            diagnostics={"missing": {k_: str(v) for k_, v in missing.items()}},
        )

    frame = data.reset_index(drop=True)
    levels: Optional[np.ndarray] = None
    if fam in fams.CATEGORICAL:
        frame, levels = fams.code_categories(formula, frame)
    keep = (
        frame[extra].notna().all(axis=1)
        if extra
        else pd.Series(True, index=frame.index)
    )
    y_df, X_df = create_design_matrices(formula_fit, frame.loc[keep])
    rows = np.asarray(y_df.index)
    orig_index = data.index[rows]
    y = np.asarray(y_df, dtype=float).ravel()
    depvar = str(y_df.columns[0]) if hasattr(y_df, "columns") else "y"
    X, xnames, omitted, _ = drop_collinear(
        np.asarray(X_df, dtype=float),
        [str(c) for c in X_df.columns],
        "fmm",
        formula=formula_fit,
        design_info=getattr(X_df, "design_info", None),
    )
    xnames = [_cons(c) for c in xnames]
    if fam in ("ologit", "oprobit") and "_cons" in xnames:
        # the cutpoints take the place of the constant
        X = X[:, [i for i, c in enumerate(xnames) if c != "_cons"]]
        xnames = [c for c in xnames if c != "_cons"]
    sub = frame.loc[rows]
    Z = np.column_stack(
        [sub[c].to_numpy(dtype=float) for c in zcols] + [np.ones(len(rows))]
    )
    znames = [str(c) for c in zcols] + ["_cons"]
    if zcols and _matrix_rank(Z) < Z.shape[1]:
        raise IdentificationFailure(
            "fmm: the class covariates are collinear (with each other or the "
            "constant).",
            recovery_hint="Drop the redundant class covariate.",
            diagnostics={"class_covariates": zcols},
        )
    w = np.ones(len(rows)) if weights is None else sub[weights].to_numpy(dtype=float)
    if np.any(w < 0) or not np.all(np.isfinite(w)) or w.sum() <= 0:
        raise MethodIncompatibility(
            "fmm: weights must be finite and non-negative with a positive sum.",
            recovery_hint="Drop or fix the rows with negative weights.",
        )
    ydata: Dict[str, np.ndarray] = {}
    density: Optional[fams.Family]
    if joint is not None:
        density = joint
        ydata["ys"] = stack_responses(responses, sub)
        depvar = ", ".join(responses)
    else:
        density = fams.make_family(fam, disp, metric_key, ll, ul, levels, base_value)
    if fam in fams.SURVIVAL:
        ydata["event"] = (
            np.ones(len(rows)) if event is None else sub[event].to_numpy(dtype=float)
        )
    _check_outcome(y, fam)
    if density is not None:
        density.check(y, ydata)
    n_aux = len(density.aux) if density is not None else int(fam == "gaussian")
    n_eq = density.m if density is not None else 1
    n_params = (K - 1) * Z.shape[1] + K * (X.shape[1] * n_eq + n_aux)
    if len(y) <= n_params:
        raise DataInsufficient(
            f"fmm: {len(y)} observations for {n_params} parameters.",
            recovery_hint="Use fewer classes or fewer covariates.",
            diagnostics={"n_obs": int(len(y)), "n_params": int(n_params)},
        )
    model = core.MixtureModel(y, X, Z, K, fam, w, density, ydata)

    best, starts, failures = _multistart(
        model, int(n_starts), seed, int(em_iter), int(max_iter), float(tol)
    )
    theta, order = _canonical(model, best["theta"], order_key)
    theta, loglik, H, it_final, info = core.newton(model, theta, 5, float(tol))
    core.require_converged(info["nr"])
    _check_degenerate(model, theta, xnames)
    _check_starts(starts, loglik, n_starts)

    scores = model.scores(theta)
    clusters = sub[cluster].to_numpy() if cluster is not None else None
    V, n_clusters = covariance(H, scores, w, vce_key, sampling, clusters)
    spread = _check_agreement(
        model, starts, theta, loglik, order_key, Ainv=inverse_information(H)
    )

    aux_names = density.aux if density is not None else ["var"]
    names = _param_names(
        K, depvar, _term_names(xnames, density), znames, aux_names[:n_aux], int(lcbase)
    )
    if joint is not None:
        names = _joint_names(names, joint)
    est, J = _reported(model, theta, int(lcbase))
    Vr = J @ V @ J.T
    params = pd.Series(est, index=names)
    ses = pd.Series(se_from_vcov(Vr), index=names)

    n_ic = float(w.sum()) if (weights is not None and not sampling) else float(len(y))
    aic = -2.0 * loglik + 2.0 * model.size
    bic = -2.0 * loglik + np.log(n_ic) * model.size
    probs, means = margins(model, theta, V, float(alpha))

    with np.errstate(all="ignore"):
        _, log_pi, post, _, _ = model.joint(theta)
    labels = [f"{j}.Class" for j in range(1, K + 1)]
    fitted = model.class_mean(theta)

    tmp = FMMResult(
        formula=formula,
        depvar=depvar,
        family=fam if joint is None else joint.label,
        k=K,
        params=params,
        std_errors=ses,
        vcov=pd.DataFrame(Vr, index=names, columns=names),
        class_probs=probs,
        class_means=means,
        class_tables={},
        membership_table=pd.DataFrame(),
        posterior=pd.DataFrame(post, index=orig_index, columns=labels),
        prior=pd.DataFrame(np.exp(log_pi), index=orig_index, columns=labels),
        fitted=mean_frame(model, fitted, orig_index, labels),
        loglik=float(loglik),
        aic=float(aic),
        bic=float(bic),
        n_obs=int(round(n_ic)),
        n_ic=n_ic,
        df_model=int(model.size),
        vce=vce_key,
        converged=True,
        iterations=int(best["iterations"] + it_final),
        alpha=float(alpha),
        class_order=order_key,
        start_logliks=[s["ll"] for s in starts],
    )
    tidy = tmp.tidy()
    for j in range(1, K + 1):
        part = tidy[(tidy["class"] == j) & (tidy["equation"] != "class")]
        tmp.class_tables[j] = _table(part)
    mem = tidy[tidy["equation"] == "class"]
    tmp.membership_table = _table(mem, with_class=True) if len(mem) else pd.DataFrame()
    tmp.model_info.update(
        {
            "model_type": "FMM",
            "family": fam,
            "k": K,
            "formula": formula,
            "class_covariates": zcols,
            "weights": weights,
            "weights_as": w_read or ("frequency" if weights is not None else None),
            "vce": vce_key,
            "cluster": cluster,
            "n_clusters": n_clusters,
            "class_order": order_key,
            "relabelling": [int(o) + 1 for o in order],
            "omitted": omitted,
            "n_starts": int(n_starts),
            "seed": seed,
            "lcbase": int(lcbase),
            "event": event,
            "metric": metric_key,
            "dispersion": disp,
            "outcomes": list(density.outcomes) if density is not None else [],
        }
    )
    tmp.diagnostics.update(
        {
            "start_logliks": [s["ll"] for s in starts],
            "failed_starts": failures,
            "n_best": int(
                sum(abs(s["ll"] - loglik) <= _ll_tol(loglik) for s in starts)
            ),
            "nr_criterion": info["nr"],
            "best_starts_max_gap_se": spread,
            "min_class_share": float(probs["estimate"].min()),
        }
    )
    design = getattr(X_df, "design_info", None)
    tmp._predictor = make_predictor(
        model,
        theta,
        formula_fit,
        xnames,
        zcols,
        labels,
        design,
        event,
        levels,
        responses if joint is not None else None,
    )
    tmp._margins = FMMMargins(
        model=model,
        theta=theta,
        V=V,
        formula=formula_fit,
        xnames=xnames,
        zcols=zcols,
        frame=_variables_used(formula, sub, zcols),
        depvar=depvar,
        alpha=float(alpha),
        design=design,
    )
    return tmp


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _resolve_vce(vce: Optional[str], cluster: Optional[str], sampling: bool) -> str:
    if vce is None:
        key = "cluster" if cluster is not None else ("robust" if sampling else "oim")
    else:
        key = str(vce).lower()
    if key not in _VCE:
        raise MethodIncompatibility(
            f"fmm: vce must be one of {list(_VCE)}; got {vce!r}.",
            recovery_hint="Use vce='oim', 'robust' or 'cluster' with cluster=.",
        )
    if key == "cluster" and cluster is None:
        raise MethodIncompatibility(
            "fmm: vce='cluster' needs cluster=<column>.",
            recovery_hint="Pass the cluster identifier, e.g. cluster='firm'.",
        )
    if cluster is not None and key != "cluster":
        raise MethodIncompatibility(
            f"fmm: cluster= was given with vce={key!r}.",
            recovery_hint="Use vce='cluster' (or leave vce unset) with cluster=.",
        )
    if sampling and key == "oim":
        raise MethodIncompatibility(
            "fmm: sampling weights need a robust or cluster covariance; the "
            "inverse information is not a valid variance under them (Stata "
            "refuses vce(oim) with pweights).",
            recovery_hint="Leave vce unset, or use vce='robust' / 'cluster'.",
        )
    return key


def _resolve_family(
    family: str,
    dispersion: str,
    metric: Optional[str],
    event: Optional[str],
    ll: Optional[float],
    ul: Optional[float],
) -> Tuple[str, Optional[str], Optional[str]]:
    """``(family, dispersion, metric)`` after checking the options that
    belong to one family only."""
    fam = str(family).lower()
    if fam not in fams.FAMILY_NAMES:
        raise MethodIncompatibility(
            f"fmm: family must be one of {list(fams.FAMILY_NAMES)}; got {family!r}.",
            recovery_hint="Use family='gaussian', 'logit', 'poisson', 'nbreg', "
            "'gamma', 'tobit', 'ologit', 'mlogit' or a duration family.",
            diagnostics={"family": family},
        )
    disp = str(dispersion).lower()
    if disp not in ("mean", "constant"):
        raise MethodIncompatibility(
            f"fmm: dispersion must be 'mean' or 'constant'; got {dispersion!r}.",
            recovery_hint="Use 'mean' for NB2 and 'constant' for NB1.",
        )
    if disp == "constant" and fam != "nbreg":
        raise MethodIncompatibility(
            f"fmm: dispersion= applies to family='nbreg', not {family!r}.",
            recovery_hint="Use family='nbreg', or drop dispersion=.",
        )
    if (ll is not None or ul is not None) and fam != "tobit":
        raise MethodIncompatibility(
            f"fmm: ll= and ul= apply to family='tobit', not {family!r}.",
            recovery_hint="Use family='tobit', or drop the limits.",
        )
    if fam == "tobit":
        if ll is None and ul is None:
            raise MethodIncompatibility(
                "fmm: family='tobit' needs a censoring limit.",
                recovery_hint="Pass ll=0 for an outcome censored from below at 0.",
            )
        if ll is not None and ul is not None and not float(ll) < float(ul):
            raise MethodIncompatibility(
                f"fmm: ll={ll!r} must be below ul={ul!r}.",
                recovery_hint="Swap the limits.",
            )
    if fam not in fams.SURVIVAL:
        if event is not None or metric is not None:
            raise MethodIncompatibility(
                f"fmm: event= and metric= apply to the duration families "
                f"{list(fams.SURVIVAL)}, not {family!r}.",
                recovery_hint="Drop them, or choose a duration family.",
            )
        return fam, (disp if fam == "nbreg" else None), None
    ph_able = fam in ("weibull", "exponential")
    key = str(metric).lower() if metric is not None else ("ph" if ph_able else "aft")
    if key not in ("ph", "aft") or (key == "ph" and not ph_able):
        raise MethodIncompatibility(
            f"fmm: metric={metric!r} is not available for family={family!r}.",
            recovery_hint="Use 'ph' or 'aft' for 'weibull' and 'exponential', "
            "'aft' for 'lognormal' and 'loglogistic'.",
        )
    return fam, None, key


def _term_names(xnames: List[str], density: Optional[fams.Family]) -> List[str]:
    """Coefficient names of one class: ``[level]x`` per equation of a
    multinomial logit."""
    if isinstance(density, Joint):
        return [f"[{r}]{x}" for r in density.outcomes for x in xnames]
    if not isinstance(density, fams.Multinomial):
        return xnames
    return [f"[{density.outcomes[j]}]{x}" for j in density.eqs for x in xnames]


def _joint_names(names: List[str], joint: Joint) -> List[str]:
    """``"y1, y2:2.Class#[y1]x"`` to ``"y1:2.Class#x"``."""
    out = []
    for n in names:
        head, sep, term = n.partition("#[")
        if sep and not n.startswith("/"):
            resp, _, x = term.partition("]")
            n = f"{resp}:{head.rsplit(':', 1)[1]}#{x}"
        out.append(n)
    return out


def _param_names(
    K: int,
    depvar: str,
    terms: List[str],
    znames: List[str],
    aux: List[str],
    base: int,
) -> List[str]:
    others = [j for j in range(1, K + 1) if j != base]
    names = [f"{j}.Class:{z}" for j in others for z in znames]
    names += [f"{depvar}:{j}.Class#{x}" for j in range(1, K + 1) for x in terms]
    for a in aux:
        shown = f"var(e.{depvar})" if a == "var" else a
        names += [f"/{shown}#{j}.Class" for j in range(1, K + 1)]
    return names


def _reported(
    model: core.MixtureModel, theta: np.ndarray, base: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Parameters as reported, and their Jacobian in ``theta``: error
    variances for log standard deviations, and the membership equation
    against class ``base``."""
    est = theta.copy()
    J = np.eye(model.size)
    for a in model.variances:
        first = model.n_gamma + model.n_beta + a * model.K
        sl = slice(first, first + model.K)
        var = np.exp(2.0 * theta[sl])
        est[sl] = var
        J[sl, sl] = np.diag(2.0 * var)
    if base != 1 and model.K > 1:
        # gamma_j (against class 1) becomes gamma_j - gamma_base
        K = model.K
        full = np.zeros((K, K - 1))
        full[1:] = np.eye(K - 1)
        T = np.delete(full - full[[base - 1]], base - 1, axis=0)
        block = np.kron(T, np.eye(model.q))
        g = slice(0, model.n_gamma)
        est[g] = block @ theta[g]
        J[g, g] = block
    return est, J


def _variables_used(formula: str, sub: pd.DataFrame, zcols: List[str]) -> pd.DataFrame:
    """Estimation rows of the columns the model reads."""
    import re

    words = set(re.findall(r"[^\W\d]\w*", formula))
    quoted = re.findall(r"`([^`]+)`|Q\(['\"]([^'\"]+)['\"]\)", formula)
    words |= {a or b for a, b in quoted}
    cols = [c for c in sub.columns if str(c) in words or c in zcols]
    if formula.split("~", 1)[-1].strip() == ".":
        cols = list(sub.columns)
    return sub[cols].copy()


def _table(part: pd.DataFrame, with_class: bool = False) -> pd.DataFrame:
    cols = ["estimate", "std_error", "statistic", "p_value", "conf_low", "conf_high"]
    t = part.copy()
    if with_class:
        t.index = pd.MultiIndex.from_arrays(
            [t["class"], t["term"]], names=["class", "term"]
        )
    else:
        t.index = pd.Index(t["term"].tolist(), name="term")
    return t[cols]
