"""Nonparametric kernel regression with several, possibly mixed, regressors.

``sp.npregress`` estimates ``g(x) = E[y | x]`` and its gradient by local
constant, local linear or local quadratic least squares with product
kernels over continuous, unordered and ordered variables, the estimator of
R ``np::npreg`` and of Stata ``npregress kernel``.

References
----------
[@li2007nonparametric], [@racine2004nonparametric], [@henderson2015applied]
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .._input_validation import check_columns, require_choice, require_finite
from ..core._call_record import records_call
from ..core._units import binary_scale
from ..exceptions import DataInsufficient, MethodIncompatibility
from ._np_inference import (
    average_influence,
    bootstrap_chunks,
    bootstrap_counts,
    bootstrap_fit,
)
from ._np_locfit import LocalPolynomial, gradient_criterion
from ._np_mixed import MixedData, ProductKernel, as_name_list, need_rows
from ._np_search import reference_bandwidths, resolve_bandwidth, search_bandwidths
from ._npregress_result import NPRegressResult, average_cov, average_intervals

__all__ = ["npregress", "NPRegressResult"]

_VCE = ("robust", "bootstrap", "none")
_MAX_CV_N = 20_000


@records_call("npregress")
def npregress(
    data: pd.DataFrame,
    y: str,
    x: Union[str, Sequence[str]],
    *,
    unordered: Union[None, str, Sequence[str]] = None,
    ordered: Union[None, str, Sequence[str]] = None,
    degree: int = 1,
    kernel: str = "gaussian",
    order: int = 2,
    unordered_kernel: str = "li-racine",
    ordered_kernel: str = "li-racine",
    bandwidth: Any = "cv",
    gradient_bandwidth: Any = None,
    discrete_terms: str = "kernel",
    vce: str = "robust",
    cluster: Optional[str] = None,
    reps: int = 200,
    seed: Optional[int] = None,
    alpha: float = 0.05,
    nstart: int = 4,
) -> NPRegressResult:
    """Kernel regression of ``y`` on one or more regressors of any type.

    Parameters
    ----------
    data : pandas.DataFrame
        Rows with a missing value in a variable used are dropped.
    y : str
        Outcome.
    x : str or list of str
        Regressors. Numeric columns are continuous; categorical, boolean
        and text columns are unordered (ordered if their dtype is an
        ordered categorical).
    unordered, ordered : str or list of str, optional
        Regressors to treat as unordered / ordered categories whatever
        their dtype.
    degree : {0, 1, 2, 3}, default 1
        Local constant (Nadaraya-Watson), local linear, local quadratic or
        local cubic in the continuous regressors, cross products included.
    kernel : str, default 'gaussian'
        Kernel of the continuous regressors: 'gaussian', 'epan' (the
        unit-variance Epanechnikov: Stata's default, np's
        'epanechnikov'), 'epanechnikov' (support [-1, 1]), 'uniform',
        'triangular', 'biweight', 'triweight', 'cosine', 'raised_cosine'
        (``1 + cos(2 pi u)`` on ``|u| < 1/2``, Stata's ``cosine``), 'parzen'.
    order : {2, 4, 6, 8}, default 2
        Order of the kernel (np ``ckerorder``).
    unordered_kernel : {'li-racine', 'aitchison-aitken'}
        Kernel of unordered variables: 1 for the same category and ``lam``
        otherwise, or ``1 - lam`` and ``lam / (c - 1)``.
    ordered_kernel : {'li-racine', 'wang-van-ryzin', 'racine-li-yan'}
        Kernel of ordered variables: ``lam^|d|``; ``1 - lam`` and ``(1 -
        lam) lam^|d| / 2``; or ``lam^|d|`` normalised over the support.
        ``d`` is the difference of the values of a numeric variable, of
        the positions for labels.
    bandwidth : {'cv', 'aicc', 'rot'}, number, list or dict, default 'cv'
        ``'cv'``: least-squares cross-validation. ``'aicc'``: the corrected
        AIC of Hurvich, Simonoff and Tsai. ``'rot'``: ``1.06 min(sd,
        IQR/1.349) n^(-1/(2 order + q))`` for the ``q`` continuous
        regressors and ``n^(-2/(2 order + q))`` (at most the upper bound)
        for the categorical ones. Numbers are used as given, one per
        regressor in the order of ``x`` or by name; that of a categorical
        regressor is its ``lam``, from 0 (categories apart) to 1 (smoothed
        out), or ``(c - 1) / c`` with the Aitchison-Aitken kernel.
    gradient_bandwidth : 'cv', number, list or dict, optional
        Bandwidths of the continuous regressors for the derivatives.
        Default: those of the fit (as np). ``'cv'``: the gradient-based
        cross-validation of Henderson, Li, Parmeter and Yao, what Stata
        does by default.
    discrete_terms : {'kernel', 'linear'}, default 'kernel'
        ``'kernel'``: categorical regressors enter through their kernel
        only (np). ``'linear'``: their numeric codes also enter the local
        linear fit as regressors, as in Stata ``npregress kernel``; the
        result then depends on how three or more categories are coded.
    vce : {'robust', 'bootstrap', 'none'}, default 'robust'
        ``'robust'``: analytic, robust to heteroskedasticity.
        ``'bootstrap'``: pairs bootstrap at fixed bandwidths with
        percentile intervals (Stata ``vce(bootstrap)``).
    cluster : str, optional
        Cluster the standard errors (or resample clusters).
    reps : int, default 200
        Bootstrap replications.
    seed : int, optional
        Seed of the bootstrap.
    alpha : float, default 0.05
    nstart : int, default 4
        Number of starting points from which the bandwidth search is run.

    Returns
    -------
    NPRegressResult
        Average effects in ``params`` / ``std_errors``, ``fitted``,
        ``gradients``, ``bandwidths``; ``predict()``, ``gradient()``,
        ``margins()``, ``plot()``.

    Notes
    -----
    *Estimator.* At ``x0`` the weighted least squares fit of ``y`` on the
    powers of ``x - x0`` up to ``degree``, with weights the product of the
    kernels. The slopes of the fit are the derivatives; with ``degree=0``
    they are the derivatives of the weighted mean.

    *Bandwidths.* The criterion is minimised from several starting points
    with its exact gradient. A bandwidth far larger than the range of its
    regressor is a result, not a failure: the regressor then enters a
    local linear fit linearly and a local constant fit not at all.

    *Averages.* ``params`` holds sample averages: the mean of the fit, the
    average derivative of each continuous regressor, and for each category
    the average difference from the first category with the other
    regressors as observed.

    *Inference.* The averages have heteroskedasticity-robust standard
    errors from their influence values, ``predict(se=True)`` and
    ``gradient(se=True)`` the jackknife (HC3) form, because few
    observations identify the fit at one point. In simulations with 75
    observations per category the standard errors of the category averages
    were about 10% too small (5% with 150 and some smoothing over the
    categories, the others within 5%); ``vce='bootstrap'`` did not have
    that gap. All of them take the bandwidths as given and ignore the
    smoothing bias, which at the cross-validated bandwidth is of the
    same order as the standard error: pointwise intervals cover the mean of
    the estimator, and cover ``g(x)`` itself less often where it bends.

    *Other software.* With the same bandwidths the fit and the derivatives
    equal np ``npreg`` (``regtype="lc"`` / ``"ll"``; ``ukertype`` and
    ``okertype`` as above), and the criteria equal ``npregbw``'s; the
    minimum found is global more often than that of one local search, so
    selected bandwidths can differ. Stata's ``npregress kernel y x i.a`` is
    ``kernel='epan', discrete_terms='linear', gradient_bandwidth='cv'``.
    Stata stops its search early (``tolerance(1e-4)``) and at a local
    minimum, so pass ``e(meanbwidth)`` and ``e(derivbwidth)`` to
    ``bandwidth`` and ``gradient_bandwidth`` to reproduce its output. With
    categorical regressors its criterion for the derivative bandwidth has a
    further term that is not in its manual, and its ``imaic`` criterion is
    not the published one (np and this function use that).

    .. versionchanged:: 1.62.0
        The bandwidth search runs in rescaled units. It stopped on absolute
        tolerances, so that with an outcome or a regressor in very large or
        very small units it could end away from the minimum.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> n = 250
    >>> df = pd.DataFrame({"k": rng.normal(size=n), "h": rng.uniform(0, 3, n),
    ...                    "region": rng.integers(1, 4, n)})
    >>> df["y"] = np.sin(df.k) + 0.5 * df.h + (df.region == 2) + (
    ...     rng.normal(0, 0.2, n))
    >>> fit = sp.npregress(df, y="y", x=["k", "h", "region"],
    ...                    unordered="region")
    >>> bool(abs(fit.params["h"] - 0.5) < 0.1)
    True
    >>> fit.params.index.tolist()
    ['mean', 'k', 'h', 'region[2 vs 1]', 'region[3 vs 1]']
    >>> new = pd.DataFrame({"k": [0.0], "h": [1.0], "region": [1]})
    >>> bool(abs(fit.predict(new).iloc[0] - 0.5) < 0.2)
    True

    References
    ----------
    [@li2007nonparametric], [@racine2004nonparametric],
    [@hurvich1998smoothing], [@henderson2015gradient],
    [@cattaneo2018kernel], [@henderson2015applied]
    """
    require_choice(
        ordered_kernel,
        ("li-racine", "wang-van-ryzin", "racine-li-yan"),
        argument="ordered_kernel",
        function="npregress",
    )
    fn = "sp.npregress"
    names = as_name_list(x, "x", fn)
    if not names:
        raise MethodIncompatibility(
            f"{fn}: x is empty.", recovery_hint="Name at least one regressor."
        )
    uno, ordr = as_name_list(unordered, "unordered", fn), as_name_list(
        ordered, "ordered", fn
    )
    _check_options(degree, vce, alpha, reps, nstart, discrete_terms)
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(
            f"{fn}: data must be a pandas DataFrame.",
            recovery_hint="Pass the variables as columns of a DataFrame.",
        )
    check_columns(data, {"y": y, "cluster": cluster}, function=fn)
    if y in names:
        raise MethodIncompatibility(
            f"{fn}: the outcome {y!r} is also a regressor.",
            recovery_hint="Remove it from x.",
        )
    kinds = MixedData.declare(data, names, uno, ordr, fn)
    cols = list(dict.fromkeys([y, *names] + ([cluster] if cluster else [])))
    frame = data[cols].dropna()
    need_rows(len(frame), degree + 3, fn)
    if not pd.api.types.is_numeric_dtype(frame[y]):
        raise MethodIncompatibility(
            f"{fn}: the outcome {y!r} is not numeric.",
            recovery_hint="Code it as numbers.",
        )
    require_finite(frame, [y], function=fn)
    yv = frame[y].to_numpy(dtype=float)
    mixed = MixedData.from_frame(frame, names, kinds, fn)
    _check_variation(mixed, fn)
    prod = ProductKernel(mixed, kernel, order, unordered_kernel, ordered_kernel, fn)
    positions = None
    if discrete_terms == "linear":
        positions = [
            np.arange(float(c)) if p is None else p
            for c, p in zip(mixed.n_cat, mixed.positions)
        ]
    lp = LocalPolynomial(prod, mixed.xc, mixed.codes, yv, degree, positions)

    bw, criterion, search = _mean_bandwidths(lp, prod, mixed, bandwidth, nstart)
    bw_grad, grad_info = _gradient_bandwidths(
        lp, prod, mixed, gradient_bandwidth, bw, positions
    )

    g, lev = lp.fit_at_data(bw)
    lost = int(np.sum(~np.isfinite(g)))
    if lost == mixed.n:
        raise DataInsufficient(
            f"{fn}: no local fit is identified at these bandwidths.",
            recovery_hint="Increase the bandwidths or lower the degree.",
        )
    if lost:
        warnings.warn(
            f"{fn}: at {lost} of {mixed.n} observations the local fit is not "
            "identified (too few neighbours within the bandwidth); they are "
            "missing in the fitted values and left out of the averages.",
            RuntimeWarning,
            stacklevel=2,
        )
    resid = yv - g
    groups = None
    if cluster is not None:
        groups = pd.factorize(frame[cluster])[0]
        if groups.max() < 1:
            raise DataInsufficient(
                f"{fn}: {cluster!r} has a single cluster.",
                recovery_hint="Clustered standard errors need at least two.",
            )

    labels, grads, theta, psi = _averages(lp, mixed, bw, bw_grad)
    boot = None
    if vce == "bootstrap":
        boot = _bootstrap(lp, mixed, bw, bw_grad, reps, seed, groups)
        cov = np.atleast_2d(np.cov(boot, rowvar=False, ddof=1))
        label = f"pairs bootstrap, {reps} replications, fixed bandwidths"
    elif vce == "robust":
        cov = average_cov(psi, groups)
        label = "analytic, heteroskedasticity-robust, fixed bandwidths"
    else:
        cov = np.full((len(labels), len(labels)), np.nan)
        label = "none"
    if groups is not None and vce != "none":
        label += f", clustered on {cluster} ({int(groups.max()) + 1} clusters)"

    index = pd.Index(labels)
    params = pd.Series(theta, index=index, name="estimate")
    se = pd.Series(np.sqrt(np.diag(cov)), index=index, name="std_error")
    order_names = [*mixed.c_names, *mixed.d_names]
    keep = np.isfinite(g)
    yb = yv[keep] - yv[keep].mean()
    gb = g[keep] - yv[keep].mean()
    denom = float(yb @ yb) * float(gb @ gb)
    return NPRegressResult(
        params=params,
        std_errors=se,
        vcov=pd.DataFrame(cov, index=index, columns=index),
        conf_int=average_intervals(params, se, boot, float(alpha)),
        fitted=pd.Series(g, index=frame.index, name="fitted"),
        residuals=pd.Series(resid, index=frame.index, name="residual"),
        gradients=pd.DataFrame(grads, index=frame.index, columns=labels[1:]),
        bandwidths=pd.Series(bw, index=order_names)[names],
        gradient_bandwidths=pd.Series(bw_grad, index=order_names)[names],
        r_squared=float(yb @ gb) ** 2 / denom if denom > 0 else float("nan"),
        criterion=criterion,
        nobs=mixed.n,
        degree=lp.degree,
        alpha=float(alpha),
        vce=vce,
        dependent=y,
        regressors=names,
        model_info={
            "kernel": prod.ck.name,
            "kernel_order": prod.ck.order,
            "unordered_kernel": unordered_kernel,
            "ordered_kernel": ordered_kernel,
            "discrete_terms": discrete_terms,
            "kinds": kinds,
            "bandwidth_rule": bandwidth if isinstance(bandwidth, str) else "user",
            "bandwidth_search": search,
            "gradient_bandwidth_rule": grad_info,
            "vce_label": label,
            "n_unidentified": lost,
            "cluster": cluster,
            "reps": reps if vce == "bootstrap" else None,
            "seed": seed,
            "leverage_sum": float(np.nansum(lev)),
            "frame": frame[names],
        },
        lp=lp,
        mixed=mixed,
        bw=bw,
        bw_grad=bw_grad,
        groups=groups,
        boot=boot,
    )


def _check_options(
    degree: Any, vce: str, alpha: Any, reps: Any, nstart: Any, discrete_terms: str
) -> None:
    fn = "sp.npregress"
    if isinstance(degree, bool) or degree not in (0, 1, 2, 3):
        raise MethodIncompatibility(
            f"{fn}: degree must be 0, 1, 2 or 3; got {degree!r}.",
            recovery_hint="0 is local constant, 1 local linear, 2 local quadratic.",
        )
    if vce not in _VCE:
        raise MethodIncompatibility(
            f"{fn}: vce={vce!r} is not available.",
            recovery_hint="Use 'robust', 'bootstrap' or 'none'; cluster= clusters.",
        )
    if discrete_terms not in ("kernel", "linear"):
        raise MethodIncompatibility(
            f"{fn}: discrete_terms={discrete_terms!r} is not available.",
            recovery_hint="Use 'kernel' (R np) or 'linear' (Stata).",
        )
    if not (isinstance(alpha, (int, float)) and 0.0 < float(alpha) < 1.0):
        raise MethodIncompatibility(
            f"{fn}: alpha must lie strictly between 0 and 1; got {alpha!r}.",
            recovery_hint="alpha=0.05 gives 95% intervals.",
        )
    for what, value, low in (("reps", reps, 2), ("nstart", nstart, 1)):
        whole = isinstance(value, (int, np.integer)) and not isinstance(value, bool)
        if not whole or value < low:
            raise MethodIncompatibility(
                f"{fn}: {what} must be a whole number of at least {low}; "
                f"got {value!r}.",
                recovery_hint="Use the default if in doubt.",
            )


def _check_variation(mixed: MixedData, fn: str) -> None:
    flat = [v for v, s in zip(mixed.c_names, np.ptp(mixed.xc, axis=0)) if not s > 0]
    flat += [v for v, c in zip(mixed.d_names, mixed.n_cat) if c < 2]
    if flat:
        raise DataInsufficient(
            f"{fn}: {flat} do not vary in the estimation sample.",
            recovery_hint="Drop constant regressors.",
        )


def _mean_bandwidths(
    lp: LocalPolynomial,
    prod: ProductKernel,
    mixed: MixedData,
    bandwidth: Any,
    nstart: int,
) -> Tuple[np.ndarray, Optional[float], Optional[Dict[str, Any]]]:
    fn = "sp.npregress"
    if not isinstance(bandwidth, str):
        bw = resolve_bandwidth(
            bandwidth, mixed.c_names, mixed.d_names, mixed.names, prod.upper, fn
        )
        return bw, None, None
    rule = bandwidth.lower()
    if rule == "rot":
        p = prod.ck.order
        lam = mixed.n ** (-2.0 / (2.0 * p + prod.q))
        return (
            np.concatenate(
                [
                    reference_bandwidths(mixed.xc, mixed.n, p),
                    np.minimum(lam, prod.upper),
                ]
            ),
            None,
            None,
        )
    if rule not in ("cv", "aicc"):
        raise MethodIncompatibility(
            f"{fn}: bandwidth={bandwidth!r} is not available.",
            recovery_hint="Use 'cv', 'aicc', 'rot' or numbers.",
        )
    if mixed.n > _MAX_CV_N:
        raise MethodIncompatibility(
            f"{fn}: bandwidth={rule!r} compares all pairs of observations many "
            f"times; it is limited to n <= {_MAX_CV_N}.",
            recovery_hint="Use bandwidth='rot', or select bandwidths on a "
            "random subsample and rescale them by (n_sub / n)^(1 / (4 + q)).",
        )
    bw, info = search_bandwidths(
        lambda b, grad: lp.criterion(b, rule, grad),
        prod,
        mixed.xc,
        f"{fn}(bandwidth={rule!r})",
        nstart,
        size=float(np.var(lp.y)) if rule == "cv" else 1.0,
    )
    return bw, float(info["criterion"]), info


def _gradient_bandwidths(
    lp: LocalPolynomial,
    prod: ProductKernel,
    mixed: MixedData,
    value: Any,
    bw: np.ndarray,
    positions: Optional[List[np.ndarray]],
) -> Tuple[np.ndarray, str]:
    """Bandwidths of the derivatives; the discrete ones are those of the fit."""
    fn = "sp.npregress"
    q = prod.q
    if value is None or q == 0:
        return bw, "same as the fit"
    if isinstance(value, str):
        if value.lower() != "cv":
            raise MethodIncompatibility(
                f"{fn}: gradient_bandwidth={value!r} is not available.",
                recovery_hint="Use 'cv', numbers, or None for those of the fit.",
            )
        if lp.degree != 1:
            raise MethodIncompatibility(
                f"{fn}: gradient_bandwidth='cv' is for the local linear fit.",
                recovery_hint="Use degree=1 or give numbers.",
            )
        cubic = LocalPolynomial(prod, lp.x, lp.c, lp.y, 3, positions, additive=True)
        return _search_gradient(lp, cubic, bw, q), "gradient cross-validation"
    given = value
    if hasattr(value, "items"):
        given = {k: v for k, v in dict(value).items() if k not in mixed.d_names}
    out = bw.copy()
    out[:q] = resolve_bandwidth(
        given, mixed.c_names, [], mixed.c_names, np.zeros(0), fn
    )
    return out, "user"


def _search_gradient(
    lp: LocalPolynomial, cubic: LocalPolynomial, bw: np.ndarray, q: int
) -> np.ndarray:
    from scipy.optimize import minimize

    n = lp.n
    sd = np.std(lp.x, axis=0, ddof=1)
    # bandwidths in units of ``unit``, the criterion in those of the squared
    # slopes: the tolerances of the simplex are absolute
    unit = binary_scale(sd)
    sd = sd / unit
    level = float(binary_scale(np.var(lp.y) / np.min(unit) ** 2))

    def f(t: np.ndarray) -> float:
        h = np.exp(np.clip(t, -50.0, np.log(1e4 * sd)))
        v = gradient_criterion(lp, cubic, np.concatenate([unit * h, bw[q:]])) / level
        return v if np.isfinite(v) else 1e10

    # the fit's bandwidth at the rate of the derivative, as Stata starts
    base = np.minimum(bw[:q] / unit, 4.0 * sd) * n ** (
        1.0 / (4.0 + q) - 1.0 / (6.0 + q)
    )
    ref = 1.06 * sd * n ** (-1.0 / (6.0 + q))
    starts = [np.log(base)] + [np.log(c * ref) for c in (0.5, 1.0, 2.0, 4.0)]
    values = [f(s) for s in starts]
    best: Tuple[float, np.ndarray] = (np.inf, starts[0])
    for i in np.argsort(values)[:2]:
        res = minimize(
            f,
            starts[int(i)],
            method="Nelder-Mead",
            options={"xatol": 1e-7, "fatol": 1e-12, "maxfev": 120 * q},
        )
        if res.fun < best[0]:
            best = (float(res.fun), np.asarray(res.x))
    if not best[0] < 1e10:
        raise DataInsufficient(
            "sp.npregress: the local cubic fit of gradient_bandwidth='cv' is "
            "not identified at any bandwidth tried.",
            recovery_hint="Use the gaussian kernel or give numbers.",
        )
    return np.concatenate([unit * np.minimum(np.exp(best[1]), 1e4 * sd), bw[q:]])


def _level_codes(mixed: MixedData) -> List[Tuple[str, int, int]]:
    """``(label, column, level)`` of every contrast against the base level."""
    out = []
    for j, (v, lev) in enumerate(zip(mixed.d_names, mixed.levels)):
        for k in range(1, len(lev)):
            out.append((f"{v}[{lev[k]} vs {lev[0]}]", j, k))
    return out


def _averages(
    lp: LocalPolynomial, mixed: MixedData, bw: np.ndarray, bw_grad: np.ndarray
) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray]:
    """Labels, per-observation effects, sample averages and influence values."""
    x, c = mixed.xc, mixed.codes
    same = bool(np.array_equal(bw, bw_grad)) and lp.q > 0
    first = average_influence(lp, x, c, bw, deriv=same)
    labels, blocks = ["mean", *mixed.c_names], [first]
    if lp.q and not same:
        t, p, v = average_influence(lp, x, c, bw_grad, deriv=True)
        blocks.append((t[1:], p[:, 1:], v[:, 1:]))
    for label, j, k in _level_codes(mixed):
        hi, lo = c.copy(), c.copy()
        hi[:, j], lo[:, j] = k, 0
        blocks.append(average_influence(lp, x, hi, bw, minus=lo))
        labels.append(label)
    theta = np.concatenate([b[0] for b in blocks])
    psi = np.column_stack([b[1] for b in blocks])
    value = np.column_stack([b[2] for b in blocks])
    return labels, value[:, 1:], theta, psi


def _bootstrap(
    lp: LocalPolynomial,
    mixed: MixedData,
    bw: np.ndarray,
    bw_grad: np.ndarray,
    reps: int,
    seed: Optional[int],
    groups: Optional[np.ndarray],
) -> np.ndarray:
    """``(reps, k)`` bootstrap draws of the sample averages."""
    rng = np.random.default_rng(seed)
    counts = bootstrap_counts(lp.n, int(reps), rng, groups)
    contrasts = _level_codes(mixed)
    k = 1 + lp.q + len(contrasts)
    total = np.zeros((int(reps), k))
    weight = np.zeros((int(reps), k))

    def add(col: int, values: np.ndarray, sl: slice) -> None:
        w = counts[sl] * np.isfinite(values)
        total[:, col] += np.sum(w * np.where(w > 0, values, 0.0), axis=0)
        weight[:, col] += w.sum(axis=0)

    same = bool(np.array_equal(bw, bw_grad))
    for sl in bootstrap_chunks(lp, lp.n, int(reps)):
        x0, c0 = mixed.xc[sl], mixed.codes[sl]
        g, d = bootstrap_fit(lp, x0, c0, bw, counts, deriv=same and lp.q > 0)
        add(0, g, sl)
        if lp.q:
            if not same:
                _, d = bootstrap_fit(lp, x0, c0, bw_grad, counts, deriv=True)
            assert d is not None
            for s in range(lp.q):
                add(1 + s, d[:, :, s], sl)
        base: Dict[int, np.ndarray] = {}
        for m, (_, j, lev) in enumerate(contrasts):
            if j not in base:
                lo = c0.copy()
                lo[:, j] = 0
                base[j] = bootstrap_fit(lp, x0, lo, bw, counts)[0]
            hi = c0.copy()
            hi[:, j] = lev
            add(
                1 + lp.q + m,
                bootstrap_fit(lp, x0, hi, bw, counts)[0] - base[j],
                sl,
            )
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.asarray(total / weight)
