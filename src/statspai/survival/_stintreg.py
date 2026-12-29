"""Parametric regression for interval-censored durations (Stata
``stintreg``).

The duration ``T`` of each row is known to lie in ``(lower, upper]``. With
``S`` the survivor function of the chosen family, the contributions are

* interval-censored: ``log{S(lower) - S(upper)}``;
* left-censored (``lower`` missing or 0): ``log{1 - S(upper)}``;
* right-censored (``upper`` missing or infinite): ``log S(lower)``;
* exact (``lower == upper``): ``log f(lower)``.

The families and their parameters live in :mod:`._families`.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from .._aliases import accepts_aliases
from .._frame_input import accepts_frames
from ..core._call_record import records_call
from ..core._linalg import lstsq as _lstsq
from ..core.results import EconometricResults
from ..exceptions import (
    ColumnNotFound,
    ConvergenceWarning,
    DataInsufficient,
    MethodIncompatibility,
)
from . import _families as fam
from . import _param_common as pc

__all__ = ["stintreg", "StintregResult"]

_DISTS = (
    "exponential",
    "weibull",
    "gompertz",
    "lognormal",
    "loglogistic",
    "ggamma",
)


class StintregResult(EconometricResults):
    """Result of :func:`sp.stintreg`.

    An :class:`~statspai.core.results.EconometricResults` whose ``params``
    hold the coefficients and the ancillary parameters on their estimation
    scale, with :meth:`predict` for durations, survivor functions and
    hazards. ``model_info`` counts the four kinds of rows (``n_interval``,
    ``n_left_censored``, ``n_right_censored``, ``n_uncensored``).

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> t = rng.weibull(1.5, 200) * 4
    >>> df = pd.DataFrame({"lo": np.floor(t), "hi": np.floor(t) + 1})
    >>> fit = sp.stintreg("lo + hi ~ 1", data=df)
    >>> fit.model_info["n_interval"] + fit.model_info["n_left_censored"]
    200
    >>> fit.predict(what="survival", times=[0.0, 100.0]).round(3).iloc[0].tolist()
    [1.0, 0.0]
    """

    _state: Dict[str, Any] = {}

    def _linear(
        self, data: Optional[pd.DataFrame]
    ) -> Tuple[np.ndarray, Tuple[np.ndarray, ...], Any]:
        st = self._state
        theta = np.asarray(st["theta"], dtype=float)
        if data is None:
            designs, index = st["designs"], st["index"]
        else:
            designs = [
                pc.new_design(names, rhs, st["levels"], data, "stintreg")
                for names, rhs in zip(st["names"], st["rhs"])
            ]
            index = data.index
        out, pos = [], 0
        for D in designs:
            out.append(D @ theta[pos : pos + D.shape[1]])
            pos += D.shape[1]
        return out[0], tuple(out[1:]), index

    @accepts_frames
    def predict(  # type: ignore[override]
        self,
        data: Optional[pd.DataFrame] = None,
        what: str = "median",
        alpha: float = 0.05,
        *,
        newdata: Optional[pd.DataFrame] = None,
        times: Any = None,
    ) -> Any:
        """Predicted durations, survivor functions and hazards.

        Parameters
        ----------
        data : pd.DataFrame, optional
            New rows; the estimation sample by default.
        what : {'median', 'mean', 'xb', 'survival', 'hazard'}
            ``'median'`` (Stata ``predict, median time``) and ``'mean'``
            (``mean time``) of the duration, the linear predictor, or the
            survivor / hazard function at ``times``. The mean is NaN where
            it does not exist.
        alpha : float
            Unused; kept for the common ``predict`` signature.
        newdata : pd.DataFrame, optional
            Alias of ``data``.
        times : sequence of float
            Positive time points, required for ``'survival'`` and
            ``'hazard'``.

        Returns
        -------
        pd.Series or pd.DataFrame
            One value per row, or one column per time point.
        """
        if newdata is not None:
            data = newdata
        kinds = ("median", "mean", "xb", "survival", "hazard")
        if what not in kinds:
            raise MethodIncompatibility(
                f"stintreg.predict(): what must be one of {kinds}; got {what!r}."
            )
        eta, anc, index = self._linear(data)
        family, metric = self._state["family"], self._state["metric"]
        if what == "xb":
            return pd.Series(eta, index=index, name="xb")
        if what in ("median", "mean"):
            values = fam.distribution_summary(family, metric, eta, anc)[what]
            return pd.Series(values, index=index, name=what)
        if times is None:
            raise MethodIncompatibility(
                f"stintreg.predict(what={what!r}) needs times=.",
                recovery_hint="Pass the time points, e.g. times=[1, 5, 10].",
            )
        grid = np.atleast_1d(np.asarray(times, dtype=float))
        if np.any(grid < 0) or not np.all(np.isfinite(grid)):
            raise MethodIncompatibility(
                "stintreg.predict(): times must be finite and non-negative."
            )
        cols = {}
        for t in grid:
            at = np.full(eta.shape, max(float(t), 1e-300))
            log_f, log_S = fam.family_parts(family, metric, at, eta, anc)
            cols[float(t)] = np.exp(log_S if what == "survival" else log_f - log_S)
        return pd.DataFrame(cols, index=index)


def _read_bounds(
    data: pd.DataFrame, lower: str, upper: str, epsilon: float
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Bounds and the four masks; rows with no information are ``none``."""
    lo = data[lower].to_numpy(dtype=float)
    hi = data[upper].to_numpy(dtype=float)
    hi = np.where(np.isposinf(hi), np.nan, hi)
    if np.any(lo < 0) or np.any(hi < 0) or np.any(np.isinf(lo)):
        raise MethodIncompatibility(
            "stintreg: the interval bounds must be non-negative times; use a "
            "missing upper bound for right-censoring.",
            recovery_hint="Fix the negative or infinite lower bounds.",
            diagnostics={
                "n_negative": int(np.sum((lo < 0) | (hi < 0))),
                "n_infinite_lower": int(np.isinf(lo).sum()),
            },
        )
    lo = np.where(lo == 0, np.nan, lo)  # (0, u] is left-censoring at u
    none = np.isnan(lo) & np.isnan(hi)
    both = ~np.isnan(lo) & ~np.isnan(hi)
    with np.errstate(invalid="ignore"):
        bad = (both & (lo > hi)) | (np.isnan(lo) & (hi == 0))
        point = both & ~bad & (hi - lo < max(epsilon, 5e-324))
    if bad.any():
        raise MethodIncompatibility(
            f"stintreg: {int(bad.sum())} row(s) have {lower} > {upper}, or an "
            "upper bound of zero.",
            recovery_hint="Swap or fix the bounds.",
            diagnostics={"n_inverted": int(bad.sum())},
        )
    masks = {
        "point": point,
        "left": np.isnan(lo) & ~np.isnan(hi),
        "right": ~np.isnan(lo) & np.isnan(hi),
        "interval": both & ~point,
        "none": none,
    }
    return lo, hi, masks


def _starts(
    family: str,
    metric: str,
    X: np.ndarray,
    mid: np.ndarray,
    censored: np.ndarray,
    sizes: Sequence[int],
) -> List[np.ndarray]:
    """Starting values from a regression on log midpoints (AFT) or the
    event rate (PH); the ancillary covariates start at zero."""
    tail = [np.zeros(q) for q in sizes[1:]]
    y = np.log(mid)
    b = _lstsq(X, y, rcond=None)[0]
    s = max(float(np.std(y - X @ b)), 0.05)
    if metric == "ph":
        zero = np.zeros(X.shape[1])
        zero[0] = -float(np.log(np.mean(mid)))
        if family != "weibull":
            return [np.concatenate([zero] + tail)]
        ln_p = -float(np.log(s))
        tail[0][0] = ln_p
        p = float(np.exp(ln_p))
        flat = [np.zeros(q) for q in sizes[1:]]
        return [np.concatenate([-b * p] + tail), np.concatenate([zero] + flat)]
    if family == "exponential":
        return [b]
    tail[0][0] = np.log(s)
    out = []
    for kappa in (0.7, 0.0, -0.5) if family == "ggamma" else (None,):
        parts = [v.copy() for v in tail]
        if kappa is not None:
            parts[1][0] = kappa
        out.append(np.concatenate([b] + parts))
    return out


@records_call("stintreg")
@accepts_aliases(robust="vce")
def stintreg(
    formula: Optional[str] = None,
    data: Optional[pd.DataFrame] = None,
    lower: Optional[str] = None,
    upper: Optional[str] = None,
    x: Optional[List[str]] = None,
    dist: str = "weibull",
    metric: Optional[str] = None,
    ancillary: Optional[List[str]] = None,
    ancillary2: Optional[List[str]] = None,
    vce: str = "nonrobust",
    cluster: Optional[str] = None,
    epsilon: float = 1e-6,
    alpha: float = 0.05,
) -> StintregResult:
    """
    Parametric survival regression for interval-censored durations.

    The event time of each row is only known to lie in ``(lower, upper]``,
    as when patients are examined at intervals or a duration is recorded in
    bands. Stata's ``stintreg x1 x2, interval(lower upper)
    distribution(weibull)``; R ``survreg(Surv(lower, upper, type =
    "interval2"))`` and ``icenReg::ic_par``.

    Parameters
    ----------
    formula : str, optional
        ``'lower + upper ~ x1 + C(g)'`` or ``'Surv(lower, upper) ~ x1'``.
        Factor, interaction and transformed terms become columns. ``~ 1``
        fits the constant alone. The data may also come first.
    data : pd.DataFrame
    lower, upper : str
        Columns with the last time the event had not occurred and the first
        time it had. A missing or zero ``lower`` is left-censoring at
        ``upper``, a missing or infinite ``upper`` is right-censoring at
        ``lower``, equal bounds are an exact time. Rows with neither bound
        are dropped.
    x : list of str, optional
        Covariate columns (instead of ``formula``).
    dist : {'weibull', 'exponential', 'gompertz', 'lognormal', \
'loglogistic', 'ggamma'}
        Distribution of the duration; ``'ggamma'`` is the generalized
        gamma, which nests the Weibull (``kappa = 1``) and the lognormal
        (``kappa = 0``).
    metric : {'aft', 'ph'}, optional
        ``'aft'`` (default) models ``log T = x'b + sigma e``. ``'ph'`` is
        the log hazard ratio form of the Weibull and the exponential, which
        is what Stata prints by default for these two (``stintreg, time``
        is the AFT form), and the only form of the Gompertz.
    ancillary : list of str, optional
        Covariates of the first ancillary parameter, Stata
        ``ancillary(varlist)``: ``log(sigma)``, ``ln_p`` (Weibull in the PH
        metric) or ``gamma`` (Gompertz) becomes linear in them, with a
        constant. Reported as ``'log(sigma):z'``.
    ancillary2 : list of str, optional
        Covariates of ``kappa`` of the generalized gamma (Stata
        ``anc2()``).
    vce : str, default 'nonrobust'
        ``'nonrobust'`` (observed information), ``'robust'``, ``'cluster
        g'`` or ``'opg'``. ``robust=`` is an alias.
    cluster : str, optional
        Cluster column; implies the cluster sandwich.
    epsilon : float, default 1e-6
        Rows with ``upper - lower < epsilon`` count as exact times at
        ``lower``, as in Stata.
    alpha : float, default 0.05
        One minus the coverage of the intervals.

    Returns
    -------
    StintregResult
        Coefficients and ancillary parameters (``log(sigma)``, ``kappa``,
        ``ln_p``, ``gamma``) with standard errors; ``predict()`` for the
        median, mean, survivor and hazard functions. The log-likelihood
        uses the density of ``t`` for exact rows, as R ``survreg`` and
        :func:`sp.survreg`; ``model_info['ll_log_time']`` uses the density
        of ``log t`` there, which is what Stata prints (except for the
        log-logistic, where Stata prints the former).

    Notes
    -----
    Imputing the midpoint and fitting an ordinary duration model
    understates the uncertainty and is biased when the intervals are wide;
    this likelihood uses only that the event happened between the two
    examinations. It assumes the examination times carry no information
    on the event time beyond the interval.

    References
    ----------
    [@odell1992maximum], [@lindsey1998methods], [@prentice1974log]

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> n = 300
    >>> df = pd.DataFrame({"treat": rng.integers(0, 2, n).astype(float)})
    >>> t = np.exp(1.0 + 0.5 * df["treat"]) * rng.weibull(1.5, n)
    >>> df["last_ok"] = np.floor(t)            # yearly examinations
    >>> df["first_event"] = df["last_ok"] + 1
    >>> df.loc[df["last_ok"] >= 5, "first_event"] = np.nan  # end of study
    >>> df.loc[df["last_ok"] >= 5, "last_ok"] = 5
    >>> fit = sp.stintreg("last_ok + first_event ~ treat", data=df)
    >>> list(fit.params.index)
    ['_cons', 'treat', 'log(sigma)']
    >>> bool(fit.params["treat"] > 0)
    True
    """
    from ..core._collinear import drop_collinear_names
    from ..core._vcov import ml_vcov
    from ..core._vcov_spec import parse_se_request
    from ..regression._count_vce import opg_vcov, split_opg_request
    from ..regression._optim_helpers import (
        inverse_information,
        ml_newton_polish,
        newton_converged,
        require_two_clusters,
        se_from_vcov,
    )
    from .models import _information_defect

    if isinstance(formula, pd.DataFrame):
        formula, data = (data if isinstance(data, str) else None), formula
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility("stintreg: data must be a DataFrame.")
    rhs: Optional[str] = None
    if formula is not None:
        if x is not None or lower is not None or upper is not None:
            raise MethodIncompatibility(
                "stintreg: pass formula= or lower= / upper= / x=, not both."
            )
        bounds, rhs = pc.split_formula(formula, "stintreg")
        if len(bounds) != 2:
            raise MethodIncompatibility(
                f"stintreg: the left-hand side of {formula!r} must name the "
                "lower and the upper bound.",
                recovery_hint="Write 'lower + upper ~ x1 + x2'.",
            )
        lower, upper = bounds
        data, x = pc.expand_rhs(rhs, data, "stintreg")
    if lower is None or upper is None:
        raise MethodIncompatibility(
            "stintreg: the two interval bounds are needed.",
            recovery_hint="Pass formula='lower + upper ~ x' or lower= and upper=.",
        )
    family = fam.canonical_dist(dist)
    if family not in _DISTS:
        raise MethodIncompatibility(
            f"stintreg: dist={dist!r} is not available; use one of {list(_DISTS)}."
        )
    if metric is None:
        metric = "ph" if family == "gompertz" else "aft"
    if metric not in ("aft", "ph"):
        raise MethodIncompatibility(
            f"stintreg: metric must be 'aft' or 'ph', got {metric!r}."
        )
    if family not in (fam.PH_FAMILIES if metric == "ph" else fam.AFT_FAMILIES):
        raise MethodIncompatibility(
            f"stintreg: the {family} model has no metric={metric!r} form.",
            recovery_hint="Leave metric unset.",
            diagnostics={"dist": family, "metric": metric},
        )
    n_anc = fam.n_ancillary(family)
    anc1, anc2 = pc.as_list(ancillary), pc.as_list(ancillary2)
    if (anc1 and n_anc < 1) or (anc2 and n_anc < 2):
        raise MethodIncompatibility(
            f"stintreg: the {family} model has {n_anc} ancillary parameter(s); "
            "ancillary covariates were given for one it does not have.",
            recovery_hint="Drop ancillary= / ancillary2=, or use "
            "dist='ggamma' for two ancillary parameters.",
        )
    vce, want_opg = split_opg_request(vce, cluster, None, "stintreg")
    se_req = parse_se_request(
        vce,
        cluster,
        function="stintreg",
        supported=("nonrobust", "robust", "cluster"),
    )
    se_kind, cluster = se_req.kind, se_req.cluster

    x = pc.as_list(x)
    covariates = list(dict.fromkeys(x + anc1 + anc2))
    extra = [cluster] if cluster is not None else []
    missing = [c for c in [lower, upper] + extra if c not in data.columns]
    if missing:
        raise ColumnNotFound.from_missing(
            missing, list(data.columns), context="stintreg"
        )
    pc.numeric_columns(data, covariates, "stintreg")
    df = (
        pc.complete_rows(data, covariates + extra, "stintreg")
        if (covariates or extra)
        else pc.complete_rows(data.assign(_one_=1.0), ["_one_"], "stintreg")
    )
    lo, hi, masks = _read_bounds(df, lower, upper, epsilon)
    if masks["none"].any():
        keep = ~masks["none"]
        df, lo, hi = df.loc[keep], lo[keep], hi[keep]
        masks = {k: v[keep] for k, v in masks.items()}
    n = len(df)
    point, left = masks["point"], masks["left"]
    right, inter = masks["right"], masks["interval"]
    if n == 0 or left.all() or right.all():
        raise DataInsufficient(
            "stintreg: every row is censored on the same side, so the "
            "likelihood has no maximum.",
            recovery_hint="Check which column is the lower and which the upper "
            "bound.",
            diagnostics={"n": n, "n_right_censored": int(right.sum())},
        )
    x, omitted = drop_collinear_names(df, x, "stintreg") if x else ([], [])
    blocks = [x] + [anc1, anc2][:n_anc]
    for j in range(1, len(blocks)):
        if blocks[j]:
            blocks[j] = drop_collinear_names(df, blocks[j], "stintreg")[0]
    designs = [pc.design(df, b) for b in blocks]
    sizes = [D.shape[1] for D in designs]
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
    if n <= offsets[-1]:
        raise DataInsufficient(
            f"stintreg: {n} rows for {int(offsets[-1])} parameters.",
            recovery_hint="Use fewer covariates.",
        )

    # times at which a row is evaluated; 1.0 where a bound is open
    t_lo = np.where(np.isnan(lo), 1.0, lo)
    t_hi = np.where(np.isnan(hi), 1.0, hi)

    def loglik(theta: np.ndarray, Ds: Sequence[np.ndarray], unit: float) -> np.ndarray:
        """Per-row log-likelihood with times divided by ``unit``."""
        lin = [D @ theta[a:b] for D, a, b in zip(Ds, offsets[:-1], offsets[1:])]
        out = np.zeros(n, dtype=np.result_type(theta, float))

        def at(mask: np.ndarray, t: np.ndarray) -> Tuple[Any, Any]:
            return fam.family_parts(
                family,
                str(metric),
                t[mask] / unit,
                lin[0][mask],
                tuple(v[mask] for v in lin[1:]),
            )

        with np.errstate(all="ignore"):
            if point.any():
                out[point] = at(point, t_lo)[0] - np.log(unit)
            if right.any():
                out[right] = at(right, t_lo)[1]
            if left.any():
                log_S = at(left, t_hi)[1]
                out[left] = np.log(-np.expm1(log_S))
            if inter.any():
                out[inter] = fam.log_interval(at(inter, t_lo)[1], at(inter, t_hi)[1])
        return out

    # Fit with centred, scaled covariates and times in units of their
    # geometric mean, then finish with Newton steps in the original units.
    mid = np.where(
        point | inter, 0.5 * (t_lo + t_hi), np.where(left, 0.5 * t_hi, 1.5 * t_lo)
    )
    unit = float(np.exp(np.mean(np.log(mid))))
    maps, std_designs = [], []
    for D in designs:
        M = np.eye(D.shape[1])
        for j in range(1, D.shape[1]):
            centre, spread = float(np.mean(D[:, j])), float(np.std(D[:, j]))
            M[j, j], M[0, j] = 1.0 / spread, -centre / spread
        maps.append(M)
        std_designs.append(D @ M)
    best: Optional[Tuple[np.ndarray, float]] = None
    for start in _starts(
        family, metric, std_designs[0], mid / unit, left | right, sizes
    ):
        cand = pc.quasi_newton(
            lambda th: loglik(th, std_designs, unit), start, gtol=1e-3
        )
        if cand[1] > -1e299 and (best is None or cand[1] > best[1] + 1e-6):
            best = cand
    if best is None:
        raise DataInsufficient(
            "stintreg: the likelihood could not be evaluated at any starting " "value.",
            recovery_hint="Rescale the time variable or simplify the model.",
        )
    theta = np.concatenate(
        [M @ best[0][a:b] for M, a, b in zip(maps, offsets[:-1], offsets[1:])]
    )
    # undo the time unit
    if metric == "aft":
        theta[0] += np.log(unit)
    elif family == "weibull":
        if sizes[1] == 1:
            theta[0] -= np.exp(theta[offsets[1]]) * np.log(unit)
    else:
        theta[0] -= np.log(unit)
        if family == "gompertz":
            theta[offsets[1] :] /= unit
    if metric == "ph" and family == "weibull" and sizes[1] > 1:
        # exp(z'a) varies by row: the unit does not map back linearly
        p_i = np.exp(designs[1] @ theta[offsets[1] : offsets[2]])
        target = designs[0] @ theta[: offsets[1]] - p_i * np.log(unit)
        theta[: offsets[1]] = _lstsq(designs[0], target, rcond=None)[0]

    def obs(th: np.ndarray) -> np.ndarray:
        return loglik(th, designs, 1.0)

    if metric == "ph" and family == "weibull" and sizes[1] > 1:
        theta = pc.quasi_newton(obs, theta)[0]
    theta, scores, H, _ = ml_newton_polish(obs, theta)
    ll = float(np.sum(obs(theta)))

    labels = list(fam.ancillary_names(family, metric))
    names = [pc.INTERCEPT] + x
    for label, block in zip(labels, blocks[1:]):
        if block:
            names += [f"{label}:{pc.INTERCEPT}"] + [f"{label}:{v}" for v in block]
        else:
            names.append(label)
    scale = np.concatenate([np.maximum(np.std(D, axis=0), 0) for D in designs])
    scale = np.where(scale > 0, scale, 1.0)
    if family == "gompertz":
        scale[offsets[1] :] *= unit
    flat = [names[j] for j in _information_defect(H, scale)]
    converged = newton_converged(scores, H) and not flat
    if not converged:
        warnings.warn(
            ConvergenceWarning(
                "stintreg: the likelihood was not maximised"
                + (f"; it is flat or not concave in {flat}." if flat else "."),
                recovery_hint="Simplify the model (fewer ancillary "
                "covariates, dist='weibull' instead of 'ggamma') or check for "
                "a covariate that separates the censoring types.",
                diagnostics={"flat": flat},
            ),
            stacklevel=2,
        )
    clusters = df[cluster].to_numpy() if se_kind == "cluster" else None
    if clusters is not None:
        require_two_clusters(clusters, "stintreg")
    if want_opg:
        V = opg_vcov(np.real(scores), "stintreg")
        se_kind = "opg"
    else:
        V = ml_vcov(
            inverse_information(H),
            scores if se_kind != "nonrobust" else None,
            kind=se_kind,
            clusters=clusters,
        )
    se = se_from_vcov(V)
    k = sizes[0]
    wald = (
        float(theta[1:k] @ np.linalg.solve(V[1:k, 1:k], theta[1:k]))
        if k > 1
        else float("nan")
    )
    info: Dict[str, Any] = {
        "model_type": f"Interval-censored {family} regression",
        "method": (
            "Proportional hazards" if metric == "ph" else "Accelerated failure time"
        )
        + " - maximum likelihood",
        "distribution": family,
        "metric": metric,
        "vce": se_kind,
        "robust": se_kind if se_kind != "cluster" else f"cluster({cluster})",
        "cluster": cluster,
        "alpha": alpha,
        "ll": ll,
        "ll_log_time": float(ll + np.sum(np.log(t_lo[point]))),
        "ll_scale": "duration t; ll_log_time is Stata stintreg's",
        "converged": converged,
        "non_concave_params": flat,
        "gradient_norm": float(np.max(np.abs(scores.sum(axis=0)))),
        "omitted": omitted,
        "n_uncensored": int(point.sum()),
        "n_left_censored": int(left.sum()),
        "n_right_censored": int(right.sum()),
        "n_interval": int(inter.sum()),
        "wald_chi2": wald,
        "wald_df": k - 1,
        "wald_pvalue": float(stats.chi2.sf(wald, k - 1)) if k > 1 else float("nan"),
    }
    if clusters is not None:
        info["n_clusters"] = int(pd.unique(clusters).size)
    n_par = len(theta)
    result = StintregResult(
        params=pd.Series(theta, index=names, name="coef"),
        std_errors=pd.Series(se, index=names, name="se"),
        model_info=info,
        data_info={
            "nobs": n,
            "dependent_var": f"({lower}, {upper}]",
            "df_resid": np.inf,
            "var_cov": V,
            "llobs": np.real(obs(theta)),
            "n_params": n_par,
            "factor_levels": pc.factor_levels(x, df),
        },
        diagnostics={
            "Log-likelihood": ll,
            "AIC": -2 * ll + 2 * n_par,
            "BIC": -2 * ll + np.log(n) * n_par,
            "Interval-censored": int(inter.sum()),
            "Left-censored": int(left.sum()),
            "Right-censored": int(right.sum()),
            "Uncensored": int(point.sum()),
        },
    )
    result._state = {
        "family": family,
        "metric": metric,
        "theta": theta,
        "designs": designs,
        "names": blocks,
        "rhs": [rhs, None, None][: len(blocks)],
        "levels": pc.factor_levels(x, df),
        "index": df.index,
    }
    return result
