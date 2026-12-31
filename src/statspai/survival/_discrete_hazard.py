"""Discrete-time (grouped) proportional-hazards models with unobserved
heterogeneity: Stata ``pgmhaz8`` (gamma frailty, Prentice-Gloeckler-Meyer)
and ``hshaz`` (Heckman-Singer mass points), both by S. P. Jenkins.

A continuous-time proportional-hazards process observed in whole periods
has the complementary log-log hazard ``h_it = 1 - exp(-v_i exp(x_it'b))``.
Write ``A_i`` for the sum of ``exp(x_it'b)`` over the periods survived and
``B_i`` for the sum over all periods at risk. Conditional on ``v`` a spell
contributes ``exp(-v B)`` when censored and ``exp(-v A) - exp(-v B)`` when
it ends in an event. Integrating over a gamma ``v`` with mean one and
variance ``s`` replaces ``exp(-v B)`` by ``(1 + s B)^(-1/s)``; over ``Z``
mass points it is the ``p``-weighted sum with ``v = exp(m_z)``, ``m_1 = 0``.

The formulas are in the help files of the two commands; the ado code is
GPL and was run only to produce reference numbers.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit

from .._aliases import accepts_aliases
from .._deferred import stats
from ..core._call_record import records_call
from ..exceptions import (
    AssumptionWarning,
    ColumnNotFound,
    ConvergenceWarning,
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)
from . import _param_common as pc
from ._discrete_hazard_result import DiscreteHazardResult, marginal_log_survivor
from ._mestreg_core import logsumexp

__all__ = ["discrete_hazard", "DiscreteHazardResult"]

_FRAILTY = ("gamma", "mass_points", "none")
_ALIASES = {
    "gamma": "gamma",
    "mass_points": "mass_points",
    "mass-points": "mass_points",
    "masspoints": "mass_points",
    "discrete": "mass_points",
    "heckman-singer": "mass_points",
    "heckman_singer": "mass_points",
    "none": "none",
}


def _expand_spells(
    data: pd.DataFrame, duration: str, event: str
) -> Tuple[pd.DataFrame, str, str]:
    """One row per spell to one row per period at risk."""
    T = data[duration].to_numpy(dtype=float)
    if np.any(T < 1) or np.any(T != np.round(T)):
        raise MethodIncompatibility(
            f"discrete_hazard: {duration!r} must count whole periods (1, 2, "
            "...): the last period at risk of each spell.",
            recovery_hint="Round the durations up to the period in which the "
            "spell ended, or use sp.survreg / sp.cox for continuous time.",
        )
    k = T.astype(int)
    if int(k.sum()) > 20_000_000:
        raise MethodIncompatibility(
            f"discrete_hazard: the expansion needs {int(k.sum())} rows.",
            recovery_hint="Measure time in coarser periods.",
        )
    row = np.repeat(np.arange(len(data)), k)
    ends = np.cumsum(k)
    t = np.arange(len(row)) - np.repeat(ends - k, k) + 1
    out = data.iloc[row].copy()
    id_name, time_name = "_spell", "_period"
    out[id_name], out[time_name] = row, t
    ev = np.zeros(len(row))
    ev[ends - 1] = data[event].to_numpy(dtype=float)
    out[event] = ev
    return out, id_name, time_name


@records_call("discrete_hazard")
@accepts_aliases(robust="vce")
def discrete_hazard(
    formula: Optional[str] = None,
    data: Optional[pd.DataFrame] = None,
    event: Optional[str] = None,
    id: Optional[str] = None,
    time: Optional[str] = None,
    x: Optional[List[str]] = None,
    duration: Optional[str] = None,
    frailty: str = "gamma",
    n_points: int = 2,
    baseline: Optional[str] = None,
    constant: bool = True,
    vce: str = "nonrobust",
    cluster: Optional[str] = None,
    alpha: float = 0.05,
) -> DiscreteHazardResult:
    """
    Discrete-time proportional-hazards model with unobserved heterogeneity.

    The complementary log-log hazard of durations recorded in whole
    periods, with a gamma frailty (Stata ``pgmhaz8``: Prentice-Gloeckler
    model with Meyer's gamma mixture) or a discrete mixture (Stata
    ``hshaz``: Heckman-Singer mass points).

    Parameters
    ----------
    formula : str, optional
        With person-period data, ``'exit ~ x1 + log_t'`` where the left
        side is the event indicator of the row. With one row per spell,
        ``'duration ~ x1'`` or ``'duration + exit ~ x1'`` (no ``id`` /
        ``time``). The data may also come first.
    data : pd.DataFrame
        Either one row per subject and period at risk (``id`` and ``time``
        given), or one row per spell with a whole-number duration, which is
        expanded internally.
    event : str, optional
        Event indicator: 1 in the last row of a completed spell, 0
        elsewhere.
    id : str, optional
        Subject column of person-period data.
    time : str, optional
        Period column of person-period data.
    x : list of str, optional
        Covariates (instead of ``formula``); they may vary by period.
    duration : str, optional
        Duration column of one-row-per-spell data (instead of the formula).
    frailty : {'gamma', 'mass_points', 'none'}
        Distribution of the unobserved heterogeneity. For a normal log
        frailty use :func:`sp.mecloglog` on person-period data.
    n_points : int, default 2
        Number of mass points (2 to 5), Stata ``hshaz, nmp()``.
    baseline : {None, 'log', 'dummies'}, optional
        Duration dependence added to the covariates: the log of the period,
        or one indicator per period (the non-parametric baseline; periods
        without an event are left out, as their hazard is estimated at
        zero). ``None`` leaves it to the covariates.
    constant : bool, default True
        Include an intercept. Without one, ``baseline='dummies'`` has an
        indicator for every period instead of all but the first.
    vce : str, default 'nonrobust'
        ``'nonrobust'`` (observed information), ``'robust'`` or ``'cluster
        g'``, over subjects. ``robust=`` is an alias.
    cluster : str, optional
        Cluster column.
    alpha : float, default 0.05

    Returns
    -------
    DiscreteHazardResult
        Coefficients, heterogeneity parameters, the likelihood-ratio test
        against no heterogeneity, and ``predict()`` for conditional and
        marginal hazards.

    Notes
    -----
    Ignoring heterogeneity biases the duration dependence towards negative
    and shrinks the coefficients. Every subject must be observed from its
    first period at risk: with late entry the frailty distribution among
    those still at risk is no longer the assumed one, and a warning is
    given. Mass points are numbered by increasing hazard (``m2 > 0``);
    ``hshaz`` keeps the order of its starting values, so its ``m2`` may be
    the negative of this one with the two probabilities exchanged. The
    likelihood of a mixture can have several maxima: a grid of starting
    values is tried and the best is kept.

    The likelihood-ratio test of the gamma variance is on the boundary and
    its p-value is half the chi-squared(1) tail. For mass points the null
    distribution is not chi-squared (the probability is not identified
    under the null), so the p-value reported, from ``2 (Z - 1)`` degrees of
    freedom, is only a guide.

    References
    ----------
    [@meyer1990unemployment], [@prentice1978regression],
    [@heckman1984method], [@jenkins1995easy]

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> n = 400
    >>> df = pd.DataFrame({"x": rng.normal(size=n)})
    >>> risk = np.exp(-1.5 + 0.8 * df["x"]) * rng.gamma(1.0, 1.0, n)
    >>> t = np.ceil(rng.exponential(size=n) / risk)
    >>> df["weeks"], df["exit"] = np.minimum(t, 10), (t <= 10).astype(int)
    >>> fit = sp.discrete_hazard("weeks ~ x", data=df, event="exit")
    >>> list(fit.params.index)
    ['_cons', 'x', 'ln_varg']
    >>> bool(fit.params["x"] > 0.5)
    True
    """
    from ..core._collinear import drop_collinear
    from ..core._vcov import ml_vcov
    from ..core._vcov_spec import parse_se_request
    from ..regression._optim_helpers import (
        inverse_information,
        ml_newton_polish,
        newton_converged,
        require_two_clusters,
        se_from_vcov,
    )
    from .models import _information_defect

    who = "discrete_hazard"
    if isinstance(formula, pd.DataFrame):
        formula, data = (data if isinstance(data, str) else None), formula
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(f"{who}: data must be a DataFrame.")
    kind = _ALIASES.get(str(frailty).lower().strip()) if frailty else "none"
    if kind is None:
        raise MethodIncompatibility(
            f"{who}: frailty={frailty!r} is not available; use one of "
            f"{list(_FRAILTY)}.",
            recovery_hint="For a normal log frailty use sp.mecloglog.",
            alternative_functions=["sp.mecloglog"],
        )
    if baseline not in (None, "log", "dummies"):
        raise MethodIncompatibility(
            f"{who}: baseline must be None, 'log' or 'dummies', got {baseline!r}."
        )
    if kind == "mass_points" and n_points not in (2, 3, 4, 5):
        raise MethodIncompatibility(
            f"{who}: n_points must be 2, 3, 4 or 5, got {n_points!r}."
        )
    person_period = id is not None or time is not None
    rhs: Optional[str] = None
    if formula is not None:
        if x is not None or duration is not None:
            raise MethodIncompatibility(
                f"{who}: pass formula= or x= / duration=, not both."
            )
        lhs, rhs = pc.split_formula(formula, who)
        if person_period:
            if len(lhs) != 1 or (event is not None and event != lhs[0]):
                raise MethodIncompatibility(
                    f"{who}: with person-period data the left-hand side is the "
                    "event indicator alone.",
                    recovery_hint="Write 'exit ~ x1 + x2'.",
                )
            event = lhs[0]
        else:
            duration = lhs[0]
            if len(lhs) == 2:
                event = lhs[1]
        data, x = pc.expand_rhs(rhs, data, who)
    if event is None or (person_period and (id is None or time is None)):
        raise MethodIncompatibility(
            f"{who}: the event indicator is needed, and both id= and time= for "
            "person-period data.",
            recovery_hint="Pass event=, id=, time=; or one row per spell with "
            "formula='duration ~ x' and event=.",
        )
    if not person_period and duration is None:
        raise MethodIncompatibility(
            f"{who}: pass id= and time= (person-period data) or the duration "
            "column (one row per spell)."
        )
    se_req = parse_se_request(
        vce, cluster, function=who, supported=("nonrobust", "robust", "cluster")
    )
    se_kind, cluster = se_req.kind, se_req.cluster
    x = pc.as_list(x)
    keys = [id, time] if person_period else [duration]
    used = [str(c) for c in keys] + [event] + ([cluster] if cluster else [])
    missing = [c for c in used if c not in data.columns]
    if missing:
        raise ColumnNotFound.from_missing(missing, list(data.columns), context=who)
    numeric = [c for c in (duration, event, time) if c is not None]
    pc.numeric_columns(data, x + [str(c) for c in numeric], who)
    df = pc.complete_rows(data, x + used, who)
    ev_values = set(np.unique(df[event].to_numpy(dtype=float)).tolist())
    if not ev_values <= {0.0, 1.0}:
        raise MethodIncompatibility(
            f"{who}: the event indicator {event!r} must be 0/1; found "
            f"{sorted(ev_values)[:6]}."
        )
    if not person_period:
        df, id, time = _expand_spells(df, str(duration), event)
    assert id is not None and time is not None
    code = pd.factorize(df[id])[0]
    period = df[time].to_numpy(dtype=float)
    order = np.lexsort([period, code])
    df, code, period = df.iloc[order], code[order], period[order]
    d = df[event].to_numpy(dtype=float)
    new = np.append(True, code[1:] != code[:-1])
    starts = np.flatnonzero(new)
    last = np.append(starts[1:], len(df)) - 1
    if np.any((period[1:] == period[:-1]) & ~new[1:]):
        raise MethodIncompatibility(
            f"{who}: a subject has two rows for the same period.",
            recovery_hint=f"{id!r} and {time!r} must identify the rows.",
        )
    is_last = np.zeros(len(df), dtype=bool)
    is_last[last] = True
    if np.any((d == 1) & ~is_last):
        raise MethodIncompatibility(
            f"{who}: a subject has rows after its event.",
            recovery_hint="Drop the periods after the event: each subject is a "
            "single spell ending in an event or in censoring.",
            diagnostics={"n_rows_after_event": int(np.sum((d == 1) & ~is_last))},
        )
    if d.sum() == 0:
        raise DataInsufficient(f"{who}: no event is observed.")
    late = int(np.sum(period[starts] > period.min()))
    if late and kind != "none":
        warnings.warn(
            AssumptionWarning(
                f"{who}: {late} subject(s) are first observed after the first "
                "period. The frailty distribution is that of subjects "
                "entering at risk; among late entrants the high-frailty ones "
                "have already left, and the likelihood does not correct it.",
                recovery_hint="Start every subject at its first period at risk.",
                diagnostics={"n_late_entry": late},
            ),
            stacklevel=2,
        )

    if kind != "none" and baseline == "dummies" and not x:
        raise IdentificationFailure(
            f"{who}: without a covariate, a free baseline fits the hazard of "
            "every period whatever the frailty, so the heterogeneity is not "
            "identified.",
            recovery_hint="Add a covariate, use baseline='log', or " "frailty='none'.",
        )

    # ---- baseline ------------------------------------------------------------
    base_names: List[str] = []
    periods: List[float] = []
    shown: List[float] = []
    if baseline == "log":
        if np.any(period <= 0):
            raise MethodIncompatibility(
                f"{who}: baseline='log' needs periods numbered from 1."
            )
        base_names = [f"log({time})"]
        df = df.assign(**{base_names[0]: np.log(period)})
    elif baseline == "dummies":
        periods = sorted(np.unique(period[d == 1]).tolist())
        informative = np.isin(period, periods)
        if not informative.all():
            df, code = df.loc[informative], code[informative]
            period, d = period[informative], d[informative]
            starts = np.flatnonzero(np.append(True, code[1:] != code[:-1]))
            last = np.append(starts[1:], len(df)) - 1
        # with an intercept the first period is the reference; without one every
        # period has its own indicator, or its hazard would be fixed at 1 - 1/e
        shown = periods[1:] if constant else periods
        base_names = [f"{time}={p:g}" for p in shown]
        df = df.assign(
            **{col: (period == p).astype(float) for col, p in zip(base_names, shown)}
        )
    x = x + base_names
    full = pc.design(df, x)
    labels = [pc.INTERCEPT] + x
    if not constant:
        full, labels = full[:, 1:], labels[1:]
    if not labels:
        raise MethodIncompatibility(f"{who}: the model has no covariate.")
    X, labels, omitted, _ = drop_collinear(full, labels, who)
    x = [v for v in labels if v != pc.INTERCEPT]
    p, J = X.shape[1], len(starts)
    if J <= p:
        raise DataInsufficient(
            f"{who}: {J} subjects for {p} coefficients.",
            recovery_hint="Use fewer covariates or baseline='log'.",
        )
    ended = d[last] == 1

    # ---- likelihood ------------------------------------------------------------
    def cumulated(beta: np.ndarray, design: np.ndarray) -> Tuple[Any, Any]:
        """``(A, B)`` of every subject."""
        risk = np.exp(design @ beta)
        B = np.add.reduceat(risk, starts)
        return B - np.where(ended, risk[last], 0.0), B

    def spell(log_SA: np.ndarray, log_SB: np.ndarray) -> np.ndarray:
        """``log{S(A) - S(B)}`` for an event, ``log S(B)`` for censoring."""
        gap = np.where(ended, log_SB - log_SA, -1.0)
        return np.asarray(np.where(ended, log_SA + np.log(-np.expm1(gap)), log_SB))

    n_z = n_points if kind == "mass_points" else 1

    def loglik(
        theta: np.ndarray, which: str, design: np.ndarray, per_type: bool = False
    ) -> np.ndarray:
        with np.errstate(all="ignore"):
            A, B = cumulated(theta[:p], design)
            if which == "none":
                return spell(-A, -B)
            if which == "gamma":
                s = np.exp(theta[p])
                return spell(-np.log1p(s * A) / s, -np.log1p(s * B) / s)
            mass = np.concatenate([[0.0], theta[p : p + n_z - 1]])
            logit = np.concatenate([[0.0], theta[p + n_z - 1 :]])
            log_p = logit - logsumexp(logit[None, :])[0]
            parts = np.column_stack(
                [
                    log_p[z] + spell(-np.exp(mass[z]) * A, -np.exp(mass[z]) * B)
                    for z in range(n_z)
                ]
            )
            return parts if per_type else logsumexp(parts)

    # centred, scaled covariates for the quasi-Newton stage
    M = np.eye(p)
    if constant and labels[0] == pc.INTERCEPT:
        for j in range(1, p):
            c, s = float(X[:, j].mean()), float(X[:, j].std())
            M[j, j], M[0, j] = 1.0 / s, -c / s
    XS = X @ M
    start0 = np.zeros(p)
    if labels[0] == pc.INTERCEPT:
        start0[0] = float(np.log(-np.log1p(-min(d.mean(), 0.95))))
    null, _ = pc.quasi_newton(lambda th: loglik(th, "none", XS), start0)

    def back(th: np.ndarray) -> np.ndarray:
        return np.concatenate([M @ th[:p], th[p:]])

    theta0, scores0, H0, _ = ml_newton_polish(
        lambda th: loglik(th, "none", X), M @ null
    )
    ll0 = float(np.sum(loglik(theta0, "none", X)))
    boundary = False
    theta, scores, H, ll = theta0, scores0, H0, ll0
    if kind != "none":
        tails: List[np.ndarray]
        if kind == "gamma":
            tails = [np.array([v]) for v in (-1.0, 0.5, -3.0)]
        else:
            tails = []
            for m in _mass_starts(n_z):
                tails.append(np.concatenate([m, np.zeros(n_z - 1)]))
                tails.append(np.concatenate([m, np.full(n_z - 1, -0.8)]))
        best: Optional[Tuple[np.ndarray, float]] = None
        for tail in tails:
            first = np.concatenate([null, tail])
            cand = pc.quasi_newton(lambda th: loglik(th, kind, XS), first, gtol=1e-4)
            if cand[1] > -1e299 and (best is None or cand[1] > best[1] + 1e-7):
                best = cand
        assert best is not None
        theta = back(best[0])
        if kind == "mass_points":
            theta = _sort_types(theta, p, n_z, labels)
        theta, scores, H, _ = ml_newton_polish(lambda th: loglik(th, kind, X), theta)
        ll = float(np.sum(loglik(theta, kind, X)))
        boundary = kind == "gamma" and (
            float(np.exp(theta[p])) < 1e-5 or ll <= ll0 + 1e-8
        )
    extra = (
        ["ln_varg"]
        if kind == "gamma"
        else (
            [f"m{z}" for z in range(2, n_z + 1)]
            + [f"logit_p{z}" for z in range(2, n_z + 1)]
            if kind == "mass_points"
            else []
        )
    )
    if boundary:
        warnings.warn(
            ConvergenceWarning(
                f"{who}: the gamma variance is estimated at its boundary (zero); "
                "the fit is the model without heterogeneity.",
                recovery_hint="Use frailty='none'.",
            ),
            stacklevel=2,
        )
        theta, scores, H, ll = theta0, scores0, H0, ll0

    clusters = None
    if cluster is not None:
        clusters = df[cluster].to_numpy()[starts]
        if np.any(
            np.repeat(clusters, np.diff(np.append(starts, len(df))))
            != df[cluster].to_numpy()
        ):
            raise MethodIncompatibility(
                f"{who}: subjects are not nested in the clusters of {cluster!r}."
            )
        require_two_clusters(clusters, who)
    V = ml_vcov(
        inverse_information(H),
        scores if se_kind != "nonrobust" else None,
        kind=se_kind,
        clusters=clusters,
    )
    se = se_from_vcov(V)
    names = labels + ([] if boundary else extra)
    sds = X.std(axis=0)
    scale = np.ones(len(theta))
    scale[:p] = np.where(sds > 0, sds, 1.0)
    flat = [names[j] for j in _information_defect(H, scale)]
    converged = newton_converged(scores, H) and not flat
    if not converged:
        warnings.warn(
            ConvergenceWarning(
                f"{who}: the likelihood was not maximised"
                + (f"; it is flat or not concave in {flat}" if flat else "")
                + ". A period or a level without events, or a mass point that "
                "runs to infinity (a share of subjects never at risk), are the "
                "usual causes.",
                recovery_hint="Use a simpler baseline or fewer mass points.",
                diagnostics={"flat": flat},
            ),
            stacklevel=2,
        )
    table, state_extra = _frailty_table(kind, theta, V, p, n_z, boundary, alpha)
    lr = max(0.0, 2.0 * (ll - ll0))
    lr_df = {"none": 0, "gamma": 1, "mass_points": 2 * (n_z - 1)}[kind]
    n_par = len(theta)
    info: Dict[str, Any] = {
        "model_type": "Discrete-time proportional hazards (cloglog)",
        "method": {
            "none": "Prentice-Gloeckler model",
            "gamma": "Prentice-Gloeckler-Meyer model, gamma frailty",
            "mass_points": f"Heckman-Singer model, {n_z} mass points",
        }[kind]
        + " - maximum likelihood",
        "frailty": kind,
        "n_points": n_z if kind == "mass_points" else None,
        "baseline": baseline,
        "vce": se_kind,
        "robust": se_kind if se_kind != "cluster" else f"cluster({cluster})",
        "cluster": cluster,
        "alpha": alpha,
        "ll": ll,
        "ll_no_frailty": ll0,
        "lr_chi2": lr,
        "lr_df": lr_df,
        "lr_pvalue": (
            None
            if kind == "none"
            else (
                1.0
                if lr == 0
                else (0.5 if kind == "gamma" else 1.0) * float(stats.chi2.sf(lr, lr_df))
            )
        ),
        "lr_rule": "chibar2(01)" if kind == "gamma" else "approximate",
        "converged": converged,
        "non_concave_params": flat,
        "boundary": boundary,
        "n_subjects": J,
        "omitted": omitted,
        "no_frailty_params": dict(zip(labels, theta0.tolist())),
    }
    result = DiscreteHazardResult(
        params=pd.Series(theta, index=names, name="coef"),
        std_errors=pd.Series(se, index=names, name="se"),
        model_info=info,
        data_info={
            "nobs": len(df),
            "n_events": int(d.sum()),
            "dependent_var": event,
            "df_resid": np.inf,
            "var_cov": V,
            "llobs": np.real(loglik(theta, "none" if boundary else kind, X)),
            "n_params": n_par,
            "factor_levels": pc.factor_levels(x, df),
        },
        diagnostics={
            "Log-likelihood": ll,
            "AIC": -2 * ll + 2 * n_par,
            "BIC": -2 * ll + np.log(len(df)) * n_par,
            "Subjects": J,
            "Events": int(d.sum()),
        },
    )
    result.frailty_distribution = table
    if kind == "mass_points":
        parts = loglik(theta, kind, X, per_type=True)
        post = np.exp(parts - logsumexp(parts)[:, None])
        result.type_probabilities = pd.DataFrame(
            post,
            index=pd.Index(df[id].to_numpy()[starts], name=id),
            columns=[f"type{z}" for z in range(1, n_z + 1)],
        )
    result._state = {
        "beta": np.real(theta[:p]),
        "frailty": kind,
        "x": x,
        "x_main": [v for v in x if v not in base_names],
        "rhs": rhs,
        "levels": pc.factor_levels(x, df),
        "constant": constant and pc.INTERCEPT in labels,
        "baseline": baseline,
        "baseline_names": {c: v for c, v in zip(base_names, shown or [0.0]) if c in x},
        "periods": periods,
        "id_name": id,
        "time_name": time,
        "X": X,
        "id": df[id].to_numpy(),
        "time": period,
        "index": df.index,
        "marginal": marginal_log_survivor,
        **state_extra,
    }
    return result


def _mass_starts(n_z: int) -> List[np.ndarray]:
    """Starting values of ``m_2, ..., m_Z`` relative to ``m_1 = 0``."""
    out = []
    for spread in (1.0, 2.5):
        grid = np.linspace(-spread, spread, n_z) if n_z > 2 else np.array([0, spread])
        out.append(grid[1:] - grid[0])
        out.append(grid[:-1][::-1] - grid[-1])
    return out


def _sort_types(theta: np.ndarray, p: int, n_z: int, labels: List[str]) -> np.ndarray:
    """Renumber the types by increasing mass point. Without an intercept
    the first mass is pinned at zero and the order cannot change."""
    if labels[0] != pc.INTERCEPT:
        return theta
    mass = np.concatenate([[0.0], theta[p : p + n_z - 1]])
    logit = np.concatenate([[0.0], theta[p + n_z - 1 :]])
    order = np.argsort(mass, kind="stable")
    out = theta.copy()
    out[0] += mass[order[0]]
    out[p : p + n_z - 1] = (mass[order] - mass[order[0]])[1:]
    out[p + n_z - 1 :] = (logit[order] - logit[order[0]])[1:]
    return np.asarray(out)


def _frailty_table(
    kind: str,
    theta: np.ndarray,
    V: np.ndarray,
    p: int,
    n_z: int,
    boundary: bool,
    alpha: float,
) -> Tuple[Optional[pd.DataFrame], Dict[str, Any]]:
    """Variance, or mass points and probabilities, by the delta method."""
    if kind == "none":
        return None, {}
    z = float(stats.norm.ppf(1 - alpha / 2))
    cols = ["estimate", "se", "lower", "upper"]
    if kind == "gamma":
        if boundary:
            table = pd.DataFrame(
                [[0.0, np.nan, np.nan, np.nan]], index=["variance"], columns=cols
            )
            return table, {"variance": 0.0}
        v = float(np.exp(theta[p]))
        s = float(np.sqrt(max(V[p, p], 0.0)))
        row = [v, v * s, v * np.exp(-z * s), v * np.exp(z * s)]
        return pd.DataFrame([row], index=["variance"], columns=cols), {"variance": v}
    mass = np.concatenate([[0.0], theta[p : p + n_z - 1]])
    logit = np.concatenate([[0.0], theta[p + n_z - 1 :]])
    prob = np.exp(logit - logsumexp(logit[None, :])[0])
    J = (np.diag(prob) - np.outer(prob, prob))[:, 1:]
    Vp = J @ V[p + n_z - 1 :, p + n_z - 1 :] @ J.T
    est = np.concatenate([mass, prob])
    se = np.concatenate(
        [
            [np.nan],
            np.sqrt(np.clip(np.diag(V)[p : p + n_z - 1], 0, None)),
            np.sqrt(np.clip(np.diag(Vp), 0, None)),
        ]
    )
    names = [f"m{k}" for k in range(1, n_z + 1)] + [
        f"Pr(type{k})" for k in range(1, n_z + 1)
    ]
    # symmetric on the logit scale for the probabilities
    half = np.zeros_like(est)
    half[n_z:] = z * se[n_z:] / np.maximum(prob * (1 - prob), 1e-300)
    low, high = est - z * se, est + z * se
    odds = np.log(prob) - np.log1p(-prob)
    low[n_z:] = expit(odds - half[n_z:])
    high[n_z:] = expit(odds + half[n_z:])
    table = pd.DataFrame(
        np.column_stack([est, se, low, high]), index=names, columns=cols
    )
    return table, {"mass": mass, "log_p": np.log(prob)}
