"""``sp.survival_tmle``: adjusted survival curves with a point treatment.

Time is cut into periods. The probability of an event in a period given
survival to it (the hazard), the treatment and the censoring are modelled
given baseline covariates; the hazards are then moved until the efficient
influence function of the curve at a chosen time has mean zero
([@moore2009increasing]; with competing events [@benkeser2018improved]).

For event type ``j``, arm ``a`` and time ``t0`` the clever covariate of the
hazard of type ``l`` in period ``t <= t0`` is

    1(A = a) / {g_a(W) G(t-)} [1(l = j) - {F_j(t0) - F_j(t)} / S(t)],

``G(t-)`` the probability of not being censored before period ``t``. With one
event type the bracket is ``S(t0) / S(t)``.

``sp.ltmle_survival`` is for treatments that change over time.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._deferred import stats
from .._input_validation import check_columns, weight_rule
from ..core._covariates import expands_categorical_covariates as _expands_categorical
from ..core.results import CausalResult
from ..exceptions import AssumptionWarning, DataInsufficient, MethodIncompatibility
from . import _fluctuation as fl
from ._targeting import cluster_se

__all__ = ["survival_tmle"]

_FN = "survival_tmle"


# ------------------------------------------------------------------ time


def _periods(
    time: np.ndarray, event: np.ndarray, grid: Optional[Sequence[float]]
) -> Tuple[np.ndarray, np.ndarray]:
    """Upper limits of the periods, and the last period each unit was seen.

    An event in ``(b_{k-1}, b_k]`` happens in period ``k``. A unit censored in
    that interval was event-free to its start, so it counts up to ``k - 1``;
    censored exactly at ``b_k`` it counts through ``k``.
    """
    if grid is not None:
        b = np.asarray(grid, dtype=float)
        if b.ndim != 1 or b.size < 1 or (np.diff(b) <= 0).any() or b[0] <= 0:
            raise MethodIncompatibility(
                f"{_FN}: time_grid must be increasing positive times.",
                recovery_hint="Give the upper limit of every period.",
            )
    elif np.array_equal(time, np.round(time)) and time.max() <= 60:
        b = np.arange(1, time[event > 0].max() + 1)
    else:
        b = np.unique(np.quantile(time[event > 0], np.linspace(0, 1, 21)[1:]))
    seen = np.searchsorted(b, time, side="left") + 1
    late = event == 0
    seen[late] = np.searchsorted(b, time[late], side="right")
    return b, seen


def _time_columns(period: np.ndarray, K: int) -> np.ndarray:
    """The period as a number and as indicators (a cubic beyond 30 periods)."""
    t = period / K
    if K > 30:
        return np.column_stack([t, t**2, t**3, np.log(t)])
    return np.column_stack([t, (period[:, None] == np.arange(2, K + 1)).astype(float)])


# -------------------------------------------------------------- nuisances


class _Data:
    """The sample in periods."""

    def __init__(
        self,
        seen: np.ndarray,
        event: np.ndarray,
        code: np.ndarray,
        W: np.ndarray,
        w: np.ndarray,
        weighted: bool,
        K: int,
        L: int,
    ) -> None:
        self.seen, self.event, self.code = seen, event, code
        self.W, self.w, self.weighted, self.K, self.L = W, w, weighted, K, L
        t = np.arange(1, K + 1)
        self.risk = seen[:, None] >= t
        at = seen[:, None] == t
        self.jump = [at & (event[:, None] == j) for j in range(1, L + 1)]
        # censored at k: gone after period k, at k = 0 before the first
        lost = (event == 0) & (seen < K)
        s = np.arange(0, K)
        self.lost = (seen[:, None] == s) & lost[:, None]
        self.cens_risk = (seen[:, None] >= s) & ~((seen[:, None] == s) & ~lost[:, None])


def _pooled(
    d: _Data,
    rows: np.ndarray,
    risk: np.ndarray,
    hit: np.ndarray,
    learner: Any,
    seed: int,
) -> Any:
    """``W -> n x K`` probabilities from one regression over units and periods."""
    r, c = np.nonzero(risk[rows])
    y = hit[rows][r, c].astype(float)
    K = risk.shape[1]
    if y.size == 0 or y.max() == y.min():
        level = 0.0 if y.size == 0 else float(y[0])
        return lambda W: np.full((len(W), K), level)
    periods = np.unique(c)
    Wt = d.W[rows]
    X = np.column_stack([_time_columns(c + 1, K), Wt[r]])
    folds = fl.draw_folds(len(rows), 5, seed, function=_FN)
    predict = fl.fit_learner(
        learner,
        X,
        y,
        d.w[rows][r] if d.weighted else None,
        "classification",
        seed,
        function=_FN,
        fold_indices=None if folds is None else folds[r],
    )

    def at(W: np.ndarray) -> np.ndarray:
        n = len(W)
        out = np.zeros((n, K))
        t = np.repeat(periods, n)
        Z = np.column_stack([_time_columns(t + 1, K), np.tile(W, (len(periods), 1))])
        out[:, periods] = predict(Z).reshape(len(periods), n).T
        return out

    return at


class _Arm:
    """Hazards and weights of one arm, for every unit."""

    def __init__(self, n: int, K: int, L: int) -> None:
        self.hazard = [np.empty((n, K)) for _ in range(L)]
        self.G = np.ones((n, K))


def _fit(
    d: _Data,
    arms: int,
    folds: Optional[np.ndarray],
    outcome_learner: Any,
    propensity_learner: Any,
    censoring_learner: Any,
    seed: int,
) -> Tuple[List[_Arm], np.ndarray]:
    n = len(d.seen)
    fits = [_Arm(n, d.K, d.L) for _ in range(arms)]
    g = np.empty((n, arms))
    for tr, te in fl.fold_splits(folds, n):
        W = d.W[te]
        for k in range(arms):
            rows = tr[d.code[tr] == k]
            free, left = d.risk, np.ones((len(te), d.K))
            for j in range(d.L):
                # P(type j | no lower type), so the types never exceed one
                p = _pooled(d, rows, free, d.jump[j], outcome_learner, seed)(W)
                fits[k].hazard[j][te] = p * left
                left = left * (1 - p)
                free = free & ~d.jump[j]
            c = _pooled(d, rows, d.cens_risk, d.lost, censoring_learner, seed)(W)
            fits[k].G[te] = np.cumprod(1 - c, axis=1)
        wt = d.w[tr] if d.weighted else None
        if d.W.shape[1] == 0:
            share = np.bincount(d.code[tr], weights=d.w[tr], minlength=arms)
            g[te] = share / share.sum()
            continue
        ps = [
            fl.fit_learner(
                propensity_learner,
                d.W[tr],
                (d.code[tr] == k).astype(float),
                wt,
                "classification",
                seed,
                function=_FN,
            )(W)
            for k in range(1 if arms == 2 else 0, arms)
        ]
        P = np.clip(np.column_stack(ps), 1e-12, 1.0)
        g[te] = (
            np.column_stack([1 - P, P]) if arms == 2 else P / P.sum(1, keepdims=True)
        )
    return fits, g


# -------------------------------------------------------------- targeting


def _curves(hazard: List[np.ndarray]) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Survival after each period and the cumulative incidence of each type."""
    S = np.cumprod(np.clip(1 - sum(hazard), 0.0, 1.0), axis=1)
    before = np.column_stack([np.ones(len(S)), S[:, :-1]])
    return S, [np.cumsum(before * h, axis=1) for h in hazard]


def target(
    d: _Data,
    arm: int,
    fit: _Arm,
    weight: np.ndarray,
    j: int,
    t0: int,
    max_iter: int,
    targeted: bool = True,
    conditional: bool = False,
) -> Tuple[float, np.ndarray, bool]:
    """Cumulative incidence of type ``j`` by period ``t0`` in one arm.

    ``weight`` is ``1 / (g G)``, units by periods. Returns the estimate, its
    influence function and whether the score equation was solved.
    ``conditional`` moves each hazard on the scale of what the other types
    leave, one type after the other.
    """
    m = t0
    hz = [np.clip(h[:, :m], 1e-12, 1 - 1e-12) for h in fit.hazard]
    at = d.risk[:, :m] & (d.code == arm)[:, None]
    r, c = np.nonzero(at)
    n, w = len(d.w), d.w
    solved, last = False, np.inf

    def clever() -> Tuple[List[np.ndarray], List[np.ndarray]]:
        S, F = _curves(hz)
        rest = np.divide(F[j][:, -1:] - F[j], S, out=np.zeros_like(S), where=S > 1e-14)
        H = [weight[:, :m] * ((1.0 if q == j else 0.0) - rest) for q in range(d.L)]
        return F, H

    for it in range(max_iter + 1):
        F, H = clever()
        score = np.zeros((n, d.L))
        for q in range(d.L):
            resid = d.jump[q][r, c] - hz[q][r, c]
            score[:, q] = np.bincount(r, weights=H[q][r, c] * resid, minlength=n)
        psi = float(np.mean(w * F[j][:, -1]))
        ic = w * (score.sum(axis=1) + F[j][:, -1] - psi)
        gap = abs(float(np.mean(w * score.sum(axis=1))))
        noise = float(np.std(ic)) / np.sqrt(n)
        solved = gap <= 1e-9 + 1e-6 * noise
        # solved is good enough to report; go on while a step still helps
        done = gap <= 1e-11 * noise or (solved and gap > 0.5 * last)
        if done or not targeted or it == max_iter:
            break
        last = gap
        for q in range(d.L):
            if conditional and d.L > 1:
                room = np.clip(1 - sum(hz) + hz[q], 1e-12, 1.0)
                h = clever()[1][q] * room
                part = np.clip(hz[q] / room, 1e-12, 1 - 1e-12)
                eps = fl.solve_epsilon(
                    d.jump[q][r, c] / room[r, c], part[r, c], h[r, c], w[r], _FN
                )
                hz[q] = np.clip(fl.move(part, eps, h) * room, 1e-12, 1 - 1e-12)
                continue
            eps = fl.solve_epsilon(
                d.jump[q][r, c].astype(float), hz[q][r, c], H[q][r, c], w[r], _FN
            )
            hz[q] = np.clip(fl.move(hz[q], eps, H[q]), 1e-12, 1 - 1e-12)
    if not targeted:
        score_mean = float(np.mean(w * score.sum(axis=1)))
        return psi + score_mean, ic - score_mean, True
    return psi, ic, solved


@accepts_aliases(seed="random_state")
@_expands_categorical("covariates")
@weight_rule("survival_tmle", rows=("fold_indices",))
def survival_tmle(
    data: pd.DataFrame,
    duration: str,
    event: str,
    treat: str,
    covariates: Sequence[str],
    *,
    times: Optional[Sequence[float]] = None,
    time_grid: Optional[Sequence[float]] = None,
    cause: Any = None,
    reference: Any = None,
    estimator: str = "tmle",
    outcome_learner: Any = None,
    propensity_learner: Any = None,
    censoring_learner: Any = None,
    propensity_bounds: Tuple[float, float] = (0.01, 0.99),
    censoring_bound: float = 0.01,
    n_folds: int = 5,
    fold_indices: Optional[Any] = None,
    weights: Optional[str] = None,
    cluster: Optional[str] = None,
    max_iter: int = 100,
    alpha: float = 0.05,
    random_state: int = 42,
    fluctuation: Literal["hazard", "conditional"] = "hazard",
) -> CausalResult:
    """Survival curves under each treatment by targeted maximum likelihood.

    Marginal survival (or, with competing events, cumulative incidence) had
    everyone received each arm of a treatment given at baseline, adjusted for
    confounding and for censoring that depends on the covariates. Counterpart
    of R ``survtmle(method = "hazard")``, ``MOSS`` and ``tmle3``'s
    ``tmle_survival``.

    Parameters
    ----------
    data : pandas.DataFrame
        One row per unit.
    duration : str
        Time to the event or to censoring, positive.
    event : str
        0 for censored, 1 for the event; or 1, 2, ... for competing events.
    treat : str
        Treatment at time zero, two or more levels.
    covariates : sequence of str
        Baseline covariates. An empty list gives the Kaplan-Meier
        (Aalen-Johansen) curves of the arms.
    times : sequence of float, optional
        Times to report. Default: the end of every period.
    time_grid : sequence of float, optional
        Upper limits of the periods in which hazards are modelled. Default:
        the whole numbers when all durations are whole and at most 60,
        otherwise 20 periods with equal numbers of events.
    cause : optional
        Event type of the headline effect when there are several. Default: the
        smallest code.
    reference : level of ``treat``, optional
        Arm that the others are compared with. Default: the smallest level.
    estimator : {'tmle', 'onestep'}, default 'tmle'
        Targeted hazards, or the plug-in plus the mean of the influence
        function.
    outcome_learner, propensity_learner, censoring_learner : optional
        Learners of the hazards (fitted by arm over units and periods), the
        treatment, and the censoring hazards: ``'linear'`` (logit with period
        indicators), a scikit-learn classifier, a list (a Super Learner) or
        ``None`` for a Super Learner over a logit, boosted trees and the mean.
    propensity_bounds : tuple of float, default (0.01, 0.99)
    censoring_bound : float, default 0.01
        Smallest probability of remaining uncensored.
    n_folds : int, default 5
        Cross-fitting folds; ``1`` fits and predicts on the same rows.
    fold_indices : array-like of int, optional
        Fold of every row of ``data``.
    weights : str, optional
        Sampling weights.
    cluster : str, optional
        Clusters, kept together in the folds and in the standard errors.
    max_iter : int, default 100
        Most targeting steps per curve and time.
    alpha : float, default 0.05
    random_state : int, default 42
    fluctuation : {'hazard', 'conditional'}, default 'hazard'
        With several event types, how the targeting step moves a hazard: on
        the logit of the hazard itself, or on the logit of its share of what
        the other types leave, one type at a time (the submodel of R
        ``survtmle``, under which the hazards never add up to more than
        one). Both solve the same score equation and differ by a second-order
        term; with one event type they are the same.

        .. versionadded:: 1.62.0

    Returns
    -------
    CausalResult
        ``estimate`` is the difference of the first arm after the reference in
        the survival probability (in the cumulative incidence of ``cause``
        with competing events) at the last of ``times``. ``detail`` is a long
        table: ``quantity`` (``survival``, ``cuminc``, ``rmst`` and their
        ``_diff``), ``arm``, ``time``, ``cause``, estimate, standard error and
        interval.

    Notes
    -----
    Every time has its own targeting step, so a curve may have small
    increases; they are within sampling error. The restricted mean survival
    time (``rmst``) is the area under the stepwise curve up to ``time``.

    A unit censored inside a period is counted as event-free up to the start
    of that period, so wide periods lose information. In a period events are
    taken to come before censoring.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 600
    >>> d = pd.DataFrame({"x": rng.normal(size=n), "a": rng.integers(0, 2, n)})
    >>> t = rng.geometric(1 / (1 + np.exp(1.5 + d["a"] - 0.5 * d["x"])))
    >>> d["time"], d["status"] = np.minimum(t, 5), (t <= 5).astype(int)
    >>> r = sp.survival_tmle(d, "time", "status", "a", ["x"],
    ...                      outcome_learner="linear",
    ...                      propensity_learner="linear")
    >>> r.estimate > 0       # treatment raises survival to period 5
    True

    References
    ----------
    Moore, K. L. & van der Laan, M. J. (2009). Increasing Power in Randomized
    Trials with Right Censored Outcomes Through Covariate Adjustment. *Journal
    of Biopharmaceutical Statistics*, 19(6), 1099-1131.
    [@moore2009increasing]

    Benkeser, D., Carone, M. & Gilbert, P. B. (2018). Improved estimation of
    the cumulative incidence of rare outcomes. *Statistics in Medicine*,
    37(2), 280-293. [@benkeser2018improved]
    """
    covariates = [covariates] if isinstance(covariates, str) else list(covariates)
    if estimator not in ("tmle", "onestep"):
        raise MethodIncompatibility(
            f"{_FN}: estimator must be 'tmle' or 'onestep', got {estimator!r}.",
            recovery_hint="Use 'tmle'.",
        )
    if fluctuation not in ("hazard", "conditional"):
        raise MethodIncompatibility(
            f"{_FN}: fluctuation must be 'hazard' or 'conditional', got "
            f"{fluctuation!r}.",
            recovery_hint="Use 'hazard'.",
        )
    if not 0 < censoring_bound < 1 or not 0 < alpha < 1:
        raise MethodIncompatibility(
            f"{_FN}: censoring_bound and alpha must be inside (0, 1).",
            recovery_hint="The defaults are 0.01 and 0.05.",
        )
    check_columns(
        data,
        {
            "duration": duration,
            "event": event,
            "treat": treat,
            "covariates": covariates,
            "weights": weights,
            "cluster": cluster,
        },
        function=f"sp.{_FN}",
    )
    used = [duration, event, treat, *covariates] + [c for c in (weights, cluster) if c]
    used = list(dict.fromkeys(used))
    keep = data[used].notna().all(axis=1).to_numpy()
    df = data.loc[keep, used]
    n = len(df)
    time = df[duration].to_numpy(dtype=float)
    raw = df[event].to_numpy(dtype=float)
    causes = sorted(int(v) for v in np.unique(raw) if v > 0)
    if (raw < 0).any() or (raw != np.round(raw)).any() or not causes:
        raise MethodIncompatibility(
            f"{_FN}: {event!r} must be 0 for censored and 1 (2, ...) for events, "
            "with at least one event.",
            recovery_hint="Recode the event column.",
        )
    if (time <= 0).any() or not np.isfinite(time).all():
        raise MethodIncompatibility(
            f"{_FN}: {duration!r} must be positive.",
            recovery_hint="In whole-number time the first period is 1.",
        )
    cause = causes[0] if cause is None else cause
    if cause not in causes:
        raise MethodIncompatibility(
            f"{_FN}: cause={cause!r} is not an event type.",
            recovery_hint=f"Use one of {causes}.",
        )
    levels = sorted(df[treat].unique().tolist())
    arms = len(levels)
    if not 2 <= arms <= 10:
        raise MethodIncompatibility(
            f"{_FN}: {treat!r} takes {arms} values; 2 to 10 arms are supported.",
            recovery_hint="Use a discrete treatment given at time zero.",
        )
    if reference is not None and reference not in levels:
        raise MethodIncompatibility(
            f"{_FN}: reference={reference!r} is not a level of {treat!r}.",
            recovery_hint=f"Use one of {levels}.",
        )
    ref = 0 if reference is None else levels.index(reference)
    code = np.asarray(pd.Categorical(df[treat], categories=levels).codes)
    kind = np.searchsorted(causes, raw) + 1
    kind[raw == 0] = 0
    grid, seen = _periods(time, kind, time_grid)
    K = len(grid)
    over = seen > K  # event after the last period: seen through it
    kind[over] = 0
    seen = np.minimum(seen, K)
    few = [levels[k] for k in range(arms) if (kind[code == k] > 0).sum() < 5]
    if few:
        raise DataInsufficient(
            f"{_FN}: fewer than 5 events in arm {few[0]!r} within the periods.",
            recovery_hint="Widen time_grid or merge arms.",
        )
    w = np.ones(n)
    if weights is not None:
        w = df[weights].to_numpy(dtype=float)
        if not np.isfinite(w).all() or (w <= 0).any():
            raise MethodIncompatibility(
                f"{_FN}: weights must be finite and positive.",
                recovery_hint="Drop rows of weight zero.",
            )
        w = w / w.mean()
    cl = pd.factorize(df[cluster])[0] if cluster else None
    folds: Optional[np.ndarray]
    if fold_indices is not None:
        from ..core._validate import validate_fold_indices

        folds = validate_fold_indices(
            fold_indices, len(data), context=f"sp.{_FN}", keep=keep
        )
    else:
        folds = fl.draw_folds(n, int(n_folds), random_state, code, cl, _FN)

    W = df[covariates].to_numpy(dtype=float).reshape(n, len(covariates))
    d = _Data(seen, kind, code, W, w, weights is not None, K, len(causes))
    fits, g = _fit(
        d,
        arms,
        folds,
        "linear" if not covariates else outcome_learner,
        propensity_learner,
        "linear" if not covariates else censoring_learner,
        random_state,
    )
    low = int((g < propensity_bounds[0]).any(axis=1).sum())
    g = np.clip(g, *propensity_bounds)

    inc = np.empty((arms, len(causes), K))
    ics = np.empty((arms, len(causes), K, n))
    open_: List[str] = []
    for k in range(arms):
        G = np.maximum(fits[k].G, censoring_bound)
        for j in range(len(causes)):
            for t in range(1, K + 1):
                inc[k, j, t - 1], ics[k, j, t - 1], ok = target(
                    d,
                    k,
                    fits[k],
                    1 / (g[:, k : k + 1] * G),
                    j,
                    t,
                    int(max_iter),
                    estimator == "tmle",
                    fluctuation == "conditional",
                )
                if not ok:
                    open_.append(f"{levels[k]} at {grid[t - 1]:g}")
    _warn(open_, low, n, propensity_bounds[0])
    pick = _report_times(times, grid)
    detail, influence = _tabulate(
        inc, ics, levels, ref, causes, grid, pick, cluster_se(cl, n), alpha
    )
    several = len(causes) > 1
    head = detail[
        (detail["quantity"] == ("cuminc_diff" if several else "survival_diff"))
        & (detail["time"] == grid[pick[-1]])
        & (detail["cause"] == cause if several else True)
    ].iloc[0]
    other = levels[1 if ref == 0 else 0]
    what = f"F{cause}" if several else "S"
    result = CausalResult(
        method=(
            "Targeted maximum likelihood"
            if estimator == "tmle"
            else "One-step estimator"
        )
        + (", cumulative incidence" if several else ", survival curves"),
        estimand=f"{what}({grid[pick[-1]]:g} | {other}) - "
        f"{what}({grid[pick[-1]]:g} | {levels[ref]})",
        estimate=float(head["estimate"]),
        se=float(head["se"]),
        pvalue=float(head["pvalue"]),
        ci=(float(head["ci_lower"]), float(head["ci_upper"])),
        alpha=alpha,
        n_obs=n,
        detail=detail,
        model_info={
            "levels": levels,
            "reference": levels[ref],
            "causes": causes,
            "periods": grid.tolist(),
            "n_events": {c: int((kind == i + 1).sum()) for i, c in enumerate(causes)},
            "n_censored": int(((kind == 0) & (seen < K)).sum()),
            "estimator": estimator,
            "n_folds": 1 if folds is None else int(np.unique(folds).size),
            "propensity_min": float(g.min()),
            "censoring_min": float(min(f.G.min() for f in fits)),
            "influence_functions": influence.set_axis(df.index),
            "weights": weights,
            "cluster": cluster,
            "se_method": "efficient_influence_function",
        },
        _citation_key="survival_tmle",
    )
    from ..output._lineage import attach_provenance

    attach_provenance(
        result,
        function=f"sp.{_FN}",
        params={
            "duration": duration,
            "event": event,
            "treat": treat,
            "covariates": covariates,
        },
        data=data,
        overwrite=False,
    )
    return result


def _report_times(times: Optional[Sequence[float]], grid: np.ndarray) -> List[int]:
    """Position of the last period that ends by each time."""
    if times is None:
        return list(range(len(grid)))
    want = np.unique(np.asarray(times, dtype=float))
    at = np.searchsorted(grid, want, side="right") - 1
    if want.size == 0 or at.min() < 0 or want.max() > grid[-1]:
        raise MethodIncompatibility(
            f"{_FN}: times must be between {grid[0]:g} and {grid[-1]:g}, the ends "
            "of the first and the last period.",
            recovery_hint="Set time_grid to model other periods.",
        )
    return sorted(set(at.tolist()))


def _warn(open_: List[str], low: int, n: int, bound: float) -> None:
    if open_:
        warnings.warn(
            AssumptionWarning(
                f"{_FN}: the targeting step did not converge for {len(open_)} "
                f"curve points (first: arm {open_[0]}).",
                recovery_hint="Raise max_iter or censoring_bound, or use "
                "estimator='onestep'.",
                diagnostics={"points": open_},
            ),
            stacklevel=3,
        )
    if low > 0.05 * n:
        warnings.warn(
            AssumptionWarning(
                f"{_FN}: {low} of {n} rows have an arm with probability below "
                f"{bound:g}; overlap is poor.",
                recovery_hint="Trim the sample or compare fewer arms.",
                diagnostics={"n_low": low},
            ),
            stacklevel=3,
        )


def _tabulate(
    inc: np.ndarray,
    ics: np.ndarray,
    levels: List[Any],
    ref: int,
    causes: List[int],
    grid: np.ndarray,
    pick: List[int],
    se_of: Any,
    alpha: float,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """The long table, and the influence function of each of its rows."""
    z = float(stats.norm.ppf(1 - alpha / 2))
    arms, K = len(levels), len(grid)
    S, phi_S = 1 - inc.sum(axis=1), -ics.sum(axis=1)
    width = np.diff(np.r_[0.0, grid])
    rows: List[Dict[str, Any]] = []
    phis: List[np.ndarray] = []

    def curve(k: int, what: str, j: int, t: int) -> Tuple[float, np.ndarray]:
        if what == "cuminc":
            return float(inc[k, j, t]), ics[k, j, t]
        if what == "survival":
            return float(S[k, t]), phi_S[k, t]
        # survival is one in the first period and S(t) after it
        area = width[0] + float(width[1 : t + 1] @ S[k, :t])
        return area, np.asarray(width[1 : t + 1] @ phi_S[k, :t])

    def add(what: str, arm: Any, t: int, j: int, est: float, phi: np.ndarray) -> None:
        se = float(se_of(phi))
        rows.append(
            {
                "quantity": what,
                "arm": arm,
                "time": float(grid[t]),
                "cause": causes[j] if what.startswith("cuminc") else np.nan,
                "estimate": est,
                "se": se,
                "pvalue": float(2 * stats.norm.sf(abs(est / se))) if se > 0 else np.nan,
                "ci_lower": est - z * se,
                "ci_upper": est + z * se,
            }
        )
        phis.append(phi)

    kinds = [("survival", 0)]
    if len(causes) > 1:
        kinds += [("cuminc", j) for j in range(len(causes))]
    for what, j in kinds + [("rmst", 0)]:
        at = [pick[-1]] if what == "rmst" else pick
        if what == "rmst" and K < 2:
            continue
        for k in range(arms):
            for t in at:
                add(what, levels[k], t, j, *curve(k, what, j, t))
        for k in range(arms):
            if k == ref:
                continue
            for t in at:
                e1, f1 = curve(k, what, j, t)
                e0, f0 = curve(ref, what, j, t)
                add(f"{what}_diff", levels[k], t, j, e1 - e0, f1 - f0)
    return pd.DataFrame(rows), pd.DataFrame(np.column_stack(phis))


CausalResult._CITATIONS["survival_tmle"] = (
    "@article{moore2009increasing,\n"
    "  title={Increasing Power in Randomized Trials with Right Censored "
    "Outcomes Through Covariate Adjustment},\n"
    "  author={Moore, K. L. and van der Laan, M. J.},\n"
    "  journal={Journal of Biopharmaceutical Statistics},\n"
    "  volume={19},\n"
    "  number={6},\n"
    "  pages={1099--1131},\n"
    "  year={2009},\n"
    "  doi={10.1080/10543400903243017},\n"
    "}"
)
