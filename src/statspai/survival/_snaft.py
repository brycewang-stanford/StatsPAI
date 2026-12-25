"""g-estimation of a structural nested accelerated failure time model.

Point treatment ``A``, survival time ``T`` and administrative end of
follow-up ``K`` (Hernán and Robins, *Causal Inference: What If*, Section
17.5 and Program 17.5). The model is

.. math::

    T^{a=0} = T \\exp(\\psi A),

so ``exp(-psi)`` is the ratio of survival times under treatment and no
treatment. Because ``T^{a=0}`` is not observed beyond ``K``, the
counterfactual time is artificially censored at ``C(psi) = K min(1,
e^psi)``, the earliest time any person could be censored on the
counterfactual scale, and the indicator ``Delta(psi)`` that the
counterfactual time is observed replaces it in the estimating function

.. math::

    U(\\psi) = \\sum_i \\Delta_i(\\psi) \\{A_i - \\Pr(A_i = 1 \\mid L_i)\\}.

The test statistic ``U(psi)^2 / sum_i (s_i - s_bar)^2`` with ``s_i`` the
summands is a step function of ``psi``: it changes only where some
person's ``Delta`` changes. The estimate is therefore a set; the function
finds every jump point exactly, reports the interval on which the
statistic is smallest, and inverts the test for the confidence set.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
from scipy import stats

from .._input_validation import require_complete
from .._result_serialize import ResultProtocolMixin
from ..exceptions import DataInsufficient, MethodIncompatibility


@dataclass
class SNAFTResult(ResultProtocolMixin):
    """Result of :func:`sp.snaft`.

    Attributes
    ----------
    psi : float
        Midpoint of ``psi_set``.
    psi_set : tuple
        Closed interval on which the test statistic attains its minimum
        (the statistic is a step function, so the minimiser is a set).
    objective : float
        The minimum of the statistic.
    ci : tuple
        Hull of ``{psi : statistic < chi2_1(1 - alpha)}``; ``-inf`` /
        ``inf`` when the set is unbounded.
    ci_convex : bool
        False when the acceptance set has holes inside ``ci``.
    time_ratio : float
        ``exp(-psi)``, the ratio of survival times treated / untreated.
    profile : pd.DataFrame
        The statistic on each piece: ``lower``, ``upper``, ``objective``.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> n = 300
    >>> x = rng.normal(size=n)
    >>> a = (rng.random(n) < 1 / (1 + np.exp(-x))).astype(float)
    >>> t0 = rng.exponential(60 * np.exp(0.3 * x))
    >>> t = t0 * np.exp(-0.2 * a)
    >>> df = pd.DataFrame({"t": np.minimum(t, 120), "d": (t <= 120) * 1,
    ...                    "a": a, "x": x})
    >>> r = sp.snaft(df, duration="t", event="d", treat="a",
    ...              covariates=["x"], horizon=120)
    >>> bool(r.ci[0] < r.psi < r.ci[1])
    True
    """

    psi: float
    psi_set: tuple
    objective: float
    ci: tuple
    ci_convex: bool
    time_ratio: float
    n: int
    n_events: int
    horizon: float
    alpha: float
    critical_value: float
    profile: pd.DataFrame
    method: str = "SNAFT g-estimation with artificial censoring"
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    _statistic: Any = field(default=None, repr=False, compare=False)

    @property
    def params(self) -> pd.Series:
        return pd.Series({"psi": self.psi}, name="coef")

    def statistic(self, psi: float) -> float:
        """The test statistic at ``psi`` (as the book's ``sumeef``)."""
        return float(self._statistic(float(psi)))

    def summary(self) -> str:
        lo, hi = self.psi_set
        return (
            "Structural nested AFT model, g-estimation\n"
            f"  n = {self.n}, events = {self.n_events}, horizon K = "
            f"{self.horizon:g}\n"
            f"  psi minimises the statistic on [{lo:.6f}, {hi:.6f}]; "
            f"midpoint {self.psi:.6f}\n"
            f"  minimum statistic {self.objective:.6g}\n"
            f"  {int(round(100 * (1 - self.alpha)))}% confidence set "
            f"[{self.ci[0]:.6f}, {self.ci[1]:.6f}]"
            + ("" if self.ci_convex else " (with holes)")
            + f"\n  survival-time ratio exp(-psi) = {self.time_ratio:.6f}"
        )

    def __repr__(self) -> str:  # pragma: no cover
        return self.summary()


def _terms(covariates: Optional[Union[List[str], str]]) -> List[str]:
    if isinstance(covariates, str):
        return [c.strip() for c in covariates.split("+")]
    return list(covariates or [])


def _fit_propensity(data: pd.DataFrame, treat: str, covariates: List[str]) -> Any:
    from ..regression.logit_probit import logit

    rhs = " + ".join(covariates) if covariates else "1"
    # everybody needs a score: a stratum in which all are treated keeps one
    # near 1 (R glm), where Stata's rule would leave it without
    model = logit(f"{treat} ~ {rhs}", data=data, perfect_prediction="keep")
    return np.asarray(model.predict(data), dtype=float)


def snaft(
    data: pd.DataFrame,
    duration: str,
    event: str,
    treat: str,
    horizon: Union[float, str],
    covariates: Optional[Union[List[str], str]] = None,
    propensity: Optional[str] = None,
    alpha: float = 0.05,
) -> SNAFTResult:
    """g-estimation of a structural nested accelerated failure time model.

    Parameters
    ----------
    data : pd.DataFrame
        One row per person.
    duration : str
        Observed time: the event time, or the end of follow-up.
    event : str
        1 if the event was observed, 0 if follow-up ended first. Only
        administrative censoring at ``horizon`` is allowed: a row with
        ``event = 0`` must have ``duration >= horizon``.
    treat : str
        Binary 0/1 point treatment.
    horizon : float or str
        Administrative end of follow-up ``K`` (120 months in the book), or
        the column that holds it when subjects entered at different dates.
        It must be known for everyone, the deaths included.
    covariates : list of str or str, optional
        Columns (or a patsy right-hand side) of the logistic model for
        ``Pr(A = 1 | L)``, fitted on ``data``. Either this or
        ``propensity`` is required.
    propensity : str, optional
        Column with ``Pr(A = 1 | L)`` already estimated (e.g. on a larger
        sample than the one the estimating function uses, as the book does).
    alpha : float, default 0.05
        The confidence set is ``{psi : statistic < chi2_1(1 - alpha)}``.

    Returns
    -------
    SNAFTResult

    Notes
    -----
    The artificial censoring indicator follows the book's program exactly:
    for ``psi >= 0`` it is ``A = 0`` or ``T e^psi <= K``; for ``psi < 0`` it
    is ``A = 1`` or ``T < K e^psi``. A row with ``event = 0`` never has its
    counterfactual time observed. Rows still count in the centring and the
    variance of the statistic, so restricting the data to the deaths (the
    book's Program 17.5) changes the statistic but not the zero set of
    ``U(psi)``.

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> df = sp.datasets.nhefs()
    >>> df["survtime"] = np.where(df.death == 1,
    ...                           (df.yrdth - 83) * 12 + df.modth, 120.0)
    >>> r = sp.snaft(df, duration="survtime", event="death", treat="qsmk",
    ...              horizon=120, covariates="sex + race + age + wt71")
    >>> bool(r.psi_set[0] <= r.psi <= r.psi_set[1])
    True
    """
    fn = "snaft"
    if not isinstance(data, pd.DataFrame):
        raise MethodIncompatibility(f"{fn}: data must be a pandas DataFrame.")
    if (covariates is None) == (propensity is None):
        raise MethodIncompatibility(
            f"{fn}: pass exactly one of covariates= (fit Pr(A=1|L)) and "
            "propensity= (a column of fitted probabilities)."
        )
    cols = [duration, event, treat] + ([propensity] if propensity else [])
    if isinstance(horizon, str):
        cols.append(horizon)
    absent = [c for c in cols if c not in data.columns]
    if absent:
        raise MethodIncompatibility(f"{fn}: columns not found: {absent}.")
    df = data.reset_index(drop=True)
    require_complete(
        df,
        cols + re.findall(r"[A-Za-z_]\w*", " ".join(_terms(covariates))),
        function=fn,
        why="every subject enters the estimating equation",
    )
    if isinstance(horizon, str):
        K = df[horizon].to_numpy(dtype=float)
    else:
        K = np.full(len(df), float(horizon))
    T = df[duration].to_numpy(dtype=float)
    d = df[event].to_numpy(dtype=float)
    A = df[treat].to_numpy(dtype=float)
    if not set(np.unique(d)) <= {0.0, 1.0} or not set(np.unique(A)) <= {0.0, 1.0}:
        raise MethodIncompatibility(f"{fn}: event and treat must be coded 0/1.")
    if np.any(T <= 0) or np.any(K <= 0):
        raise MethodIncompatibility(f"{fn}: durations and horizon must be > 0.")
    if np.any((d == 1) & (T > K)):
        raise MethodIncompatibility(
            f"{fn}: events after the horizon; set them to event = 0 with "
            "duration = horizon (administrative censoring)."
        )
    if np.any((d == 0) & (T < K)):
        raise MethodIncompatibility(
            f"{fn}: {int(np.sum((d == 0) & (T < K)))} rows are censored "
            "before the horizon; artificial censoring handles only "
            "administrative censoring at the horizon.",
            recovery_hint="Model the censoring with inverse-probability "
            "weights, or restrict to a sample with complete follow-up.",
        )
    if propensity is not None:
        p = df[propensity].to_numpy(dtype=float)
    else:
        p = _fit_propensity(df, treat, _terms(covariates))
    if np.any((p <= 0) | (p >= 1)):
        raise MethodIncompatibility(f"{fn}: propensities must lie in (0, 1).")
    n = len(df)
    resid = A - p
    ev = d == 1
    log_ratio = np.log(K / T)

    def statistic(psi: float) -> float:
        if psi >= 0:
            delta = (A == 0) | (psi <= log_ratio)
        else:
            delta = (A == 1) | (psi > -log_ratio)
        s = (delta & ev) * resid
        total = s.sum()
        s = s - total / n
        sigma = float(s @ s)
        return float(total**2 / (sigma if sigma != 0 else 1e-16))

    # jump points: A = 1 events at log(K / T) >= 0, A = 0 events at
    # -log(K / T) <= 0
    jumps = np.unique(np.r_[log_ratio[ev & (A == 1)], -log_ratio[ev & (A == 0)], 0.0])
    # evaluate on every open piece and at every jump point
    pieces = np.r_[jumps[0] - 1.0, (jumps[:-1] + jumps[1:]) / 2.0, jumps[-1] + 1.0]
    lower = np.r_[-np.inf, jumps]
    upper = np.r_[jumps, np.inf]
    obj_piece = np.array([statistic(v) for v in pieces])
    obj_jump = np.array([statistic(v) for v in jumps])
    profile = pd.DataFrame({"lower": lower, "upper": upper, "objective": obj_piece})

    best = float(min(obj_piece.min(), obj_jump.min()))
    tol = 1e-12 * max(1.0, best)
    on = np.flatnonzero(obj_piece <= best + tol)
    js = np.flatnonzero(obj_jump <= best + tol)
    lo_c = [lower[i] for i in on] + [jumps[j] for j in js]
    hi_c = [upper[i] for i in on] + [jumps[j] for j in js]
    psi_lo, psi_hi = float(min(lo_c)), float(max(hi_c))
    if not (np.isfinite(psi_lo) and np.isfinite(psi_hi)):
        raise DataInsufficient(
            f"{fn}: the statistic is smallest on an unbounded set of psi; "
            "psi is not identified from these data."
        )
    psi_hat = 0.5 * (psi_lo + psi_hi)

    crit = float(stats.chi2.ppf(1 - alpha, 1))
    acc_piece = obj_piece < crit
    acc_jump = obj_jump < crit
    lo_a = [lower[i] for i in np.flatnonzero(acc_piece)] + list(jumps[acc_jump])
    hi_a = [upper[i] for i in np.flatnonzero(acc_piece)] + list(jumps[acc_jump])
    ci = (float(min(lo_a)), float(max(hi_a)))
    inside = (pieces > ci[0]) & (pieces < ci[1])
    convex = bool(np.all(acc_piece[inside]))

    return SNAFTResult(
        psi=psi_hat,
        psi_set=(psi_lo, psi_hi),
        objective=best,
        ci=ci,
        ci_convex=convex,
        time_ratio=float(np.exp(-psi_hat)),
        n=n,
        n_events=int(ev.sum()),
        horizon=float(K.max()),
        alpha=alpha,
        critical_value=crit,
        profile=profile,
        diagnostics={
            "n_jumps": int(len(jumps)),
            "horizon_min": float(K.min()),
            "horizon_max": float(K.max()),
        },
        _statistic=statistic,
    )
