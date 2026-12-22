"""
Conformal intervals for the individual effects at several decision points.

Split conformal at every stage, given the history recorded for it, with a
Bonferroni adjustment across stages for joint coverage. This is not the
method of Bose and Dempsey (2025, arXiv:2512.08828), which bounds the
coverage under non-exchangeable data. [@bose2025prediction]

The interval at a stage is for the individual effect ``Y(1) - Y(0)``, so
its half-width is the sum of two split-conformal quantiles, one per arm,
each at level ``1 - alpha_k / 2``: the effect lies inside whenever both
potential outcomes lie inside their own intervals, whatever the
dependence between them. A half-width taken from a single outcome's
residuals covers one potential outcome, not their difference.

The calibration is unweighted, which is valid when the treatment at each
stage is randomised with a probability that does not depend on the history.
Otherwise the arm-specific quantiles would need covariate-shift weights.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..exceptions import DataInsufficient


@dataclass
class MultiDPConformalResult(ResultProtocolMixin):
    """Multi-decision-point conformal ITE intervals.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> x1 = rng.normal(0, 1, n)
    >>> d1 = rng.binomial(1, 0.5, n)
    >>> y1 = 1.0 + 0.5 * x1 + 0.8 * d1 + rng.normal(0, 0.5, n)
    >>> x2 = 0.5 * x1 + rng.normal(0, 1, n)
    >>> d2 = rng.binomial(1, 0.5, n)
    >>> y2 = 0.5 + 0.3 * x2 + 0.6 * d2 + rng.normal(0, 0.5, n)
    >>> df = pd.DataFrame({"x1": x1, "d1": d1, "y1": y1,
    ...                    "x2": x2, "d2": d2, "y2": y2})
    >>> res = sp.conformal_ite_multidp(
    ...     df,
    ...     y_per_stage=["y1", "y2"],
    ...     treat_per_stage=["d1", "d2"],
    ...     history_per_stage=[["x1"], ["x1", "x2"]],
    ...     alpha=0.1,
    ... )
    >>> isinstance(res, sp.MultiDPConformalResult)
    True
    >>> res.n_stages
    2
    >>> res.cumulative_interval.shape
    (200, 2)
    """

    intervals_per_stage: List[np.ndarray]  # K elements of (n_test, 2)
    cumulative_interval: np.ndarray  # (n_test, 2) for sum over stages
    coverage_target: float
    n_stages: int
    n_test: int

    def summary(self) -> str:
        rows = [
            "Multi-Decision-Point Conformal ITE",
            "=" * 42,
            f"  Stages   : {self.n_stages}",
            f"  Test N   : {self.n_test}",
            f"  Target  α: {self.coverage_target:.3f}"
            f"  (Bonferroni-adjusted per stage:"
            f" {self.coverage_target / max(self.n_stages, 1):.3f})",
            f"  Mean cum width: "
            f"{(self.cumulative_interval[:, 1] - self.cumulative_interval[:, 0]).mean():.4f}",
        ]
        return "\n".join(rows)


def _conformal_quantile(resid: np.ndarray, level: float, label: str) -> float:
    """Split-conformal quantile ``ceil((n + 1)(1 - level))``-th residual.

    With too few calibration points the finite-sample quantile does not
    exist. The largest residual is used and the shortfall is reported.
    """
    n = len(resid)
    if n == 0:
        raise DataInsufficient(
            f"conformal_ite_multidp: no calibration observations at {label}."
        )
    rank = int(np.ceil((n + 1) * (1 - level)))
    if rank > n:
        warnings.warn(
            f"conformal_ite_multidp: {n} calibration residuals at {label} "
            f"cannot support level {1 - level:.4f} (needs "
            f"{int(np.ceil(1 / level)) - 1}); using the largest residual, "
            "so the interval is narrower than the nominal guarantee.",
            RuntimeWarning,
            stacklevel=3,
        )
        rank = n
    return float(np.sort(resid)[rank - 1])


def conformal_ite_multidp(
    data: pd.DataFrame,
    y_per_stage: List[str],
    treat_per_stage: List[str],
    history_per_stage: List[List[str]],
    test_data: Optional[pd.DataFrame] = None,
    alpha: float = 0.1,
    seed: int = 0,
) -> MultiDPConformalResult:
    """
    Conformal intervals for the individual effect at each decision point.

    Parameters
    ----------
    data : pd.DataFrame
        Long-format wide data: each row = subject; columns include
        stage-specific outcomes / treatments / histories.
    y_per_stage : list of str
        Outcome column at each stage k = 1, ..., K.
    treat_per_stage : list of str
        Binary treatment at each stage.
    history_per_stage : list of list of str
        History (covariates available at decision time k).
    test_data : pd.DataFrame, optional
        New rows, drawn like the training rows. The default is the training
        data, half of which the models were fitted on.
    alpha : float, default 0.1
        Joint miscoverage over all stages.
    seed : int

    Returns
    -------
    MultiDPConformalResult

    Notes
    -----
    At each stage a linear regression per arm is fitted on half of the rows
    and one absolute-residual quantile per arm is taken on the other half at
    level ``alpha / (2 K)``. For new rows all ``K`` effects lie in their
    intervals at once with probability at least ``1 - alpha``, whatever the
    outcome model, if the treatment at every stage is randomised with a
    probability that does not depend on the history. The calibration is not
    weighted. With a history-dependent treatment the coverage can be lower:
    84% at a nominal 90% in a one-stage simulation where treatment is rare
    where the treated outcome varies most. :func:`conformal_ite_interval`
    weights by the propensity and covered 97% there.

    A stage effect is the difference between treating and not treating at that
    stage, given the history as it happened. ``cumulative_interval`` is for
    the sum of these differences, not for the effect of one treatment
    sequence against another.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> x1 = rng.normal(0, 1, n)
    >>> d1 = rng.binomial(1, 0.5, n)
    >>> y1 = 1.0 + 0.5 * x1 + 0.8 * d1 + rng.normal(0, 0.5, n)
    >>> x2 = 0.5 * x1 + rng.normal(0, 1, n)
    >>> d2 = rng.binomial(1, 0.5, n)
    >>> y2 = 0.5 + 0.3 * x2 + 0.6 * d2 + rng.normal(0, 0.5, n)
    >>> df = pd.DataFrame({"x1": x1, "d1": d1, "y1": y1,
    ...                    "x2": x2, "d2": d2, "y2": y2})
    >>> res = sp.conformal_ite_multidp(
    ...     df,
    ...     y_per_stage=["y1", "y2"],
    ...     treat_per_stage=["d1", "d2"],
    ...     history_per_stage=[["x1"], ["x1", "x2"]],
    ...     alpha=0.1,
    ... )
    >>> res.n_stages
    2
    >>> len(res.intervals_per_stage)
    2
    """
    K = len(y_per_stage)
    if K != len(treat_per_stage) or K != len(history_per_stage):
        raise ValueError(
            "y_per_stage / treat_per_stage / history_per_stage must "
            "all be the same length (K stages)."
        )
    used = list(
        dict.fromkeys(
            [*y_per_stage, *treat_per_stage, *(c for h in history_per_stage for c in h)]
        )
    )
    # a missing value elsewhere in the frame is no reason to lose the row
    df = data.dropna(subset=used).reset_index(drop=True)
    test_df = test_data if test_data is not None else df
    n_test = len(test_df)
    rng = np.random.default_rng(seed)

    # Bonferroni per-stage α
    alpha_k = alpha / K

    intervals_per_stage = []
    cum_lower = np.zeros(n_test)
    cum_upper = np.zeros(n_test)
    for k in range(K):
        from sklearn.linear_model import LinearRegression

        Y = df[y_per_stage[k]].to_numpy(float)
        D = df[treat_per_stage[k]].to_numpy(int)
        Xcols = list(history_per_stage[k])
        if not Xcols:
            raise ValueError(f"Stage {k}: history must be non-empty.")
        X = df[Xcols].to_numpy(float)
        Xt = test_df[Xcols].to_numpy(float)

        # Split-conformal: 50/50 split
        n = len(df)
        perm = rng.permutation(n)
        train = perm[: n // 2]
        cal = perm[n // 2 :]
        m1 = LinearRegression().fit(X[train][D[train] == 1], Y[train][D[train] == 1])
        m0 = LinearRegression().fit(X[train][D[train] == 0], Y[train][D[train] == 0])
        # Calibration residuals, one quantile per arm at 1 - alpha_k / 2:
        # the union bound over the two potential outcomes gives the
        # effect its 1 - alpha_k.
        q = 0.0
        for arm, model in ((1, m1), (0, m0)):
            in_arm = D[cal] == arm
            resid = np.abs(Y[cal][in_arm] - model.predict(X[cal][in_arm]))
            q += _conformal_quantile(resid, alpha_k / 2.0, f"stage {k + 1}, arm {arm}")
        ite_k = m1.predict(Xt) - m0.predict(Xt)
        interval_k = np.column_stack([ite_k - q, ite_k + q])
        intervals_per_stage.append(interval_k)
        cum_lower += interval_k[:, 0]
        cum_upper += interval_k[:, 1]

    return MultiDPConformalResult(
        intervals_per_stage=intervals_per_stage,
        cumulative_interval=np.column_stack([cum_lower, cum_upper]),
        coverage_target=alpha,
        n_stages=K,
        n_test=n_test,
    )
