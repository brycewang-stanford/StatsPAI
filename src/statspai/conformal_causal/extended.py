"""
Continuous-treatment and interference-aware conformal causal inference.

Extends :func:`conformal_cate` (Lei-Candes 2021) along two axes
highlighted by the 2025 systematic review of conformal treatment-effect
procedures (arXiv:2509.21660):

- :func:`conformal_continuous` is split conformal prediction of ``Y``
  from ``(T, X)`` with a continuous dose ``T`` as one of the regressors. It
  does not correct for the shift in the dose distribution that an
  intervention causes, which is what Schröder et al. (arXiv:2407.03094,
  2024) do.
- :func:`conformal_interference` — cluster-exchangeable conformal
  intervals for individual treatment effects in networks where the
  spillover from neighbours violates standard exchangeability. Implements
  the cluster-level split-conformal approach (Lei, Sesia, Candes 2021
  extended to HTE on networks).

Both are *split-conformal* — no distributional assumptions — and rely
on a user-supplied scoring function.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

from .._aliases import accepts_aliases
from .._input_validation import check_columns, require_complete
from .._result_serialize import ResultProtocolMixin
from .conformal_ite import _split_conformal_quantile

__all__ = [
    "conformal_continuous",
    "conformal_interference",
    "ContinuousConformalResult",
    "InterferenceConformalResult",
]


@dataclass
class ContinuousConformalResult(ResultProtocolMixin):
    """Output of :func:`conformal_continuous`.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> t = rng.uniform(0, 5, 300); x = rng.normal(size=300)
    >>> train = pd.DataFrame({"y": 2 + 0.7 * t + 0.5 * x + rng.normal(0, 0.5, 300),
    ...                       "t": t, "x": x})
    >>> res = sp.conformal_continuous(train, y="y", treatment="t",
    ...     covariates=["x"], test_data=pd.DataFrame({"t": [1.0], "x": [0.0]}))
    >>> isinstance(res, sp.ContinuousConformalResult)
    True
    """

    alpha: float
    quantile: float
    predictions: pd.DataFrame  # columns: prediction, lo, hi
    model: Any
    dose_grid: Optional[np.ndarray] = None
    dose_curves: Optional[pd.DataFrame] = None

    def summary(self) -> str:
        lines = [
            "Continuous-Treatment Conformal Bands",
            "=" * 60,
            f"  alpha          : {self.alpha}",
            f"  calibration q  : {self.quantile:.6f}",
            f"  # test points  : {len(self.predictions)}",
        ]
        if self.dose_grid is not None:
            lines.append(
                f"  dose grid      : [{self.dose_grid[0]:.3f}, "
                f"{self.dose_grid[-1]:.3f}] ({len(self.dose_grid)} pts)"
            )
        return "\n".join(lines)


@dataclass
class InterferenceConformalResult(ResultProtocolMixin):
    """Output of :func:`conformal_interference`.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"cluster": np.repeat(np.arange(12), 8),
    ...                    "treat": rng.integers(0, 2, 96), "x": rng.normal(size=96)})
    >>> df["y"] = 1 + 0.6 * df.treat + 0.4 * df.x + rng.normal(0, 0.3, 96)
    >>> res = sp.conformal_interference(df, y="y", treatment="treat",
    ...     cluster="cluster", covariates=["x"], test_clusters=[0, 1])
    >>> isinstance(res, sp.InterferenceConformalResult)
    True
    """

    alpha: float
    quantile: float
    predictions: pd.DataFrame  # columns: cluster, prediction, lo, hi
    cluster_scores: pd.Series

    def summary(self) -> str:
        return "\n".join(
            [
                "Cluster-Exchangeable Conformal Inference on Networks",
                "=" * 60,
                f"  alpha            : {self.alpha}",
                f"  # clusters (cal) : {len(self.cluster_scores)}",
                f"  # test clusters  : {len(self.predictions)}",
                f"  calibration q    : {self.quantile:.6f}",
            ]
        )


# -------------------------------------------------------------------------
# Split conformal with a continuous dose as regressor
# -------------------------------------------------------------------------


@accepts_aliases(treat="treatment", seed="random_state")
def conformal_continuous(
    data: pd.DataFrame,
    *,
    y: str,
    treatment: str,
    covariates: Sequence[str],
    test_data: pd.DataFrame,
    dose_grid: Optional[Sequence[float]] = None,
    alpha: float = 0.1,
    estimator: Optional[Any] = None,
    calibration_frac: float = 0.5,
    random_state: int = 0,
) -> ContinuousConformalResult:
    """Split-conformal prediction of the outcome, dose as a regressor.

    This is plain split conformal prediction. It is not the method of
    Schröder et al. (2024), which calibrates under the propensity shift that
    setting the dose causes and covers the potential outcome ``Y(t)`` with a
    known or an estimated propensity.

    The band is ``prediction +/- q`` with one ``q`` for all rows, the
    conformal quantile of ``|Y - prediction|`` on the calibration split. It
    covers a new outcome with probability at least ``1 - alpha`` when the
    new ``(T, X, Y)`` is drawn like the training rows, dose included, on
    average over those rows. There is no coverage guarantee for ``Y(t)`` at
    a dose set by the user, for each dose separately, for the curve as a
    whole, or for the mean ``E[Y | T=t, X]``. Regions of the dose where the
    data are thin are the ones where the band is least reliable.

    Parameters
    ----------
    data : DataFrame
        Training sample with continuous ``treatment`` and outcome ``y``.
    y, treatment : str
    covariates : sequence of str
    test_data : DataFrame
        Test rows to predict on.
    dose_grid : sequence of float, optional
        If provided, ``dose_curves`` holds the prediction and the band
        with the same half-width ``q`` at each grid dose, one curve per
        test row. The coverage statement above does not extend to the
        curve.
    alpha : float, default 0.1
        Target miscoverage rate (``1 - alpha`` is the nominal coverage).
    estimator : sklearn-style regressor, optional
        Model for ``E[Y | T, X]``. Must accept ``fit(X, y)`` and
        ``predict(X)``. Defaults to a gradient-boosting regressor.
    calibration_frac : float, default 0.5
    random_state : int, default 0

    Returns
    -------
    ContinuousConformalResult

    Notes
    -----
    .. versionchanged:: 1.62.0
        The default tree ensembles are grown on covariates (and outcomes) of
        order one; scikit-learn's absolute tie rule used to ignore differences
        below 1e-7 in a covariate.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> t = rng.uniform(0, 5, n)            # continuous treatment / dose
    >>> x = rng.normal(size=n)
    >>> y = 2.0 + 0.7 * t + 0.5 * x + rng.normal(0, 0.5, n)
    >>> train = pd.DataFrame({'y': y, 't': t, 'x': x})
    >>> test = pd.DataFrame({'t': [1.0, 3.0], 'x': [0.0, 0.5]})
    >>> res = sp.conformal_continuous(
    ...     train, y='y', treatment='t', covariates=['x'],
    ...     test_data=test, alpha=0.1, random_state=0,
    ... )
    >>> list(res.predictions.columns)
    ['prediction', 'lo', 'hi']
    >>> bool((res.predictions['hi'] > res.predictions['lo']).all())
    True

    References
    ----------
    Related work, not implemented here: Schröder et al. (2024),
    arXiv:2407.03094. [@schroder2024conformal]
    """
    if estimator is None:
        from sklearn.ensemble import GradientBoostingRegressor

        from ..core._unit_learners import tree_units

        estimator = tree_units(
            GradientBoostingRegressor(
                n_estimators=100,
                max_depth=3,
                random_state=random_state,
            )
        )
    if not (0 < calibration_frac < 1):
        raise ValueError("`calibration_frac` must be in (0,1).")
    check_columns(
        data,
        {"y": y, "treatment": treatment, "covariates": list(covariates)},
        function="sp.conformal_continuous",
    )
    check_columns(
        test_data,
        {"treatment": treatment, "covariates": list(covariates)},
        function="sp.conformal_continuous (test_data)",
        extra_hint="test_data needs the treatment and covariate columns.",
    )

    rng = np.random.default_rng(random_state)
    idx = np.arange(len(data))
    rng.shuffle(idx)
    n_cal = int(calibration_frac * len(data))
    cal_idx = idx[:n_cal]
    train_idx = idx[n_cal:]
    X_train = data.iloc[train_idx][[treatment] + list(covariates)].to_numpy(dtype=float)
    y_train = data.iloc[train_idx][y].to_numpy(dtype=float)
    X_cal = data.iloc[cal_idx][[treatment] + list(covariates)].to_numpy(dtype=float)
    y_cal = data.iloc[cal_idx][y].to_numpy(dtype=float)
    estimator.fit(X_train, y_train)
    cal_pred = estimator.predict(X_cal)
    cal_scores = np.abs(y_cal - cal_pred)
    q = _split_conformal_quantile(cal_scores, alpha)

    # Point + bands for test rows
    X_test = test_data[[treatment] + list(covariates)].to_numpy(dtype=float)
    preds = estimator.predict(X_test)
    test_out = pd.DataFrame(
        {
            "prediction": preds,
            "lo": preds - q,
            "hi": preds + q,
        }
    )

    curves = None
    dose = np.array(dose_grid, dtype=float) if dose_grid is not None else None
    if dose is not None:
        curve_rows = []
        for i in range(len(test_data)):
            cov_row = X_test[i, 1:]  # drop treatment column
            for t in dose:
                X_design = np.concatenate([[t], cov_row])
                p = estimator.predict(X_design.reshape(1, -1))[0]
                curve_rows.append(
                    {
                        "test_idx": i,
                        "dose": t,
                        "prediction": p,
                        "lo": p - q,
                        "hi": p + q,
                    }
                )
        curves = pd.DataFrame(curve_rows)

    _result = ContinuousConformalResult(
        alpha=alpha,
        quantile=q,
        predictions=test_out,
        model=estimator,
        dose_grid=dose,
        dose_curves=curves,
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.conformal_causal.conformal_continuous",
            params={
                "y": y,
                "treatment": treatment,
                "covariates": list(covariates),
                "alpha": alpha,
                "calibration_frac": calibration_frac,
                "random_state": random_state,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result


# -------------------------------------------------------------------------
# Interference-aware conformal (cluster-exchangeable split)
# -------------------------------------------------------------------------


@accepts_aliases(treat="treatment", seed="random_state")
def conformal_interference(
    data: pd.DataFrame,
    *,
    y: str,
    treatment: str,
    cluster: str,
    covariates: Sequence[str],
    test_clusters: Sequence,
    alpha: float = 0.1,
    estimator: Optional[Any] = None,
    calibration_frac: float = 0.5,
    random_state: int = 0,
) -> InterferenceConformalResult:
    """Cluster-exchangeable split-conformal prediction under interference.

    When units within a cluster interfere (spillover, networks) but
    clusters are exchangeable, the exchangeable-data guarantee of split
    conformal survives at the **cluster** level. We compute a
    cluster-level absolute-residual score by averaging per-unit
    residuals inside each cluster, then build the usual split-conformal
    quantile over clusters.

    Parameters
    ----------
    data : DataFrame
        Full sample with cluster identifier ``cluster``.
    y, treatment, cluster : str
    covariates : sequence of str
    test_clusters : sequence
        Cluster IDs to predict on. Must appear in ``data``.
    alpha : float, default 0.1
    estimator : sklearn-style regressor, optional
    calibration_frac : float, default 0.5
    random_state : int, default 0

    Returns
    -------
    InterferenceConformalResult

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> rows = []   # 12 clusters; units within a cluster interfere
    >>> for c in range(12):
    ...     cluster_shock = rng.normal(0, 0.5)
    ...     for _ in range(rng.integers(5, 12)):
    ...         treat = rng.integers(0, 2)
    ...         x = rng.normal()
    ...         y = (1.0 + 0.6 * treat + 0.4 * x + cluster_shock
    ...              + rng.normal(0, 0.3))
    ...         rows.append({'cluster': c, 'treat': treat, 'x': x, 'y': y})
    >>> df = pd.DataFrame(rows)
    >>> res = sp.conformal_interference(
    ...     df, y='y', treatment='treat', cluster='cluster',
    ...     covariates=['x'], test_clusters=[0, 1], alpha=0.1, random_state=0,
    ... )
    >>> list(res.predictions['cluster'])
    [0, 1]
    >>> bool((res.predictions['hi'] > res.predictions['lo']).all())
    True

    Notes
    -----
    This is the cluster-exchangeable variant used in the Memmesheimer,
    Heuveline & Hesser (arXiv:2509.21660, 2025) systematic review as
    the recommended default when SUTVA is violated within clusters.

    .. versionchanged:: 1.62.0
        The default tree ensembles are grown on covariates (and outcomes) of
        order one; scikit-learn's absolute tie rule used to ignore differences
        below 1e-7 in a covariate.
    """
    if estimator is None:
        from sklearn.ensemble import GradientBoostingRegressor

        from ..core._unit_learners import tree_units

        estimator = tree_units(
            GradientBoostingRegressor(
                n_estimators=100,
                max_depth=3,
                random_state=random_state,
            )
        )
    check_columns(
        data,
        {
            "y": y,
            "treatment": treatment,
            "cluster": cluster,
            "covariates": list(covariates),
        },
        function="sp.conformal_interference",
    )
    require_complete(
        data,
        [y, treatment, cluster, *covariates],
        function="conformal_interference",
        why="a cluster's score is taken over all its members",
        recovery_hint="Drop the incomplete rows before the call if they may be "
        "ignored.",
    )
    clusters_all = data[cluster].unique()
    clusters_train_cal = [c for c in clusters_all if c not in set(test_clusters)]
    if len(clusters_train_cal) < 4:
        raise ValueError(
            "Need >= 4 non-test clusters for cluster split-conformal; got "
            f"{len(clusters_train_cal)}."
        )

    rng = np.random.default_rng(random_state)
    order = np.array(clusters_train_cal, dtype=object)
    rng.shuffle(order)
    n_cal = max(2, int(calibration_frac * len(order)))
    cal_clusters = set(order[:n_cal].tolist())
    train_clusters = set(order[n_cal:].tolist())
    if not train_clusters:
        raise ValueError("Training cluster set is empty; reduce `calibration_frac`.")

    train_mask = data[cluster].isin(train_clusters)
    cal_mask = data[cluster].isin(cal_clusters)
    X_train = data.loc[train_mask, [treatment] + list(covariates)].to_numpy(dtype=float)
    y_train = data.loc[train_mask, y].to_numpy(dtype=float)
    X_cal = data.loc[cal_mask, [treatment] + list(covariates)].to_numpy(dtype=float)
    y_cal = data.loc[cal_mask, y].to_numpy(dtype=float)
    cal_cluster_series = data.loc[cal_mask, cluster].to_numpy()

    estimator.fit(X_train, y_train)
    cal_pred = estimator.predict(X_cal)
    cal_abs = np.abs(y_cal - cal_pred)
    cal_scores = pd.Series(cal_abs).groupby(cal_cluster_series).mean()
    q = _split_conformal_quantile(cal_scores.to_numpy(), alpha)

    test_rows = []
    for cid in test_clusters:
        sub = data.loc[data[cluster] == cid]
        if sub.empty:
            raise ValueError(f"Test cluster {cid!r} not found in data.")
        Xc = sub[[treatment] + list(covariates)].to_numpy(dtype=float)
        pred_c = float(estimator.predict(Xc).mean())
        test_rows.append(
            {
                "cluster": cid,
                "prediction": pred_c,
                "lo": pred_c - q,
                "hi": pred_c + q,
            }
        )

    return InterferenceConformalResult(
        alpha=alpha,
        quantile=q,
        predictions=pd.DataFrame(test_rows),
        cluster_scores=cal_scores,
    )
