"""
Intervals for the individual effect from the differences of arm residuals.

One linear regression per arm is fitted on half of the rows. On the other
half, differences of a treated and a control residual approximate the
distribution of the error of ``mu1(x) - mu0(x)``, and the shortest window
that holds ``1 - alpha`` of them (after Gaussian kernel noise) is the
interval. One pair of offsets serves every row.

This is not the method of Wang and Qiao (2025), "Conformal Inference of
Individual Treatment Effects Using Conditional Density Estimates", which
scores with an estimated conditional density of the outcome and is marginally
valid. No density given the covariates is estimated here, and the interval
has no finite-sample guarantee. [@wang2025conformal]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from .._result_serialize import ResultProtocolMixin
from ..core._covariates import expands_categorical_covariates


@dataclass
class ConformalDensityResult(ResultProtocolMixin):
    """Intervals from the differences of arm residuals.

    Produced by :func:`conformal_density_ite`. Holds the per-test-point
    ``intervals`` (lower/upper), the ITE ``point_estimate`` and a
    formatted ``.summary()``.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> x1 = rng.normal(size=n)
    >>> x2 = rng.normal(size=n)
    >>> d = rng.integers(0, 2, n)
    >>> y = 1.5 * d + 0.5 * x1 - 0.3 * x2 + rng.normal(size=n)
    >>> df = pd.DataFrame({"y": y, "d": d, "x1": x1, "x2": x2})
    >>> res = sp.conformal_density_ite(
    ...     df, y="y", treat="d", covariates=["x1", "x2"], alpha=0.1, seed=0)
    >>> type(res).__name__
    'ConformalDensityResult'
    >>> res.intervals.shape
    (300, 2)
    >>> bool((res.intervals[:, 0] <= res.intervals[:, 1]).all())
    True
    >>> isinstance(res.summary(), str)
    True
    """

    intervals: np.ndarray  # (n_test, 2) [lower, upper]
    point_estimate: np.ndarray  # (n_test,) mu1(x) - mu0(x)
    coverage_target: float
    n_calibration: int
    n_test: int

    def summary(self) -> str:
        widths = self.intervals[:, 1] - self.intervals[:, 0]
        return (
            "Conditional Density Conformal ITE\n"
            "=" * 42 + "\n"
            f"  Target coverage : {1 - self.coverage_target:.2f}\n"
            f"  Calibration N   : {self.n_calibration}\n"
            f"  Test N          : {self.n_test}\n"
            f"  Mean ITE est    : {self.point_estimate.mean():+.4f}\n"
            f"  Mean width      : {widths.mean():.4f}\n"
            f"  Median width    : {np.median(widths):.4f}\n"
        )


@expands_categorical_covariates()
def conformal_density_ite(
    data: pd.DataFrame,
    y: str,
    treat: str,
    covariates: List[str],
    test_data: Optional[pd.DataFrame] = None,
    alpha: float = 0.1,
    bandwidth: Optional[float] = None,
    seed: int = 0,
) -> ConformalDensityResult:
    """
    Intervals for the individual effect from differences of arm residuals.

    Parameters
    ----------
    data : pd.DataFrame
        Training data with both treated and control units.
    y, treat : str
    covariates : list of str
    test_data : pd.DataFrame, optional
        Test set; defaults to ``data`` (in-sample intervals).
    alpha : float, default 0.1
        The window holds ``1 - alpha`` of the simulated residual
        differences. See Notes for when this is the coverage.
    bandwidth : float, optional
        Standard deviation of the kernel noise added to the differences;
        Silverman's rule on the calibration residuals by default.
    seed : int

    Returns
    -------
    ConformalDensityResult

    Notes
    -----
    Two linear regressions on half of the rows give the centre
    ``mu1(x) - mu0(x)``. The offsets are the ends of the shortest window that
    holds ``1 - alpha`` of at most 5,000 random differences of a treated and a
    control calibration residual. They are the same for every row, and the
    result is one interval even if the differences have several modes.

    The interval has no finite-sample guarantee. The two residuals of a pair
    belong to different units, so the window describes ``Y(1) - Y(0)`` only if
    the two errors of a unit are independent, which no data can check. If
    treatment depends on the covariates, the errors must not, and the linear
    models must hold. At a nominal 90% the coverage was 91% in a simulation
    where all this is true, and 77% when a unit's two errors are opposite.
    :func:`conformal_ite_interval` has a guarantee without these conditions.

    This is not the conditional density method of Wang and Qiao (2025)
    [@wang2025conformal].

    .. versionchanged:: 1.61.0
        The default bandwidth is no longer raised to 0.001, which widened the
        intervals of an outcome measured in small units.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> x1 = rng.normal(size=n)
    >>> x2 = rng.normal(size=n)
    >>> d = rng.integers(0, 2, n)
    >>> y = 1.5 * d + 0.5 * x1 - 0.3 * x2 + rng.normal(size=n)
    >>> df = pd.DataFrame({"y": y, "d": d, "x1": x1, "x2": x2})
    >>> res = sp.conformal_density_ite(
    ...     df, y="y", treat="d", covariates=["x1", "x2"], alpha=0.1, seed=0)
    >>> res.intervals.shape
    (300, 2)
    >>> res.point_estimate.shape
    (300,)
    >>> bool((res.intervals[:, 0] <= res.intervals[:, 1]).all())
    True
    """
    df = data[[y, treat] + list(covariates)].dropna().reset_index(drop=True)
    if df[treat].nunique() != 2:
        raise ValueError("Conformal density ITE requires binary treatment.")
    n = len(df)
    rng = np.random.default_rng(seed)

    # Split: 50% train (fit propensity / outcome models), 50% calibration
    perm = rng.permutation(n)
    n_train = n // 2
    train_idx = perm[:n_train]
    cal_idx = perm[n_train:]

    test_df = test_data if test_data is not None else df
    test_df = test_df[list(covariates)].dropna().reset_index(drop=True)

    Y = df[y].to_numpy(float)
    D = df[treat].to_numpy(int)
    X = df[covariates].to_numpy(float)

    # Step 1: one linear outcome model per arm on the training half
    from sklearn.linear_model import LinearRegression

    m1 = LinearRegression().fit(
        X[train_idx][D[train_idx] == 1], Y[train_idx][D[train_idx] == 1]
    )
    m0 = LinearRegression().fit(
        X[train_idx][D[train_idx] == 0], Y[train_idx][D[train_idx] == 0]
    )
    # Calibration residuals from each arm
    resid1 = Y[cal_idx][D[cal_idx] == 1] - m1.predict(X[cal_idx][D[cal_idx] == 1])
    resid0 = Y[cal_idx][D[cal_idx] == 0] - m0.predict(X[cal_idx][D[cal_idx] == 0])
    if bandwidth is None:
        # Silverman's rule on combined residuals
        sd = np.std(np.concatenate([resid1, resid0]), ddof=1)
        bandwidth = 1.06 * sd * (max(len(resid1) + len(resid0), 1)) ** (-1 / 5)
    bandwidth = max(float(bandwidth), 0.0)

    # Step 2: for each test point compute mu1(x), mu0(x) and ITE interval
    Xt = test_df.to_numpy(float)
    mu1 = m1.predict(Xt)
    mu0 = m0.predict(Xt)
    point = mu1 - mu0  # ITE point estimate

    # Distribution of the error of mu1 - mu0: differences of a treated and
    # a control residual. Pairing residuals of different units takes the two
    # errors of one unit as independent, which unconfoundedness does not
    # imply.
    abs_resids = np.concatenate([np.abs(resid1), np.abs(resid0)])
    n_cal = len(abs_resids)
    if n_cal < 5:
        # Fall back to Gaussian approximation for tiny calibration sets
        q = np.std(abs_resids) * stats.norm.ppf(1 - alpha / 2) if n_cal else 1.0
        intervals = np.column_stack([point - q, point + q])
    else:
        # Residual difference samples: r1_i - r0_j for all calibration
        # pairs (Monte-Carlo approximation to the convolution).
        n_mc = min(len(resid1) * len(resid0), 5000)
        if len(resid1) * len(resid0) > n_mc:
            # Random subsample of pairs to bound compute
            i_idx = rng.integers(0, len(resid1), n_mc)
            j_idx = rng.integers(0, len(resid0), n_mc)
            diff = resid1[i_idx] - resid0[j_idx]
        else:
            # Full cross product
            diff = (resid1[:, None] - resid0[None, :]).ravel()
        # Smooth the empirical difference distribution by adding
        # kernel noise with the chosen bandwidth (this is the KDE
        # of the ITE-residual distribution).
        diff_smoothed = diff + rng.normal(0.0, bandwidth, size=len(diff))
        diff_sorted = np.sort(diff_smoothed)
        # Pick the shortest interval holding 1 - alpha of the differences.
        # Sweep a window of size ceil((1-alpha) * m) over sorted
        # samples and pick the narrowest, following Hyndman (1996).
        m = len(diff_sorted)
        window = int(np.ceil((1.0 - alpha) * (m + 1)))
        window = min(window, m)
        if window < 2:
            q = float(np.std(diff_smoothed) * stats.norm.ppf(1 - alpha / 2))
            intervals = np.column_stack([point - q, point + q])
        else:
            best_width = np.inf
            best_lo = diff_sorted[0]
            best_hi = diff_sorted[-1]
            for lo_i in range(m - window + 1):
                hi_i = lo_i + window - 1
                w = diff_sorted[hi_i] - diff_sorted[lo_i]
                if w < best_width:
                    best_width = w
                    best_lo = diff_sorted[lo_i]
                    best_hi = diff_sorted[hi_i]
            # Apply the HDR offsets (around zero) to each test point
            intervals = np.column_stack([point + best_lo, point + best_hi])

    _result = ConformalDensityResult(
        intervals=intervals,
        point_estimate=point,
        coverage_target=alpha,
        n_calibration=n_cal,
        n_test=len(test_df),
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.conformal_causal.conformal_density_ite",
            params={
                "y": y,
                "treat": treat,
                "covariates": list(covariates),
                "alpha": alpha,
                "bandwidth": bandwidth,
                "seed": seed,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result
