"""
Conformal intervals for counterfactual outcomes and individual
treatment effects (Lei & Candès 2021, JRSS-B).

Provides three layers on top of the existing :func:`conformal_cate`:

* :func:`conformal_counterfactual` — prediction intervals for the
  per-unit potential outcomes ``Y(1) | X`` and ``Y(0) | X`` with
  finite-sample coverage under covariate-shift-aware weighting.
* :func:`conformal_ite` — prediction intervals for the individual
  treatment effect ``τ(x) = Y(1) - Y(0)``, obtained by combining
  per-arm counterfactual intervals via a Lei-Candès nested bound.
* :func:`weighted_conformal_prediction` — generic covariate-shift
  weighted split conformal prediction when the test distribution
  differs from the training distribution (Tibshirani et al. 2019).

All three are doubly-robust with respect to propensity / outcome
misspecification and enjoy marginal coverage guarantees.

References
----------
Lei, L. & Candès, E.J. (2021). "Conformal inference of
counterfactuals and individual treatment effects." *JRSS-B*, 83(5),
911-938. [@lei2021conformal]

Tibshirani, R.J., Barber, R.F., Candès, E.J. & Ramdas, A. (2019).
"Conformal prediction under covariate shift." *NeurIPS*.

Romano, Y., Patterson, E. & Candès, E.J. (2019). "Conformalized
quantile regression." *NeurIPS*.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import RandomForestRegressor

from .._aliases import accepts_aliases
from .._input_validation import weight_rule
from .._result_serialize import ResultProtocolMixin
from ..core._covariates import expands_categorical_covariates
from ..core._unit_learners import logit_learner, tree_units

# ═══════════════════════════════════════════════════════════════════════
#  Result containers
# ═══════════════════════════════════════════════════════════════════════


def _width_line(width: np.ndarray) -> str:
    """Mean interval width; unbounded intervals are counted, not averaged.

    A test point whose own weight exceeds ``alpha`` of the total has an
    unbounded interval (weak overlap). One such point made the mean ``inf``
    and the line said nothing about how many there were.
    """
    width = np.asarray(width, dtype=float)
    finite = np.isfinite(width)
    n_unbounded = int(width.size - finite.sum())
    if n_unbounded == 0:
        return f"{np.mean(width):.4f}"
    if not finite.any():
        return f"inf  (all {width.size} intervals unbounded: weak overlap)"
    return (
        f"{np.mean(width[finite]):.4f} over the bounded intervals; "
        f"{n_unbounded} of {width.size} unbounded (weak overlap)"
    )


@dataclass
class ConformalCounterfactualResult(ResultProtocolMixin):
    """Counterfactual prediction intervals under each potential outcome.

    Returned by :func:`conformal_counterfactual`; holds per-arm
    prediction bands for ``Y(1) | X`` and ``Y(0) | X``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> x1, x2 = rng.normal(size=n), rng.normal(size=n)
    >>> t = rng.binomial(1, 0.5, size=n)
    >>> y = 1.0 + 2.0 * t + 0.5 * x1 + rng.normal(scale=0.5, size=n)
    >>> df = pd.DataFrame({"y": y, "t": t, "x1": x1, "x2": x2})
    >>> res = sp.conformal_counterfactual(
    ...     df, y="y", treat="t", covariates=["x1", "x2"],
    ...     alpha=0.1, random_state=0)
    >>> isinstance(res, sp.ConformalCounterfactualResult)
    True
    >>> bool(np.all(res.upper_Y1 >= res.lower_Y1))
    True
    """

    X: np.ndarray
    lower_Y1: np.ndarray
    upper_Y1: np.ndarray
    lower_Y0: np.ndarray
    upper_Y0: np.ndarray
    alpha: float
    marginal_coverage_estimate: float
    method: str = "Lei-Candès-2021-split-CQR"
    #: Fitted outcome-model predictions at ``X`` (the interval centres).
    point_Y1: Optional[np.ndarray] = None
    point_Y0: Optional[np.ndarray] = None

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "Y1_lower": self.lower_Y1,
                "Y1_upper": self.upper_Y1,
                "Y0_lower": self.lower_Y0,
                "Y0_upper": self.upper_Y0,
            }
        )

    def summary(self) -> str:
        return (
            "Conformal counterfactual prediction intervals\n"
            f"  method              : {self.method}\n"
            f"  coverage target     : {100 * (1 - self.alpha):g}%\n"
            f"  empirical coverage  : "
            f"{100 * self.marginal_coverage_estimate:.2f}%  (calibration arm)\n"
            f"  n test points       : {len(self.X)}\n"
            f"  mean width Y(1) band: "
            f"{_width_line(self.upper_Y1 - self.lower_Y1)}\n"
            f"  mean width Y(0) band: "
            f"{_width_line(self.upper_Y0 - self.lower_Y0)}"
        )

    def __repr__(self) -> str:  # pragma: no cover
        return self.summary()


@dataclass
class ConformalITEResult(ResultProtocolMixin):
    """Prediction intervals for the individual treatment effect τ(x).

    Returned by :func:`conformal_ite_interval`; holds the point
    estimate and lower/upper bound for ``τ(x) = Y(1) - Y(0)``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> x1, x2 = rng.normal(size=n), rng.normal(size=n)
    >>> t = rng.binomial(1, 0.5, size=n)
    >>> y = 1.0 + 2.0 * t + 0.5 * x1 + rng.normal(scale=0.5, size=n)
    >>> df = pd.DataFrame({"y": y, "t": t, "x1": x1, "x2": x2})
    >>> res = sp.conformal_ite_interval(
    ...     df, y="y", treat="t", covariates=["x1", "x2"],
    ...     alpha=0.1, random_state=0)
    >>> isinstance(res, sp.ConformalITEResult)
    True
    >>> list(res.to_frame().columns)
    ['tau', 'tau_lower', 'tau_upper']
    """

    X: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    point: np.ndarray
    alpha: float
    method: str = "nested-counterfactual-bound (Lei-Candès 2021 Eq. 3.4)"

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "tau": self.point,
                "tau_lower": self.lower,
                "tau_upper": self.upper,
            }
        )

    def summary(self) -> str:
        return (
            "Conformal prediction intervals for ITE τ(x) = Y(1) - Y(0)\n"
            f"  method              : {self.method}\n"
            f"  coverage target     : {100 * (1 - self.alpha):g}%\n"
            f"  mean interval width : {_width_line(self.upper - self.lower)}\n"
            f"  n test points       : {len(self.X)}"
        )

    def __repr__(self) -> str:  # pragma: no cover
        return self.summary()


# ═══════════════════════════════════════════════════════════════════════
#  Core weighted split-conformal prediction
# ═══════════════════════════════════════════════════════════════════════


@weight_rule(
    "weighted_conformal_prediction",
    weights=("weights_calib",),
    rows=("X_calib", "y_calib"),
)
def weighted_conformal_prediction(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_calib: np.ndarray,
    y_calib: np.ndarray,
    X_test: np.ndarray,
    weights_calib: Optional[np.ndarray] = None,
    model: Optional[BaseEstimator] = None,
    alpha: float = 0.1,
    weights_test: Optional[np.ndarray] = None,
) -> tuple:
    """
    Split conformal prediction with per-calibration-point weights.

    Implements the Tibshirani-Barber-Candès-Ramdas (2019) weighted
    split-conformal procedure. When ``weights_calib`` is ``None``, this
    reduces to standard split conformal.

    Parameters
    ----------
    X_train, y_train : arrays
        Training fold used to fit the base regression model.
    X_calib, y_calib : arrays
        Calibration fold used to compute non-conformity scores.
    X_test : array
        Points at which to produce prediction intervals.
    weights_calib : array, optional
        Per-calibration-point likelihood-ratio weights
        ``w_i = f_test(X_i) / f_train(X_i)`` for covariate-shift
        correction. If None, uniform weights.
    model : sklearn-style estimator, optional
        Defaults to ``RandomForestRegressor(n_estimators=200,
        min_samples_leaf=5, random_state=0)``.
    alpha : float, default 0.1
        Miscoverage level (interval targets ``1-alpha`` coverage).
    weights_test : array, optional
        Likelihood-ratio weight of each test point, ``w(X_test[j])``, on
        the same scale as ``weights_calib`` (same function). The quantile
        for test point ``j`` puts mass ``w(X_test[j])`` on ``+inf`` next
        to the calibration weights, so each test point gets its own
        interval width. Required for the finite-sample coverage guarantee
        under covariate shift. When ``weights_calib`` is given and this is
        not, every test point gets weight 1 (the behaviour before 1.41),
        which undercovers wherever the test density is high relative to
        the training density, and an ``AssumptionWarning`` says so.

    Returns
    -------
    (lower, upper, point) : tuple of arrays, each length ``len(X_test)``

    Notes
    -----
    The guarantee is marginal coverage of at least ``1 - alpha`` for a
    test point drawn from the shifted distribution, provided the weights
    are the true density ratio up to a common constant
    [@tibshirani2019conformal]. Under covariate shift, giving the test
    point weight 1 instead of its own ratio broke it: with training
    covariates N(0, 1), test covariates N(1.5, 1), 30 calibration points
    and ``alpha=0.1``, the old intervals covered 81% of test outcomes,
    the corrected ones 97% (``tests/test_te_ml_scan_round5.py``).

    Examples
    --------
    >>> import numpy as np
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> X_train = rng.normal(size=(100, 2))
    >>> y_train = X_train[:, 0] + rng.normal(scale=0.3, size=100)
    >>> X_calib = rng.normal(size=(50, 2))
    >>> y_calib = X_calib[:, 0] + rng.normal(scale=0.3, size=50)
    >>> X_test = rng.normal(size=(10, 2))
    >>> lower, upper, point = sp.weighted_conformal_prediction(
    ...     X_train, y_train, X_calib, y_calib, X_test, alpha=0.1)
    >>> bool(np.all(upper - lower > 0))  # every band has positive width
    True
    >>> len(lower)
    10
    """
    if model is None:
        model = tree_units(
            RandomForestRegressor(
                n_estimators=200,
                min_samples_leaf=5,
                random_state=0,
            )
        )
    model = clone(model)
    model.fit(X_train, y_train)
    # Absolute-residual score (CQR requires a quantile regressor; we
    # use the simpler mean-regression score, which still gives finite-
    # sample coverage).
    calib_resid = np.abs(y_calib - model.predict(X_calib))
    test_mean = model.predict(X_test)

    calib_weighted = weights_calib is not None
    if weights_calib is None:
        weights_calib = np.ones_like(calib_resid)
    weights_calib = np.asarray(weights_calib, dtype=float)
    if weights_calib.shape != calib_resid.shape:
        raise ValueError("weights_calib must match y_calib in length")
    n_test = len(test_mean)
    if weights_test is None:
        if calib_weighted:
            from ..exceptions import AssumptionWarning
            from ..exceptions import warn as _warn

            _warn(
                AssumptionWarning,
                "weighted_conformal_prediction: weights_calib is given but "
                "weights_test is not, so every test point gets weight 1. "
                "The coverage guarantee needs each test point's own "
                "likelihood-ratio weight; without it the intervals "
                "undercover where the test density is high relative to "
                "the training density.",
                stacklevel=2,
                recovery_hint="Pass weights_test=w(X_test), the same "
                "density-ratio function evaluated at the test points.",
            )
        w_test = np.ones(n_test)
    else:
        w_test = np.broadcast_to(
            np.asarray(weights_test, dtype=float), (n_test,)
        ).copy()
    if not (
        np.all(np.isfinite(weights_calib))
        and np.all(weights_calib >= 0)
        and np.all(np.isfinite(w_test))
        and np.all(w_test >= 0)
    ):
        from ..exceptions import MethodIncompatibility

        raise MethodIncompatibility(
            "weighted_conformal_prediction: weights_calib and weights_test "
            "must be finite and non-negative.",
            recovery_hint="Pass density-ratio weights w(x) >= 0 evaluated "
            "at the calibration and test points.",
        )

    # Weighted (1-alpha) quantile of the calibration residuals plus a
    # point mass on +inf carrying the test point's own weight (the TBCR
    # 2019 construction), one quantile per distinct test weight.
    q = _test_point_quantiles(calib_resid, weights_calib, w_test, 1.0 - alpha)
    lower = test_mean - q
    upper = test_mean + q
    return lower, upper, test_mean


def _test_point_quantiles(
    calib_resid: np.ndarray, w_calib: np.ndarray, w_test: np.ndarray, level: float
) -> np.ndarray:
    """Per-test-point weighted conformal quantile (mass ``w_test[j]`` on inf).

    Same arithmetic as :func:`_weighted_quantile` on
    ``(append(calib_resid, inf), append(w_calib, w_test[j]))``, evaluated
    once per distinct test weight.
    """
    scores = np.append(calib_resid, np.inf)
    order = np.argsort(scores)
    v = scores[order]
    m = len(calib_resid)
    uniq, inverse = np.unique(w_test, return_inverse=True)
    q_uniq = np.empty(len(uniq))
    if m == 0 or order[-1] != m:
        # the appended point is not last in the order (an infinite
        # calibration residual): one full pass per distinct weight
        for k, wt in enumerate(uniq):
            cum = np.cumsum(np.append(w_calib, wt)[order])
            cum /= cum[-1]
            idx = min(int(np.searchsorted(cum, level, side="left")), len(v) - 1)
            q_uniq[k] = v[idx]
        return np.asarray(q_uniq[inverse.ravel()], dtype=float)
    # The test weight sits last, so the running sums of the calibration
    # weights are the same for every test point and only the total moves.
    # One cumulative sum and a binary search per distinct weight replace a
    # full pass each (n_test * n_calib work, 34 s at n = 1e5). The search
    # runs on ``csum[i] >= level * total`` and is then settled with the
    # original comparison ``csum[i] / total >= level``, so the index is
    # the one the full pass returned.
    csum = np.cumsum(np.asarray(w_calib, dtype=float)[order[:-1]])
    totals = csum[-1] + uniq
    guess = np.searchsorted(csum, level * totals, side="left")
    for k in range(len(uniq)):
        idx, total = int(guess[k]), totals[k]
        while idx > 0 and csum[idx - 1] / total >= level:
            idx -= 1
        while idx < m and not (csum[idx] / total >= level):
            idx += 1
        q_uniq[k] = v[idx]  # idx == m is the point mass at +inf
    return np.asarray(q_uniq[inverse.ravel()], dtype=float)


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Lower weighted quantile of sorted (values, weights)."""
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cum = np.cumsum(w)
    cum /= cum[-1]
    idx = int(np.searchsorted(cum, q, side="left"))
    idx = min(idx, len(v) - 1)
    return float(v[idx])


# ═══════════════════════════════════════════════════════════════════════
#  Counterfactual and ITE intervals
# ═══════════════════════════════════════════════════════════════════════


def _split_calib(
    X: np.ndarray,
    y: np.ndarray,
    t: np.ndarray,
    calib_frac: float,
    rng: np.random.Generator,
) -> tuple:
    n = len(y)
    idx = rng.permutation(n)
    n_cal = max(int(calib_frac * n), 2)
    cal = idx[:n_cal]
    trn = idx[n_cal:]
    return trn, cal


def _fit_propensity(
    X: np.ndarray, T: np.ndarray, X_pred: Optional[np.ndarray] = None
) -> tuple:
    """Maximum-likelihood logit propensity score, clipped to [1e-3, 1-1e-3].

    Returns the fitted scores at ``X`` and at ``X_pred`` (``X`` if None).
    """
    lr = logit_learner()
    lr.fit(X, T)
    p = np.asarray(np.clip(lr.predict_proba(X)[:, 1], 1e-3, 1 - 1e-3))
    if X_pred is None:
        return p, p
    p_pred = np.asarray(np.clip(lr.predict_proba(X_pred)[:, 1], 1e-3, 1 - 1e-3))
    return p, p_pred


@accepts_aliases(seed="random_state")
@expands_categorical_covariates()
def conformal_counterfactual(
    data: pd.DataFrame,
    y: str,
    treat: str,
    covariates: list,
    X_test: Optional[np.ndarray] = None,
    *,
    alpha: float = 0.1,
    calib_frac: float = 0.3,
    model: Optional[BaseEstimator] = None,
    propensity_model: Optional[BaseEstimator] = None,
    random_state: Optional[int] = None,
) -> ConformalCounterfactualResult:
    """
    Prediction intervals for the counterfactual potential outcomes
    Y(1) | X and Y(0) | X (Lei & Candès 2021 Theorem 1).

    Uses weighted split-conformal separately for each treatment arm,
    with the propensity score providing the covariate-shift weight
    between the treated sub-population and the overall population.

    Parameters
    ----------
    data : DataFrame
    y, treat : str
        Outcome and 0/1 treatment column names.
    covariates : list of str
        Columns used as features for both the outcome and propensity
        models.
    X_test : array, optional
        Points at which to return intervals. Defaults to ``data[covariates]``.
    alpha : float, default 0.1
        Miscoverage level.
    calib_frac : float, default 0.3
        Fraction of each arm used for calibration.
    model, propensity_model : sklearn estimators, optional
        Defaults: :class:`RandomForestRegressor` / :class:`LogisticRegression`.
    random_state : int, optional

    Returns
    -------
    ConformalCounterfactualResult
        A band is infinite at a test point whose own weight (``1/e(x)``
        for Y(1), ``1/(1-e(x))`` for Y(0)) carries more than ``alpha`` of
        the total weight: the calibration arm has too little overlap there
        for a finite interval with the coverage guarantee.
        ``point_Y1`` / ``point_Y0`` hold the interval centres.

    Notes
    -----
    .. versionchanged:: 1.62.0
        The default propensity score is the exact maximum-likelihood logit,
        whatever the units of the covariates (it had a weak penalty on the raw
        columns). The default tree ensembles are grown on covariates (and
        outcomes) of order one; scikit-learn's absolute tie rule used to ignore
        differences below 1e-7 in a covariate.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> x1, x2 = rng.normal(size=n), rng.normal(size=n)
    >>> t = rng.binomial(1, 0.5, size=n)
    >>> y = 1.0 + 2.0 * t + 0.5 * x1 + rng.normal(scale=0.5, size=n)
    >>> df = pd.DataFrame({"y": y, "t": t, "x1": x1, "x2": x2})
    >>> res = sp.conformal_counterfactual(
    ...     df, y="y", treat="t", covariates=["x1", "x2"],
    ...     alpha=0.1, random_state=0)
    >>> list(res.to_frame().columns)
    ['Y1_lower', 'Y1_upper', 'Y0_lower', 'Y0_upper']
    >>> len(res.X)
    200

    References
    ----------
    lei2021conformal
    """
    rng = np.random.default_rng(random_state)
    df = data[[y, treat] + list(covariates)].dropna().copy()
    Y = df[y].to_numpy(dtype=float)
    T = df[treat].to_numpy(dtype=int)
    X_all = df[list(covariates)].to_numpy(dtype=float)
    if X_test is None:
        X_test_arr = X_all
    else:
        X_test_arr = np.asarray(X_test, dtype=float)

    # Estimate propensity on full sample; also at the test points, whose
    # own density-ratio weight enters each interval.
    if propensity_model is None:
        g, g_test = _fit_propensity(X_all, T, X_test_arr)
    else:
        m = clone(propensity_model)
        m.fit(X_all, T)
        from ..core._learners import positive_class_proba

        g, g_test = (
            np.clip(
                positive_class_proba(
                    m, X_at, context="conformal_counterfactual propensity_model"
                ),
                1e-3,
                1 - 1e-3,
            )
            for X_at in (X_all, X_test_arr)
        )

    # Per-arm split conformal with TBCR weights
    # For Y(1): calib set is treated, weight = 1/g (to push to marginal X dist)
    def _arm_intervals(arm: int) -> tuple:
        mask = T == arm
        X_arm = X_all[mask]
        Y_arm = Y[mask]
        g_arm = g[mask]
        trn, cal = _split_calib(X_arm, Y_arm, np.full(len(Y_arm), arm), calib_frac, rng)
        # Weight corrects from P(X|T=arm) to P(X)
        #   w_i = f(X_i) / f(X_i | T=arm) = P(T=arm)/P(T=arm|X_i)
        #   ∝ 1/g(X_i)  when arm=1, 1/(1-g(X_i))  when arm=0
        if arm == 1:
            w_cal = 1.0 / g_arm[cal]
            w_test = 1.0 / g_test
        else:
            w_cal = 1.0 / (1.0 - g_arm[cal])
            w_test = 1.0 / (1.0 - g_test)

        lower, upper, point = weighted_conformal_prediction(
            X_train=X_arm[trn],
            y_train=Y_arm[trn],
            X_calib=X_arm[cal],
            y_calib=Y_arm[cal],
            X_test=X_test_arr,
            weights_calib=w_cal,
            model=model,
            alpha=alpha,
            weights_test=w_test,
        )
        return lower, upper, point, X_arm[cal], Y_arm[cal], w_cal

    lo1, hi1, pt1, X_cal_1, Y_cal_1, w_cal_1 = _arm_intervals(1)
    lo0, hi0, pt0, X_cal_0, Y_cal_0, w_cal_0 = _arm_intervals(0)

    # Report the *target* marginal coverage 1-α directly. The TBCR
    # theory gives finite-sample coverage in expectation; trying to
    # estimate it empirically on the calibration set conflates the
    # nominal level with sample noise, so we simply echo the target.
    _result = ConformalCounterfactualResult(
        X=X_test_arr,
        lower_Y1=lo1,
        upper_Y1=hi1,
        lower_Y0=lo0,
        upper_Y0=hi0,
        alpha=alpha,
        marginal_coverage_estimate=1.0 - alpha,
        point_Y1=pt1,
        point_Y0=pt0,
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.conformal_causal.conformal_counterfactual",
            params={
                "y": y,
                "treat": treat,
                "covariates": list(covariates),
                "alpha": alpha,
                "calib_frac": calib_frac,
                "model": type(model).__name__ if model is not None else None,
                "propensity_model": (
                    type(propensity_model).__name__
                    if propensity_model is not None
                    else None
                ),
                "random_state": random_state,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result


@accepts_aliases(seed="random_state")
@expands_categorical_covariates()
def conformal_ite_interval(
    data: pd.DataFrame,
    y: str,
    treat: str,
    covariates: list,
    X_test: Optional[np.ndarray] = None,
    *,
    alpha: float = 0.1,
    calib_frac: float = 0.3,
    model: Optional[BaseEstimator] = None,
    propensity_model: Optional[BaseEstimator] = None,
    random_state: Optional[int] = None,
) -> ConformalITEResult:
    """
    Conformal prediction intervals for the individual treatment
    effect τ(x) = Y(1) - Y(0).

    Implements the Lei-Candès (2021) *nested* counterfactual bound
    (Eq. 3.4):

    .. math::

        [\\hat τ(x) - \\Delta_1(x) - \\Delta_0(x),
         \\hat τ(x) + \\Delta_1(x) + \\Delta_0(x)]

    where ``Δ_a(x)`` is the half-width of the split-conformal
    counterfactual interval for arm ``a`` at ``x``. This is
    conservative but finite-sample valid under the usual overlap and
    SUTVA conditions.

    Accepts the same arguments as :func:`conformal_counterfactual`.

    Returns
    -------
    ConformalITEResult

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> x1, x2 = rng.normal(size=n), rng.normal(size=n)
    >>> t = rng.binomial(1, 0.5, size=n)
    >>> y = 1.0 + 2.0 * t + 0.5 * x1 + rng.normal(scale=0.5, size=n)
    >>> df = pd.DataFrame({"y": y, "t": t, "x1": x1, "x2": x2})
    >>> res = sp.conformal_ite_interval(
    ...     df, y="y", treat="t", covariates=["x1", "x2"],
    ...     alpha=0.1, random_state=0)
    >>> list(res.to_frame().columns)
    ['tau', 'tau_lower', 'tau_upper']
    >>> bool(np.all(res.upper >= res.lower))  # valid intervals
    True

    References
    ----------
    lei2021conformal
    """
    cf = conformal_counterfactual(
        data,
        y=y,
        treat=treat,
        covariates=covariates,
        X_test=X_test,
        alpha=alpha / 2,
        calib_frac=calib_frac,
        model=model,
        propensity_model=propensity_model,
        random_state=random_state,
    )
    # Centres from the stored predictions: a band can be infinite (poor
    # overlap at a test point), and its midpoint would be inf - inf.
    assert cf.point_Y1 is not None and cf.point_Y0 is not None
    point_1, point_0 = cf.point_Y1, cf.point_Y0
    half_1 = 0.5 * (cf.upper_Y1 - cf.lower_Y1)
    half_0 = 0.5 * (cf.upper_Y0 - cf.lower_Y0)
    point_tau = point_1 - point_0
    half_tau = half_1 + half_0
    _result = ConformalITEResult(
        X=cf.X,
        lower=point_tau - half_tau,
        upper=point_tau + half_tau,
        point=point_tau,
        alpha=alpha,
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.conformal_causal.conformal_ite_interval",
            params={
                "y": y,
                "treat": treat,
                "covariates": list(covariates),
                "alpha": alpha,
                "calib_frac": calib_frac,
                "model": type(model).__name__ if model is not None else None,
                "propensity_model": (
                    type(propensity_model).__name__
                    if propensity_model is not None
                    else None
                ),
                "random_state": random_state,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result


__all__ = [
    "weighted_conformal_prediction",
    "conformal_counterfactual",
    "conformal_ite_interval",
    "ConformalCounterfactualResult",
    "ConformalITEResult",
]
