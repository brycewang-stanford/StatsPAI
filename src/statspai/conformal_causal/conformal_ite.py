"""
Conformal prediction intervals for individual treatment effects.

Uses a split-conformal approach:
1. Split data into training and calibration sets.
2. Fit outcome models mu_0, mu_1 on training set.
3. Compute conformity scores on calibration set.
4. Construct prediction intervals using quantiles of scores.

The ITE interval for a new unit x is:
    [mu_1(x) - mu_0(x) - q_{1-alpha}, mu_1(x) - mu_0(x) + q_{1-alpha}]

where q is the (1-alpha) quantile of calibration residuals adjusted
for the counterfactual nature of the problem.

This implementation follows the "inexact nested" approach from
Lei & Candes (2021) adapted for the split-conformal setting.

References
----------
Lei, L. & Candes, E. J. (2021).
"Conformal Inference of Counterfactuals and Individual Treatment Effects."
JRSS-B, 83(5), 911-938. [@lei2021conformal]
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import GradientBoostingRegressor

from .._aliases import accepts_aliases
from .._deferred import stats as sp_stats
from .._frame_input import accepts_frames
from .._input_validation import check_columns
from ..core._covariates import expands_categorical_covariates as _expands_categorical
from ..core._unit_learners import tree_units
from ..core.results import CausalResult


def _split_conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """The ``ceil((n + 1)(1 - alpha))``-th smallest score (split conformal).

    When that rank exceeds ``n`` the largest score is returned (the finite
    band of ``cfcausal``'s ``useInf = FALSE``), and with no scores ``inf``.
    Before 1.43 this was ``np.quantile`` at level ``rank / n``, which
    interpolates linearly between the rank-th and the next order statistic,
    so the bands were wider than the conformal quantile whenever the rank
    was below ``n``.
    """
    s = np.sort(np.asarray(scores, dtype=float))
    n_s = len(s)
    if n_s == 0:
        return float(np.inf)
    rank = int(np.ceil((1 - alpha) * (n_s + 1)))
    return float(s[min(rank, n_s) - 1])


# ======================================================================
# Public API
# ======================================================================


@accepts_aliases(seed="random_state")
@_expands_categorical("covariates")
def conformal_cate(
    data: pd.DataFrame,
    y: str,
    treat: str,
    covariates: List[str],
    model: Optional[BaseEstimator] = None,
    alpha: float = 0.05,
    calib_fraction: float = 0.25,
    random_state: int = 42,
) -> CausalResult:
    """
    Compute conformal prediction intervals for CATE.

    Parameters
    ----------
    data : pd.DataFrame
        Input data.
    y : str
        Outcome variable.
    treat : str
        Binary treatment variable (0/1).
    covariates : list of str
        Covariate names.
    model : sklearn estimator, optional
        Outcome model for mu_d(X). If None, uses GBM.
    alpha : float, default 0.05
        Miscoverage level. Intervals have (1-alpha) coverage.
    calib_fraction : float, default 0.25
        Fraction of data used for calibration.
    random_state : int, default 42

    Returns
    -------
    CausalResult
        ``estimate`` / ``se`` are the average treatment effect and its
        standard error from the cross-fitted AIPW score (``model`` for the
        outcome in each arm, a gradient-boosting propensity, 5 folds), as in
        :func:`sp.metalearner`. The mean of the split-sample CATE
        predictions is ``model_info['cate_mean']`` and has no standard
        error. Includes CATE point estimates and prediction intervals.
        model_info contains:
        - 'cate': point estimates
        - 'cate_lower': lower bounds of prediction intervals
        - 'cate_upper': upper bounds of prediction intervals
        - 'interval_width': average width of prediction intervals

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> x1 = rng.normal(0, 1, n)
    >>> x2 = rng.normal(0, 1, n)
    >>> treat = rng.binomial(1, 0.5, n)
    >>> y = (1.0 + 0.5 * x1 + treat * (1.0 + 0.5 * x2)
    ...      + rng.normal(0, 0.5, n))
    >>> df = pd.DataFrame({"outcome": y, "treatment": treat,
    ...                    "x1": x1, "x2": x2})
    >>> result = sp.conformal_cate(df, y="outcome", treat="treatment",
    ...                            covariates=["x1", "x2"], random_state=0)
    >>> cate_lower = result.model_info["cate_lower"]
    >>> cate_upper = result.model_info["cate_upper"]
    >>> len(cate_lower) == n
    True
    >>> bool(np.all(cate_upper >= cate_lower))
    True
    """
    est = ConformalCATE(
        data=data,
        y=y,
        treat=treat,
        covariates=covariates,
        model=model,
        alpha=alpha,
        calib_fraction=calib_fraction,
        random_state=random_state,
    )
    _result = est.fit()
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.conformal_cate",
            params={
                "y": y,
                "treat": treat,
                "covariates": list(covariates),
                "model": type(model).__name__ if model is not None else None,
                "alpha": alpha,
                "calib_fraction": calib_fraction,
                "random_state": random_state,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result


# ======================================================================
# ConformalCATE class
# ======================================================================


class ConformalCATE:
    """
    Conformal prediction intervals for individual treatment effects.

    Parameters
    ----------
    data : pd.DataFrame
    y : str
    treat : str
    covariates : list of str
    model : sklearn estimator, optional
    alpha : float
    calib_fraction : float
    random_state : int

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> from sklearn.linear_model import LinearRegression
    >>> from statspai.conformal_causal.conformal_ite import ConformalCATE
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> x1 = rng.normal(0, 1, n)
    >>> x2 = rng.normal(0, 1, n)
    >>> treat = rng.binomial(1, 0.5, n)
    >>> y = (1.0 + 0.5 * x1 + treat * (1.0 + 0.5 * x2)
    ...      + rng.normal(0, 0.5, n))
    >>> df = pd.DataFrame({"outcome": y, "treatment": treat,
    ...                    "x1": x1, "x2": x2})
    >>> est = ConformalCATE(df, y="outcome", treat="treatment",
    ...                     covariates=["x1", "x2"],
    ...                     model=LinearRegression(), random_state=0)
    >>> res = est.fit()
    >>> lo = res.model_info["cate_lower"]
    >>> hi = res.model_info["cate_upper"]
    >>> len(lo) == n
    True
    >>> bool(np.all(hi >= lo))
    True
    """

    def __init__(
        self,
        data: pd.DataFrame,
        y: str,
        treat: str,
        covariates: List[str],
        model: Optional[BaseEstimator] = None,
        alpha: float = 0.05,
        calib_fraction: float = 0.25,
        random_state: int = 42,
    ):
        self.data = data
        self.y = y
        self.treat = treat
        self.covariates = covariates
        self.model = (
            model
            if model is not None
            else tree_units(
                GradientBoostingRegressor(
                    n_estimators=200,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.8,
                    random_state=random_state,
                )
            )
        )
        self.alpha = alpha
        self.calib_fraction = calib_fraction
        self.random_state = random_state

    def fit(self) -> CausalResult:
        """Compute conformal CATE intervals."""
        # Prepare data
        cols = [self.y, self.treat] + self.covariates
        check_columns(
            self.data,
            {"y": self.y, "treat": self.treat, "covariates": list(self.covariates)},
            function="sp.conformal_cate",
        )

        clean = self.data[cols].dropna()
        Y = clean[self.y].values.astype(np.float64)
        D = clean[self.treat].values.astype(np.float64)
        X = clean[self.covariates].values.astype(np.float64)
        n = len(Y)

        unique_d = np.unique(D)
        if not (len(unique_d) == 2 and set(unique_d.astype(int)) == {0, 1}):
            raise ValueError(
                "ConformalCATE.fit(): "
                f"Treatment must be binary (0/1); got values {sorted(unique_d)}."
            )

        rng = np.random.RandomState(self.random_state)

        # Split into train and calibration
        n_calib = max(int(n * self.calib_fraction), 10)
        indices = rng.permutation(n)
        calib_idx = indices[:n_calib]
        train_idx = indices[n_calib:]

        X_tr, Y_tr, D_tr = X[train_idx], Y[train_idx], D[train_idx]
        X_cal, Y_cal, D_cal = X[calib_idx], Y[calib_idx], D[calib_idx]

        # Fit outcome models on training set
        mask1_tr = D_tr == 1
        mask0_tr = D_tr == 0

        mu1 = clone(self.model)
        mu0 = clone(self.model)
        mu1.fit(X_tr[mask1_tr], Y_tr[mask1_tr])
        mu0.fit(X_tr[mask0_tr], Y_tr[mask0_tr])

        # Calibration: compute conformity scores
        # For treated calibration units: |Y_i - mu_1(X_i)| (observed arm)
        # For control calibration units: |Y_i - mu_0(X_i)| (observed arm)
        mask1_cal = D_cal == 1
        mask0_cal = D_cal == 0

        scores_1 = np.abs(Y_cal[mask1_cal] - mu1.predict(X_cal[mask1_cal]))
        scores_0 = np.abs(Y_cal[mask0_cal] - mu0.predict(X_cal[mask0_cal]))

        # Quantile for prediction intervals
        # For ITE interval, we need to account for uncertainty in both arms
        # Use the max of the two arm quantiles (conservative)
        q1 = _split_conformal_quantile(scores_1, self.alpha / 2)
        q0 = _split_conformal_quantile(scores_0, self.alpha / 2)

        # Predict on full dataset
        mu1_all = mu1.predict(X)
        mu0_all = mu0.predict(X)

        cate = mu1_all - mu0_all
        cate_lower = cate - (q1 + q0)
        cate_upper = cate + (q1 + q0)

        interval_width = float(np.mean(cate_upper - cate_lower))

        # ATE and its standard error from the cross-fitted AIPW score, the
        # convention sp.metalearner has used since 1.11.4. The intervals
        # above are about individual effects; the average needs a sampling
        # SE. Before the Oct 2026 scan ``estimate`` was mean(cate) and
        # ``se`` a bootstrap of the fitted CATEs, which treats the fitted
        # effect function as data: with a flat fit the SE was near zero
        # whatever the sampling error of the average.
        from ..metalearners.metalearners import (
            _cross_fit_aipw_phi,
            _default_propensity_model,
        )

        phi, aipw_diag = _cross_fit_aipw_phi(
            X,
            Y,
            D,
            self.model,
            _default_propensity_model(),
            n_folds=5,
            seed=self.random_state,
        )
        ate = float(np.mean(phi))
        se = float(np.std(phi, ddof=1) / np.sqrt(n))

        if se > 0:
            z_stat = ate / se
            pvalue = float(2 * sp_stats.norm.sf(abs(z_stat)))
        else:
            pvalue = 0.0

        z_crit = sp_stats.norm.ppf(1 - self.alpha / 2)
        ci = (ate - z_crit * se, ate + z_crit * se)

        model_info = {
            "cate": cate,
            "cate_lower": cate_lower,
            "cate_upper": cate_upper,
            "interval_width": interval_width,
            "q_treated": q1,
            "q_control": q0,
            "calib_fraction": self.calib_fraction,
            "n_calib": n_calib,
            "n_train": len(train_idx),
            "coverage_level": 1 - self.alpha,
            "cate_mean": float(np.mean(cate)),
            "ate_method": "aipw_dr_pseudo_outcome",
            "se_method": "aipw_influence_function",
            "se_refers_to": "estimate (AIPW average), not cate_mean",
            "aipw_diagnostics": {
                "n_clipped_below": aipw_diag["n_clipped_below"],
                "n_clipped_above": aipw_diag["n_clipped_above"],
                "clip": aipw_diag["clip"],
            },
            "cate_std": float(np.std(cate)),
            "n_treated": int(np.sum(D == 1)),
            "n_control": int(np.sum(D == 0)),
        }

        self._mu1 = mu1
        self._mu0 = mu0
        self._q1 = q1
        self._q0 = q0

        return CausalResult(
            method="Conformal Causal Inference (Lei & Candes 2021)",
            estimand="ATE",
            estimate=ate,
            se=se,
            pvalue=pvalue,
            ci=ci,
            alpha=self.alpha,
            n_obs=n,
            detail=None,
            model_info=model_info,
            _citation_key="conformal_cate",
        )

    @accepts_frames
    def predict(self, X_new: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Predict CATE with conformal intervals for new data.

        Returns
        -------
        dict with 'cate', 'lower', 'upper'
        """
        if not hasattr(self, "_mu1"):
            raise ValueError("Model must be fitted first.")

        X_new = np.asarray(X_new, dtype=np.float64)
        cate = self._mu1.predict(X_new) - self._mu0.predict(X_new)
        lower = cate - (self._q1 + self._q0)
        upper = cate + (self._q1 + self._q0)

        return {"cate": cate, "lower": lower, "upper": upper}


# ======================================================================
# Citation
# ======================================================================

CausalResult._CITATIONS["conformal_cate"] = (
    "@article{lei2021conformal,\n"
    "  title={Conformal Inference of Counterfactuals and Individual "
    "Treatment Effects},\n"
    "  author={Lei, Lihua and Cand{\\`e}s, Emmanuel J},\n"
    "  journal={Journal of the Royal Statistical Society: "
    "Series B (Statistical Methodology)},\n"
    "  volume={83},\n"
    "  number={5},\n"
    "  pages={911--938},\n"
    "  year={2021},\n"
    "  publisher={Wiley}\n"
    "}"
)
