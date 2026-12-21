"""
Band around cross-fitted AIPW scores.

The half-width is the calibration quantile of the distance between a unit's
AIPW score and the mean score. This is not the method of Barnatchez, Josey,
Nethery and Parmigiani (2026), who build intervals for a counterfactual
outcome when some confounders are missing in the target population, and the
band has no coverage guarantee for the individual effect.
[@barnatchez2026debiased]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

from .._result_serialize import ResultProtocolMixin
from ..core._covariates import expands_categorical_covariates


@dataclass
class DebiasedConformalResult(ResultProtocolMixin):
    """Band around cross-fitted AIPW scores.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> x1 = rng.normal(size=n)
    >>> x2 = rng.normal(size=n)
    >>> d = rng.binomial(1, 1 / (1 + np.exp(-0.5 * x1)))
    >>> y = 1.0 + 0.8 * x1 + 0.5 * x2 + 1.5 * d + rng.normal(0, 0.5, n)
    >>> df = pd.DataFrame({"y": y, "d": d, "x1": x1, "x2": x2})
    >>> res = sp.conformal_debiased_ml(
    ...     df, y="y", treat="d", covariates=["x1", "x2"], seed=1)
    >>> res.n_test
    200
    >>> bool(res.point_estimate.shape == (200,))
    True
    """

    intervals: np.ndarray
    point_estimate: np.ndarray
    coverage_target: float
    n_calibration: int
    n_test: int

    def summary(self) -> str:
        widths = self.intervals[:, 1] - self.intervals[:, 0]
        return (
            "Debiased ML Conformal Counterfactual\n"
            "=" * 42 + "\n"
            f"  Target coverage : {1 - self.coverage_target:.2f}\n"
            f"  N cal / N test  : {self.n_calibration} / {self.n_test}\n"
            f"  Mean ITE est    : {self.point_estimate.mean():+.4f}\n"
            f"  Mean width      : {widths.mean():.4f}\n"
        )


@expands_categorical_covariates()
def conformal_debiased_ml(
    data: pd.DataFrame,
    y: str,
    treat: str,
    covariates: List[str],
    test_data: Optional[pd.DataFrame] = None,
    alpha: float = 0.1,
    n_folds: int = 5,
    seed: int = 0,
) -> DebiasedConformalResult:
    """
    Band for the individual effect from cross-fitted AIPW scores.

    Parameters
    ----------
    data : pd.DataFrame
    y, treat : str
    covariates : list of str
    test_data : pd.DataFrame, optional
        New rows, centred on the difference of two linear regressions. By
        default each training row is centred on its own AIPW score.
    alpha : float, default 0.1
        The half-width is the ``1 - alpha`` quantile of the distance between
        a score and the mean score. See Notes: this is not the coverage.
    n_folds : int, default 5
        Cross-fitting folds (debiased step).
    seed : int

    Returns
    -------
    DebiasedConformalResult

    Notes
    -----
    The band has no coverage guarantee for ``Y(1) - Y(0)``. The distance of a
    score from the mean score contains the spread of the effect over the
    covariates and the noise of inverse weighting, and it is not the error of
    the centre. Double robustness holds for the mean of the scores, the
    average effect, and does not carry over to the band. With correct linear
    models, independent unit errors and a randomised treatment, a nominal 90%
    band covers 98% of new effects when half are treated and 84% when 95% are.
    Use :func:`conformal_ite_interval` for an interval with a guarantee, and
    ``sp.aipw`` or ``sp.dml`` for the average effect.

    .. versionchanged:: 1.62.0
        The propensity score is a maximum-likelihood logit. It was
        scikit-learn's penalised logit (``C = 1``) on the raw covariates, so it
        changed with their units.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 200
    >>> x1 = rng.normal(size=n)
    >>> x2 = rng.normal(size=n)
    >>> ps = 1 / (1 + np.exp(-0.5 * x1))
    >>> d = rng.binomial(1, ps)
    >>> y = 1.0 + 0.8 * x1 + 0.5 * x2 + 1.5 * d + rng.normal(0, 0.5, n)
    >>> df = pd.DataFrame({"y": y, "d": d, "x1": x1, "x2": x2})
    >>> res = sp.conformal_debiased_ml(
    ...     df, y="y", treat="d", covariates=["x1", "x2"],
    ...     alpha=0.1, n_folds=5, seed=1)
    >>> isinstance(res, sp.DebiasedConformalResult)
    True
    >>> res.intervals.shape
    (200, 2)
    >>> widths = res.intervals[:, 1] - res.intervals[:, 0]
    >>> bool((widths > 0).all())
    True
    >>> print(res.summary())  # doctest: +SKIP
    """
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import KFold

    from ..core._unit_learners import logit_learner

    df = data[[y, treat] + list(covariates)].dropna().reset_index(drop=True)
    if df[treat].nunique() != 2:
        raise ValueError("Debiased conformal requires binary treatment.")
    Y = df[y].to_numpy(float)
    D = df[treat].to_numpy(int)
    X = df[covariates].to_numpy(float)
    n = len(df)
    rng = np.random.default_rng(seed)

    # Cross-fitted nuisances mu1, mu0, ps
    mu1 = np.zeros(n)
    mu0 = np.zeros(n)
    ps = np.full(n, 0.5)
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for tr, te in kf.split(X):
        # Outcomes
        m1 = LinearRegression().fit(X[tr][D[tr] == 1], Y[tr][D[tr] == 1])
        m0 = LinearRegression().fit(X[tr][D[tr] == 0], Y[tr][D[tr] == 0])
        mu1[te] = m1.predict(X[te])
        mu0[te] = m0.predict(X[te])
        # Propensity
        try:
            lr = logit_learner().fit(X[tr], D[tr])
            ps[te] = np.clip(lr.predict_proba(X[te])[:, 1], 0.02, 0.98)
        except Exception as exc:
            from ..core._fallback import warn_fallback

            warn_fallback(
                "conformal_debiased_ml propensity model in a cross-fitting fold",
                exc,
                "using the training-fold treated share as a constant "
                "propensity, which drops the confounding adjustment for that "
                "fold",
            )
            ps[te] = float(D[tr].mean())

    # AIPW score per unit (debiased ITE estimate)
    ite_db = mu1 - mu0 + D * (Y - mu1) / ps - (1 - D) * (Y - mu0) / (1 - ps)

    # Conformalize residuals of the AIPW score relative to its mean
    # within calibration fold (50/50 split).
    perm = rng.permutation(n)
    cal = perm[n // 2 :]
    score_cal = ite_db[cal]
    abs_resid = np.abs(score_cal - score_cal.mean())
    if len(abs_resid) < 5:
        q = float(np.std(abs_resid)) if len(abs_resid) else 1.0
    else:
        idx = min(int(np.ceil((len(abs_resid) + 1) * (1 - alpha))), len(abs_resid)) - 1
        q = float(np.sort(abs_resid)[idx])

    if test_data is not None:
        test_df = test_data[list(covariates)].dropna().reset_index(drop=True)
        Xt = test_df.to_numpy(float)
        # Refit on full data for prediction
        m1_full = LinearRegression().fit(X[D == 1], Y[D == 1])
        m0_full = LinearRegression().fit(X[D == 0], Y[D == 0])
        ite_test = m1_full.predict(Xt) - m0_full.predict(Xt)
    else:
        ite_test = ite_db

    intervals = np.column_stack([ite_test - q, ite_test + q])

    _result = DebiasedConformalResult(
        intervals=intervals,
        point_estimate=ite_test,
        coverage_target=alpha,
        n_calibration=len(cal),
        n_test=len(intervals),
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.conformal_causal.conformal_debiased_ml",
            params={
                "y": y,
                "treat": treat,
                "covariates": list(covariates),
                "alpha": alpha,
                "n_folds": n_folds,
                "seed": seed,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result
