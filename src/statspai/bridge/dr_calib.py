"""
Bridge: Doubly Robust via Calibration (van der Laan, Luedtke & Carone 2024,
arXiv 2411.02771).

AIPW is consistent when either the outcome regression or the propensity
score is right, but its normal limit usually needs both to converge fast
enough. van der Laan et al. show that calibrating the cross-fitted
nuisances by isotonic regression keeps the normal limit when only one of
them does.

This bridge compares plain AIPW (path A) with AIPW after an isotonic step
(path B). It is a diagnostic in that spirit, not their calibrated DML
estimator: the nuisances are linear and logistic fits without
cross-fitting, the outcome fits are calibrated within their own arm only,
and the standard errors come from a row bootstrap.
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from ..core._bootstrap import bootstrap_se as _bootstrap_se
from .core import (
    BridgeResult,
    _agreement_test,
    _bootstrap_paths,
    _dr_combine,
    _register,
)


def _isotonic_calibrate(scores: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Pool-Adjacent-Violators isotonic regression — calibration."""
    from sklearn.isotonic import IsotonicRegression

    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(scores, target)
    return np.asarray(iso.predict(scores), dtype=float)


@_register("dr_calib")
def dr_calib_bridge(
    data: pd.DataFrame,
    y: str,
    treat: str,
    covariates: List[str],
    alpha: float = 0.05,
    n_boot: int = 200,
    seed: int = 0,
) -> BridgeResult:
    """
    Compare vanilla AIPW (path A) against calibrated AIPW (path B).
    Both target the ATE; agreement implies miscalibration is not biting.
    """
    df = data[[y, treat] + list(covariates)].dropna().reset_index(drop=True)
    Y = df[y].to_numpy(float)
    D = df[treat].to_numpy(int)
    X = df[covariates].to_numpy(float)
    n = len(df)
    rng = np.random.default_rng(seed)

    def _aipw_one(
        Yi: np.ndarray,
        Di: np.ndarray,
        Xi: np.ndarray,
        calibrate: bool = False,
    ) -> float:
        from sklearn.linear_model import LinearRegression, LogisticRegression

        # Outcome models
        m1 = LinearRegression().fit(Xi[Di == 1], Yi[Di == 1])
        m0 = LinearRegression().fit(Xi[Di == 0], Yi[Di == 0])
        mu1 = m1.predict(Xi)
        mu0 = m0.predict(Xi)
        # Propensity
        ps = LogisticRegression(max_iter=1000).fit(Xi, Di).predict_proba(Xi)[:, 1]
        ps = np.clip(ps, 0.02, 0.98)
        if calibrate:
            # Isotonic regression of Y on the fitted outcome within each
            # arm, and of D on the fitted propensity over all rows.
            mu1_cal = mu1.copy()
            mu0_cal = mu0.copy()
            try:
                mu1_cal[Di == 1] = _isotonic_calibrate(mu1[Di == 1], Yi[Di == 1])
                mu0_cal[Di == 0] = _isotonic_calibrate(mu0[Di == 0], Yi[Di == 0])
                ps_cal = _isotonic_calibrate(ps, Di.astype(float))
                ps_cal = np.clip(ps_cal, 0.02, 0.98)
            except Exception as exc:
                from ..core._fallback import warn_fallback

                warn_fallback(
                    "dr_calib isotonic calibration",
                    exc,
                    "the calibrated path reuses the uncalibrated nuisances, so "
                    "the agreement test compares AIPW with itself",
                )
                mu1_cal, mu0_cal, ps_cal = mu1, mu0, ps
            mu1, mu0, ps = mu1_cal, mu0_cal, ps_cal
        # AIPW score
        score = mu1 - mu0 + Di * (Yi - mu1) / ps - (1 - Di) * (Yi - mu0) / (1 - ps)
        return float(np.mean(score))

    ate_aipw = _aipw_one(Y, D, X, calibrate=False)
    ate_cal = _aipw_one(Y, D, X, calibrate=True)

    # Bootstrap SE
    boot, boot_info = _bootstrap_paths(
        {
            "aipw": lambda i: _aipw_one(Y[i], D[i], X[i], calibrate=False),
            "calibrated": lambda i: _aipw_one(Y[i], D[i], X[i], calibrate=True),
        },
        (ate_aipw, ate_cal),
        n=n,
        n_boot=n_boot,
        rng=rng,
        label="bridge.dr_calib",
    )
    se_a = _bootstrap_se(boot["aipw"], label="bridge.dr_calib")
    se_c = _bootstrap_se(boot["calibrated"], label="bridge.dr_calib")

    diff, diff_se, diff_p = _agreement_test(ate_aipw, se_a, ate_cal, se_c)
    est_dr, se_dr = _dr_combine(ate_aipw, se_a, ate_cal, se_c, diff_p)

    _result = BridgeResult(
        kind="dr_calib",
        path_a_name="AIPW (vanilla)",
        path_b_name="AIPW (calibrated)",
        estimate_a=float(ate_aipw),
        estimate_b=float(ate_cal),
        se_a=se_a,
        se_b=se_c,
        diff=diff,
        diff_se=diff_se,
        diff_p=diff_p,
        estimate_dr=est_dr,
        se_dr=se_dr,
        n_obs=n,
        detail=boot_info,
        reference="van der Laan, Luedtke & Carone (2024), arXiv 2411.02771",
    )
    try:
        from ..output._lineage import attach_provenance as _attach_prov

        _attach_prov(
            _result,
            function="sp.bridge.dr_calib_bridge",
            params={
                "y": y,
                "treat": treat,
                "covariates": list(covariates),
                "alpha": alpha,
                "n_boot": n_boot,
                "seed": seed,
            },
            data=data,
            overwrite=False,
        )
    except Exception:  # pragma: no cover
        pass
    return _result
