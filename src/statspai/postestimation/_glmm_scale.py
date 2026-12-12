"""Prediction scale and estimation sample of a generalised linear mixed model.

A ``sp.meglm`` fit (``melogit``, ``mepoisson``, ``menbreg``, ``megamma``)
enters the index-model postestimation through its fixed part: the
prediction is ``g^{-1}(x'b + offset)``, the mean of the outcome **at
random effects of zero**. That is R ``marginaleffects`` with
``re.form = NA`` and Stata's ``predict(mu fixedonly)``. Its delta-method
standard error needs the covariance of the fixed effects only, which the
fit stores.

It is neither the prediction for a group of the sample (R's default
``re.form = NULL``, which adds the predicted random effects and whose
standard error leaves out their uncertainty) nor the mean over the
distribution of the random effects (Stata's default after ``melogit``,
``predict(mu marginal)``). Under a logit link the three differ.
"""

from __future__ import annotations

import warnings
from typing import Any, Optional

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility, StatsPAIWarning

#: ``attrs['random_effects']`` of a table computed after a GLMM.
GLMM_PREDICTION = "zero (fixed part of the model only)"


def is_glmm(result: Any) -> bool:
    from ..multilevel.glmm import MEGLMResult

    return isinstance(result, MEGLMResult)


def glmm_link(result: Any) -> Optional[str]:
    """The link of a GLMM fit; None when ``result`` is not one."""
    if not is_glmm(result):
        return None
    if getattr(result, "thresholds", None) is not None:
        raise MethodIncompatibility(
            "margins / predictions are not available after sp.meologit: an "
            "ordered model predicts one probability per category, not a "
            "single mean of its index.",
            recovery_hint="Compute Pr(y <= k) = F(thresholds[k] - x'b) from "
            "result.thresholds and result.params, or fit sp.ologit, whose "
            "category probabilities sp.margins and sp.avg_predictions give.",
            diagnostics={"family": result.family, "link": result.link},
        )
    return str(result.link)


def glmm_sample(result: Any, frame: pd.DataFrame) -> pd.DataFrame:
    """Rows of ``frame`` the GLMM was fitted on: complete on the outcome,
    the regressors, the grouping, trials and offset columns. Other results
    get ``frame`` back."""
    if not is_glmm(result):
        return frame
    cols = [c for c in result._sample_columns if c in frame.columns]
    keep = frame[cols].notna().all(axis=1).to_numpy()
    if keep.all():
        return frame
    kept = frame.loc[np.asarray(keep)]
    if len(kept) != int(result.n_obs):
        warnings.warn(
            StatsPAIWarning(
                f"margins: averaging over {len(kept)} complete row(s) of data, "
                f"but the fit's estimation sample had {int(result.n_obs)} rows; "
                "data may not be the estimation data.",
                recovery_hint="Pass the data the model was fitted on.",
                diagnostics={"n_used": len(kept), "nobs": int(result.n_obs)},
            ),
            stacklevel=4,
        )
    return kept


__all__ = ["GLMM_PREDICTION", "glmm_link", "glmm_sample", "is_glmm"]
