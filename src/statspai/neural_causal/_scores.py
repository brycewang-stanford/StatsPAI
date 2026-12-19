"""Shared AIPW score for the neural estimators that report it.

``sp.dragonnet`` and ``sp.gnn_causal`` both end in the same step: given
fitted outcome predictions under each arm and a fitted propensity, the
average treatment effect is the mean of the augmented inverse-probability
weighted scores and its standard error is their standard deviation over
``sqrt(n)``. The step is deterministic, so it lives in one place and is
compared with ``drtmle``'s AIPTW on fixed nuisance values in
``tests/reference_parity/test_neural_aipw_core_r_parity.py``.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

__all__ = ["aipw_scores", "aipw_ate"]


def aipw_scores(
    y: np.ndarray,
    d: np.ndarray,
    mu0: np.ndarray,
    mu1: np.ndarray,
    e_hat: np.ndarray,
) -> np.ndarray:
    """AIPW score of the ATE for each unit.

    ``mu1 - mu0 + d (y - mu1) / e - (1 - d) (y - mu0) / (1 - e)``. The
    propensity is used as given: the caller bounds it away from 0 and 1.
    """
    return np.asarray(
        (mu1 - mu0) + d * (y - mu1) / e_hat - (1 - d) * (y - mu0) / (1 - e_hat)
    )


def aipw_ate(scores: np.ndarray) -> Tuple[float, float]:
    """Mean of the scores and its standard error, ``sd(scores) / sqrt(n)``.

    The standard deviation divides by ``n - 1``. The nuisance functions
    are taken as fixed, so this is the influence-function standard error
    with no correction for fitting them on the same sample.
    """
    n = len(scores)
    return float(np.mean(scores)), float(np.std(scores, ddof=1) / np.sqrt(n))
