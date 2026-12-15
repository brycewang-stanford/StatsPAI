"""HC2 and HC3 covariance for logit, probit and cloglog.

R ``sandwich::vcovHC(glm_fit, type = "HC2" | "HC3")``: the score of each
observation is divided by ``(1 - h_i)^(1/2)`` or ``(1 - h_i)``, ``h_i`` the
diagonal of the hat matrix of the weighted least-squares step the fit ends
on. Bread and leverage are those of the **expected** information, the only
one for which ``h_i`` is a leverage (``sum h_i = k``). For the logit the
observed and expected information coincide; for probit and cloglog they do
not, so there HC0 of ``sp.probit`` (observed information, as Stata's
``vce(robust)``) is not HC3 with ``h_i = 0``.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from ..exceptions import NumericalInstability

__all__ = ["leverage_vcov"]

_POWER = {"hc2": 0.5, "hc3": 1.0}


def leverage_vcov(
    beta: np.ndarray,
    y: np.ndarray,
    X: np.ndarray,
    cdf: Callable[[np.ndarray], np.ndarray],
    pdf: Callable[[np.ndarray], np.ndarray],
    weights: Optional[np.ndarray],
    kind: str,
    *,
    frequency: bool = False,
    function: str = "logit",
) -> np.ndarray:
    """HC2 / HC3 sandwich of a binary-response fit.

    ``frequency`` says that a row with weight ``w`` stands for ``w``
    identical rows: the result is the one of the expanded data (each copy
    has leverage ``h / w``). Otherwise the weights scale the score, as
    ``sandwich`` treats the prior weights of a ``glm``.
    """
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    kept = w > 0
    y, X, w = y[kept], X[kept], w[kept]
    z = X @ beta
    p = np.clip(cdf(z), 1e-15, 1.0 - 1e-15)
    f = pdf(z)
    info = f**2 / (p * (1.0 - p))
    bread = np.linalg.inv((X * (w * info)[:, None]).T @ X)
    # leverage of one copy of the row
    h = info * np.einsum("ij,jk,ik->i", X, bread, X)
    score = ((y - p) * f / (p * (1.0 - p)))[:, None] * X
    if frequency:
        scale = np.sqrt(w)
    else:
        h = h * w
        scale = w
    if np.any(h >= 1.0 - 1e-10):
        raise NumericalInstability(
            f"{function}: {int(np.sum(h >= 1.0 - 1e-10))} row(s) have leverage "
            f"one (a regressor is nonzero for them alone); {kind.upper()} "
            "divides by 1 - leverage and does not exist.",
            recovery_hint="Use vce='robust', or drop the rows and the "
            "regressor that describes only them.",
            diagnostics={"max_leverage": float(np.max(h))},
        )
    adjusted = score * (scale / (1.0 - h) ** _POWER[kind])[:, None]
    return np.asarray(bread @ (adjusted.T @ adjusted) @ bread)
