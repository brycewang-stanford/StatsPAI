"""Observed against predicted zeros after a count fit.

``sp.check_zeroinflation`` is R ``performance::check_zeroinflation`` for a
Poisson fit: the number of zero outcomes against the number the fitted
model expects, ``sum_i P(y_i = 0 | mu_i)``. A ratio of predicted to
observed zeros well below one says the model underfits the zeros
(probable zero inflation: try ``sp.zip_model`` / ``sp.zinb`` /
``sp.hurdle``); well above one, that it overfits them.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
from numpy.typing import NDArray

from ..exceptions import MethodIncompatibility

__all__ = ["check_zeroinflation"]


def _zero_probabilities(result: Any) -> np.ndarray:
    """``P(y_i = 0)`` of a fitted count model."""
    info = getattr(result, "model_info", None) or {}
    data = getattr(result, "data_info", None) or {}
    if data.get("zi_kind") is not None:  # zip, zinb and hurdle fits
        return np.asarray(result.predict(what="pr0"), dtype=float).reshape(-1)
    mu_raw = data.get("fitted_values")
    if mu_raw is None:
        raise MethodIncompatibility(
            "check_zeroinflation: the fit does not store its fitted means "
            "(data_info['fitted_values']).",
            recovery_hint="Fit the model with sp.poisson, sp.nbreg or sp.glm.",
        )
    mu: NDArray[np.float64] = np.asarray(mu_raw, dtype=float).reshape(-1)
    family = str(info.get("family", "")).lower()
    if family == "poisson":
        return np.exp(-mu)
    kind = str(info.get("dispersion_type", ""))
    if family == "negative binomial" and kind in ("NB2", "NB1"):
        disp = float(info["dispersion"])
        if disp <= 0 or not np.isfinite(disp):
            return np.exp(-mu)
        if kind == "NB2":
            # (1 + alpha mu)^(-1/alpha)
            return np.exp(-np.log1p(disp * mu) / disp)
        # NB1, size mu / delta: (1 + delta)^(-mu / delta)
        p0_nb1: np.ndarray = np.exp(-mu * np.log1p(disp) / disp)
        return p0_nb1
    raise MethodIncompatibility(
        "check_zeroinflation: defined after a Poisson fit (sp.poisson, "
        "sp.glm(family='poisson')) or a negative binomial fit (sp.nbreg); "
        f"got family={info.get('family')!r}.",
        recovery_hint="Fit the count model with sp.poisson or sp.nbreg first.",
        diagnostics={"family": info.get("family")},
    )


def check_zeroinflation(result: Any, tolerance: float = 0.05) -> Dict[str, Any]:
    """
    Compare the observed number of zeros with the number a count fit predicts.

    The predicted count is ``sum_i P(y_i = 0)`` at the fitted means:
    ``exp(-mu_i)`` after a Poisson fit, ``(1 + alpha mu_i)^(-1/alpha)``
    after an NB2 fit and ``(1 + delta)^(-mu_i / delta)`` after an NB1 fit; after
    the zero-inflated and hurdle models the zeros of both equations count.

    Parameters
    ----------
    result
        A fit from :func:`statspai.poisson`, :func:`statspai.nbreg`,
        :func:`statspai.glm` with ``family='poisson'``,
        :func:`statspai.zip_model`, :func:`statspai.zinb` or
        :func:`statspai.hurdle`, without weights.
    tolerance : float, default 0.05
        Half-width of the band around a ratio of one inside which the zeros
        are taken as fitted (R ``performance``'s default for Poisson).

    Returns
    -------
    dict
        ``observed_zeros`` (int), ``predicted_zeros`` (float, not rounded),
        ``ratio`` (predicted over observed), ``tolerance``, ``verdict``
        (``'underfitting zeros'``, ``'overfitting zeros'`` or ``'ok'``),
        ``model`` (``'Poisson'``, ``'NB2'``, ``'NB1'`` or the name of the
        two-part model) and ``n``.

    Notes
    -----
    After a Poisson fit ``round(predicted_zeros)`` and ``observed_zeros``
    are R ``performance::check_zeroinflation``'s two counts; R rounds the
    predicted count before it forms the ratio, so its ratio can differ
    from ``ratio`` here in the third digit. After a negative binomial fit R
    compares simulated residuals instead (random, with tolerance 0.1);
    this function uses the closed-form predicted zeros of the fitted NB
    model for every fit. The check is descriptive and carries no p-value.
    An outcome without zeros is refused.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(size=500)
    >>> y = rng.poisson(np.exp(1.0 + 0.3 * x)) * (rng.uniform(size=500) > 0.3)
    >>> fit = sp.poisson("y ~ x", data=pd.DataFrame({"y": y, "x": x}))
    >>> out = sp.check_zeroinflation(fit)
    >>> out["verdict"]
    'underfitting zeros'
    >>> bool(out["observed_zeros"] > out["predicted_zeros"])
    True
    """
    if not np.isfinite(tolerance) or not 0 <= tolerance < 1:
        raise MethodIncompatibility(
            f"check_zeroinflation: tolerance={tolerance!r} must lie in [0, 1).",
            diagnostics={"tolerance": tolerance},
        )
    info = getattr(result, "model_info", None) or {}
    data = getattr(result, "data_info", None) or {}
    if data.get("weights") is not None or info.get("weights") is not None:
        raise MethodIncompatibility(
            "check_zeroinflation: the fit used weights; the zero counts are "
            "defined for unweighted observations.",
            recovery_hint="Refit without weights=.",
        )
    y = data.get("y")
    if y is None:
        raise MethodIncompatibility(
            "check_zeroinflation: the fit does not store its outcome "
            "(data_info['y']).",
            recovery_hint="Fit the model with sp.poisson, sp.nbreg or sp.glm.",
        )
    y = np.asarray(y, dtype=float).reshape(-1)
    p0 = _zero_probabilities(result)
    if p0.shape != y.shape:
        raise MethodIncompatibility(
            "check_zeroinflation: outcome and fitted means do not line up.",
            diagnostics={"n_y": int(y.size), "n_mu": int(p0.size)},
        )
    observed = int(np.sum(y == 0))
    if observed == 0:
        raise MethodIncompatibility(
            "check_zeroinflation: the outcome has no zeros, so there is no "
            "zero inflation to check.",
            diagnostics={"n": int(y.size)},
        )
    predicted = float(np.sum(p0))
    ratio = predicted / observed
    if ratio < 1.0 - tolerance:
        verdict = "underfitting zeros"
    elif ratio > 1.0 + tolerance:
        verdict = "overfitting zeros"
    else:
        verdict = "ok"
    family = str(info.get("family", "")).lower()
    if data.get("zi_kind") is not None:
        model = str(info.get("model_type"))
    else:
        model = "Poisson" if family == "poisson" else str(info.get("dispersion_type"))
    return {
        "observed_zeros": observed,
        "predicted_zeros": predicted,
        "ratio": ratio,
        "tolerance": float(tolerance),
        "verdict": verdict,
        "model": model,
        "n": int(y.size),
    }
