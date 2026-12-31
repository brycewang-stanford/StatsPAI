"""``sp.estat(result, "gof")``: goodness of fit of a count, binary or ordered model."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
from scipy import special

from .._deferred import stats
from ..exceptions import MethodIncompatibility

__all__ = ["estat_gof"]


def estat_gof(result: Any) -> Dict[str, Any]:
    """Deviance and Pearson statistics of a Poisson fit (Stata ``estat gof``
    after ``poisson``); after ``sp.logit`` / ``sp.probit`` the Pearson test
    over covariate patterns, :func:`statspai.logit_gof`; after an ordered
    model the tests of :func:`statspai.ordinal_gof`.

    Both Poisson statistics are referred to ``chi2(N - k)``. That reference
    holds for large means; with many small counts it is unreliable, and a
    large value says the variance exceeds the mean or the mean is wrong.
    """
    model = getattr(result, "model_info", None) or {}
    info = getattr(result, "data_info", None) or {}
    if getattr(result, "_ordinal_state", None) is not None:
        from ..regression.ordinal_gof import ordinal_gof

        tests = ordinal_gof(result)
        return {"test": "gof", "table": tests.tidy(), **tests}
    family = str(model.get("family") or "").lower()
    if family in ("binomial", "bernoulli"):
        from .influence import logit_gof

        return {"test": "gof", **logit_gof(result)}
    plain = not any(
        model.get(key) is not None for key in ("truncate", "censor", "inflate_link")
    ) and not model.get("heap")
    if family != "poisson" or not plain or "truncat" in str(model.get("model_type")):
        raise MethodIncompatibility(
            "sp.estat gof: the deviance and Pearson tests are defined after a "
            f"Poisson regression and a binary-outcome model, not after "
            f"{model.get('model_type') or family or type(result).__name__!r}.",
            recovery_hint="For a negative binomial compare observed and fitted "
            "frequencies with sp.countfit.",
            diagnostics={"family": family},
        )
    y, mu = info.get("y"), info.get("fitted_values")
    if y is None or mu is None:
        raise MethodIncompatibility(
            "sp.estat gof: the result stores neither the outcome nor the fitted "
            "means.",
            recovery_hint="Refit with sp.poisson(...) or sp.glm(family='poisson').",
        )
    y, mu = np.asarray(y, dtype=float), np.asarray(mu, dtype=float)
    w = _frequencies(result, y.size)
    k = int(np.sum(~np.isnan(np.asarray(result.params, dtype=float))))
    df = int(round(float(w.sum()))) - k
    dev = 2.0 * float(np.sum(w * (special.xlogy(y, y / mu) - (y - mu))))
    pearson = float(np.sum(w * (y - mu) ** 2 / mu))
    p_dev, p_pearson = float(stats.chi2.sf(dev, df)), float(stats.chi2.sf(pearson, df))
    return {
        "test": "gof",
        "label": "Goodness of fit of the Poisson model",
        "H0": "the Poisson model is right",
        "statistic": dev,
        "statistic_label": f"deviance chi2({df})",
        "df": df,
        "pvalue": p_dev,
        "deviance": dev,
        "deviance_pvalue": p_dev,
        "pearson": pearson,
        "pearson_pvalue": p_pearson,
        "interpretation": (
            f"Deviance chi2({df}) = {dev:.4f} (p = {p_dev:.4f}); Pearson "
            f"chi2({df}) = {pearson:.4f} (p = {p_pearson:.4f}). A small p-value "
            "points to overdispersion or a wrong mean; robust standard errors, "
            "sp.nbreg or sp.count_reg are the usual next step."
        ),
    }


def _frequencies(result: Any, n: int) -> np.ndarray:
    """Row frequencies of the fit (ones without weights); refuses others."""
    model, info = result.model_info, result.data_info
    given = getattr(result, "_prior_weights", None)
    if given is None:
        given = info.get("fit_weights")
    if given is None and info.get("weights") is None and model.get("weights") is None:
        return np.ones(n)
    as_frequency = str(model.get("weights_as") or "").lower() == "frequency"
    values = np.asarray(given if given is not None else [], dtype=float).ravel()
    if not as_frequency or values.size != n:
        raise MethodIncompatibility(
            "sp.estat gof: with weights the test needs frequency weights; "
            "sampling weights do not say how many observations there are.",
            recovery_hint="Refit with weights_as='frequency' if each row "
            "stands for that many observations.",
            diagnostics={"weights_as": model.get("weights_as")},
        )
    return values
