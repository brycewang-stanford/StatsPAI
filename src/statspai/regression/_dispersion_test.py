"""Cameron-Trivedi score tests for overdispersion after a Poisson fit.

``sp.poisson`` reports one form in its diagnostics (the regression on
``mu``, ``trafo=2``). ``sp.dispersiontest`` offers the three forms of R's
``AER::dispersiontest``: the default ``trafo=None`` (equidispersion against
``Var = (1 + alpha) mu``, reported as the dispersion ``1 + alpha``), the
NB1-type ``trafo=1`` and the NB2-type ``trafo=2``.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Union

import numpy as np

from .._deferred import stats
from ..exceptions import MethodIncompatibility

__all__ = ["dispersiontest"]

_ALTERNATIVES = ("greater", "two.sided", "less")


def _poisson_pieces(result: Any) -> tuple:
    data = getattr(result, "data_info", None) or {}
    info = getattr(result, "model_info", None) or {}
    family = str(info.get("family", "")).lower()
    if family != "poisson":
        raise MethodIncompatibility(
            "dispersiontest: the test is defined after a Poisson fit "
            f"(sp.poisson or sp.glm(family='poisson')); got family={family!r}.",
            recovery_hint="Fit the model with sp.poisson first.",
            diagnostics={"family": family},
        )
    if data.get("weights") is not None or info.get("weights") is not None:
        raise MethodIncompatibility(
            "dispersiontest: the fit used weights; the test is derived for an "
            "unweighted Poisson likelihood.",
            recovery_hint="Refit without weights=.",
        )
    y = data.get("y")
    mu = data.get("fitted_values")
    if y is None or mu is None:
        raise MethodIncompatibility(
            "dispersiontest: the fit does not store its outcome and fitted "
            "means (data_info['y'], data_info['fitted_values']).",
            recovery_hint="Fit the model with sp.poisson.",
        )
    y = np.asarray(y, dtype=float).reshape(-1)
    mu = np.asarray(mu, dtype=float).reshape(-1)
    if y.shape != mu.shape or y.size < 3:
        raise MethodIncompatibility(
            "dispersiontest: outcome and fitted means do not line up, or "
            "fewer than three observations.",
            diagnostics={"n_y": int(y.size), "n_mu": int(mu.size)},
        )
    return y, mu


def dispersiontest(
    result: Any,
    trafo: Union[None, float, Callable[[np.ndarray], np.ndarray]] = None,
    alternative: str = "greater",
) -> Dict[str, Any]:
    """
    Test a Poisson fit for over- or underdispersion (Cameron-Trivedi).

    With ``aux_i = ((y_i - mu_i)^2 - y_i) / mu_i`` at the fitted means, the
    alternative is ``Var(y | x) = mu + alpha * trafo(mu)``:

    * ``trafo=None`` -- ``Var = (1 + alpha) mu``; ``z = sqrt(n) mean(aux)
      / sd(aux)`` and the reported estimate is the dispersion
      ``1 + mean(aux)`` (R ``AER::dispersiontest`` default);
    * ``trafo=1`` -- the same alternative written as ``mu + alpha mu``:
      the same ``z``, the estimate is ``alpha = mean(aux)``;
    * ``trafo=2`` -- ``Var = mu + alpha mu^2`` (NB2): the t ratio of the
      no-intercept regression of ``aux`` on ``mu``, the form
      ``sp.poisson`` reports in ``diagnostics['Overdispersion test (C-T)']``;
    * a number ``k`` -- ``trafo(mu) = mu^k``; a callable -- any
      ``trafo(mu)``. The statistic is the t ratio of the no-intercept
      regression of ``aux`` on ``trafo(mu) / mu``.

    Parameters
    ----------
    result
        A fit from :func:`statspai.poisson` or
        :func:`statspai.glm` with ``family='poisson'``, without weights.
    trafo : None, number or callable, default None
        Form of the alternative variance, as above.
    alternative : {"greater", "two.sided", "less"}, default "greater"
        ``"greater"`` tests for overdispersion, ``"less"`` for
        underdispersion. The p-value is from the standard normal, as in
        ``AER::dispersiontest``.

    Returns
    -------
    dict
        ``statistic`` (z), ``pvalue``, ``estimate`` (the dispersion for
        ``trafo=None``, alpha otherwise), ``estimate_name``
        (``'dispersion'`` or ``'alpha'``), ``alternative``, ``trafo``,
        ``n`` and ``method``.

    Notes
    -----
    The regression forms divide the residual sum of squares by ``n - 1``.
    The statistic is compared with the standard normal whatever ``n``; the
    p-value ``sp.poisson`` stores with its ``trafo=2`` statistic is a
    two-sided t(n - 1) p-value instead.

    References
    ----------
    cameron1990regression

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(size=400)
    >>> y = rng.negative_binomial(2, 2 / (2 + np.exp(0.5 + 0.4 * x)))
    >>> fit = sp.poisson("y ~ x", data=pd.DataFrame({"y": y, "x": x}))
    >>> out = sp.dispersiontest(fit)
    >>> bool(out["pvalue"] < 0.01)
    True
    """
    if alternative not in _ALTERNATIVES:
        raise MethodIncompatibility(
            f"dispersiontest: alternative={alternative!r} is not one of "
            f"{_ALTERNATIVES}.",
            recovery_hint="Use 'greater' (overdispersion), 'less' or 'two.sided'.",
            diagnostics={"alternative": alternative},
        )
    y, mu = _poisson_pieces(result)
    n = y.size
    aux = ((y - mu) ** 2 - y) / mu
    trafo_label: Optional[Any] = trafo
    if trafo is None:
        sd = float(np.std(aux, ddof=1))
        if not np.isfinite(sd) or sd <= 0:
            raise MethodIncompatibility(
                "dispersiontest: the auxiliary variable has no spread.",
            )
        stat = float(np.sqrt(n) * np.mean(aux) / sd)
        estimate = 1.0 + float(np.mean(aux))
        name = "dispersion"
        method = "Overdispersion test (Var = dispersion * mu)"
    else:
        if callable(trafo):
            f_mu = np.asarray(trafo(mu), dtype=float).reshape(-1)
            trafo_label = getattr(trafo, "__name__", "callable")
        else:
            try:
                power = float(trafo)
            except (TypeError, ValueError) as exc:
                raise MethodIncompatibility(
                    f"dispersiontest: trafo={trafo!r} is not None, a number "
                    "or a callable.",
                    recovery_hint="Use trafo=None, 1 or 2.",
                ) from exc
            f_mu = mu**power
        if f_mu.shape != mu.shape or not np.all(np.isfinite(f_mu)):
            raise MethodIncompatibility(
                "dispersiontest: trafo(mu) must return one finite value per "
                "observation.",
            )
        r = f_mu / mu
        srr = float(r @ r)
        estimate = float(r @ aux) / srr
        resid = aux - estimate * r
        se = float(np.sqrt(float(resid @ resid) / (n - 1) / srr))
        if not np.isfinite(se) or se <= 0:
            raise MethodIncompatibility(
                "dispersiontest: the auxiliary regression has no residual " "variance.",
            )
        stat = estimate / se
        name = "alpha"
        method = "Overdispersion test (Var = mu + alpha * trafo(mu))"
    if alternative == "greater":
        pvalue = float(stats.norm.sf(stat))
    elif alternative == "less":
        pvalue = float(stats.norm.cdf(stat))
    else:
        pvalue = float(2.0 * stats.norm.sf(abs(stat)))
    return {
        "statistic": stat,
        "pvalue": pvalue,
        "estimate": estimate,
        "estimate_name": name,
        "alternative": alternative,
        "trafo": trafo_label,
        "n": int(n),
        "method": method,
    }
