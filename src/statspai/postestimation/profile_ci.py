"""``sp.profile_ci``: confidence intervals from the profile likelihood."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..exceptions import MethodIncompatibility
from ._profile_fit import Path, profiled_model

__all__ = ["profile_ci"]


def _selected(result: Any, parm: Any) -> List[str]:
    names = [str(name) for name in result.params.index]
    if parm is None:
        return names
    wanted = [parm] if isinstance(parm, str) else [str(p) for p in parm]
    unknown = [p for p in wanted if p not in names]
    if unknown:
        raise MethodIncompatibility(
            f"profile_ci: no coefficient named {unknown[0]!r}.",
            recovery_hint=f"The coefficients are {names}.",
        )
    return wanted


def _end(path: Path, centre: float, step: float, side: int, cut: float) -> float:
    """Where the signed root of the deviance difference crosses ``cut``."""
    from scipy.optimize import brentq

    # Values are kept: a refit from another starting point may differ in the
    # last digit, which at a bracket end would be a change of sign.
    known: Dict[float, float] = {centre: -cut}

    def gap(value: float) -> float:
        if value not in known:
            rise = path.excess(value)
            # a point outside the domain of the link: above any cut-off
            known[value] = (
                float(np.sqrt(rise)) - cut if np.isfinite(rise) else 1e3 * cut
            )
        return known[value]

    inner, low = centre, -cut
    for _ in range(80):
        outer = centre + side * step
        high = gap(outer)
        if high >= 0:
            break
        if high - low < 1e-7 * cut and abs(inner - centre) > 0:
            # Twice as far and no change: the likelihood has levelled off
            # below the cut-off, so every further value is in the interval.
            return side * np.inf
        inner, low = outer, high
        step *= 2.0
    else:
        return side * np.inf
    if high <= 1e-11 * cut:
        return float(outer)
    root = brentq(gap, inner, outer, xtol=1e-11 * abs(outer - centre), rtol=1e-13)
    return float(root)


def _first_step(model: Any, j: int, se: float, cut: float) -> float:
    """The Wald half-width, unless the standard error is that of a separated
    fit: then a change of three in the linear predictor."""
    column = model.X[:, j] * model.scale[j]
    spread = float(np.std(column)) or float(np.abs(column).max()) or 1.0
    wald = cut * se if np.isfinite(se) and se > 0 else np.inf
    if model.family.name in ("binomial", "poisson", "negative_binomial"):
        return float(min(wald, 3.0 * cut / spread))
    return float(wald if np.isfinite(wald) else cut / spread)


def profile_ci(
    result: Any,
    parm: Optional[Union[str, Sequence[str]]] = None,
    alpha: Optional[float] = None,
) -> pd.DataFrame:
    r"""
    Profile-likelihood confidence intervals for the coefficients of a GLM.

    The interval of a coefficient is the set of values a likelihood-ratio
    test at level ``alpha`` does not reject, every other coefficient being
    refitted at each value. It follows an asymmetric likelihood, never leaves
    the parameter space and does not depend on how the coefficient is
    scaled, where the Wald interval ``b +/- z * se`` is symmetric by
    construction. R gives it as ``confint(glm(...))``.

    Parameters
    ----------
    result : EconometricResults
        A fit of ``sp.logit``, ``sp.probit``, ``sp.cloglog``, ``sp.poisson``,
        ``sp.nbreg`` (NB2) or ``sp.glm`` (any family and link) with
        model-based standard errors. Weights, offsets and exposures of the
        fit are kept.
    parm : str or list of str, optional
        The coefficients to profile (R ``parm=``). Default: all of them.
    alpha : float, optional
        One minus the confidence level. Default: the level of the fit.

    Returns
    -------
    pandas.DataFrame
        One row per coefficient, with the columns of ``result.conf_int()``
        (``"0.025"`` and ``"0.975"`` at ``alpha=0.05``). An end is infinite
        when the likelihood stays above the cut-off however far the
        coefficient goes, as it does on one side under separation.
        ``attrs`` holds ``method``, ``alpha``, ``estimate`` and the
        ``dispersion`` used.

    Notes
    -----
    With :math:`D(b)` the deviance minimised over the other coefficients and
    :math:`\phi` the dispersion, the ends solve

    .. math:: \mathrm{sign}(b-\hat b)\sqrt{\{D(b)-D(\hat b)\}/\phi} =
        \pm z_{1-\alpha/2}

    by root finding on exact refits. R interpolates a spline through a few
    refits instead, so its ends differ from the exact ones in about the
    fourth digit. :math:`\phi` is 1 for the binomial, Poisson and negative
    binomial families and the dispersion of the reported standard errors for
    the Gaussian, Gamma and inverse Gaussian (the Pearson estimate unless
    ``scale=`` was given), held at its estimate and referred to the normal
    distribution, as in R. For a Gaussian model with the identity link this
    is the Wald interval.

    The dispersion parameter of a negative binomial is refitted along with
    the other coefficients, which is what profiling means. R
    ``confint(MASS::glm.nb(...))`` holds it at its estimate; for that
    interval fix it, ``sp.glm(..., family="negative_binomial", nb_alpha=a)``.

    The ends of a fit reported as incidence-rate ratios (``irr=True``) are
    ratios too; for odds ratios exponentiate the table.

    A likelihood interval has no robust or clustered version: such a fit is
    refused, not given the interval of another variance.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import statspai as sp
    >>> df = pd.DataFrame({
    ...     "dose": [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2],
    ...     "ill":  [0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1],
    ... })
    >>> fit = sp.logit("ill ~ dose", data=df)
    >>> sp.profile_ci(fit, "dose").round(3)
          0.025  0.975
    dose -0.369  3.019

    References
    ----------
    [@venables2002modern]

    See Also
    --------
    inferences : bootstrap and simulation intervals for predictions.
    """
    if not (hasattr(result, "params") and hasattr(result, "std_errors")):
        raise MethodIncompatibility(
            f"profile_ci: expects a fitted model, not {type(result).__name__}.",
            recovery_hint="Pass the result of sp.logit, sp.poisson, sp.glm, ...",
        )
    from .._deferred import stats

    level = float(getattr(result, "alpha", 0.05) if alpha is None else alpha)
    if not 0.0 < level < 1.0:
        raise MethodIncompatibility(
            "profile_ci: alpha must lie strictly between 0 and 1.",
            recovery_hint="alpha=0.05 for 95% intervals.",
        )
    names = _selected(result, parm)
    model, start, used = profiled_model(result)
    reported = model.at(start)
    model.fit_all(start)
    if not reported - model.minimum < 1e-3:
        raise MethodIncompatibility(
            "profile_ci: the reported coefficients do not maximise the "
            "likelihood rebuilt from the fit, so it cannot be profiled "
            f"(-2 log L is {reported - model.minimum:.3g} above its minimum).",
            recovery_hint="Use the Wald intervals of the fit, conf_int(), and "
            "check that the fit converged.",
        )
    cut = float(stats.norm.ppf(1 - level / 2))
    ratio = bool((result.model_info or {}).get("irr"))
    errors = np.asarray(result.std_errors, dtype=float)
    if ratio:
        errors = errors / np.asarray(result.params, dtype=float)
    position = {str(n): i for i, n in enumerate(result.params.index)}
    rows: List[Tuple[float, float]] = []
    for name in names:
        i = position[name]
        if i not in used:
            rows.append((np.nan, np.nan))
            continue
        j = used.index(i)
        path, centre = model.path(j), float(model.best[j])
        step = _first_step(model, j, errors[i], cut)
        ends = [_end(path, centre, step, side, cut) for side in (-1, 1)]
        rows.append((ends[0], ends[1]))
    table = pd.DataFrame(
        rows, index=names, columns=[f"{level / 2:.3f}", f"{1 - level / 2:.3f}"]
    )
    if ratio:
        table = np.exp(table)
    table.attrs.update(
        method="profile likelihood",
        alpha=level,
        estimate=result.params.reindex(names).copy(),
        dispersion=model.dispersion,
    )
    return table
