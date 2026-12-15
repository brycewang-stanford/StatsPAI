"""``sp.custom_family`` and ``sp.custom_link``: a GLM with the user's own
variance function and link (Stata ``glm, family(program) link(program)``,
R ``quasi()`` and ``make.link``)."""

from __future__ import annotations

from typing import Any, Callable, Optional, Tuple, Union

import numpy as np

from ..exceptions import MethodIncompatibility

__all__ = ["custom_family", "custom_link"]

_PROBE = np.array([0.31, 0.47, 0.62])


def _refuse(who: str, message: str, hint: str) -> MethodIncompatibility:
    return MethodIncompatibility(f"{who}: {message}", recovery_hint=hint)


def custom_family(
    variance: Callable[[np.ndarray], Any],
    *,
    deviance: Optional[Callable[[np.ndarray, np.ndarray], Any]] = None,
    bounds: Tuple[Optional[float], Optional[float]] = (None, None),
    dispersion: Union[str, float] = "pearson",
    default_link: str = "identity",
    name: str = "custom",
) -> Any:
    """A GLM family given by its variance function.

    The result goes to ``sp.glm(family=)``. The fit is quasi-likelihood:
    it needs a right mean and, for the model-based standard errors, a
    variance proportional to ``variance(mu)``.

    Parameters
    ----------
    variance : callable
        ``V(mu)``, vectorised over a numpy array.
    deviance : callable, optional
        Unit deviance ``d(y, mu)``. By default the quasi-deviance
        ``2 int_mu^y (y - t) / V(t) dt`` by quadrature. Where ``V`` is zero
        at an observed outcome it is not evaluated: the deviance is NaN and
        convergence is judged by the coefficients.
    bounds : (float or None, float or None), default (None, None)
        Open interval the mean must stay in, e.g. ``(0, None)`` or
        ``(0, 1)``; a step that leaves it is halved.
    dispersion : {'pearson'} or float, default 'pearson'
        ``'pearson'`` multiplies the model-based covariance by the Pearson
        chi-squared over the residual degrees of freedom (R ``quasi``); a
        number fixes it, 1 for a variance that is complete.
    default_link : str, default 'identity'
        Link used when ``sp.glm`` is called without one.
    name : str, default 'custom'
        Label shown in the output.

    Returns
    -------
    Family
        An object for ``sp.glm(..., family=)``.

    Notes
    -----
    A variance function has no likelihood, so the log-likelihood, AIC and
    BIC of the fit are NaN, as for R's ``quasi`` families.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> df = pd.DataFrame({"x": rng.normal(size=300)})
    >>> df["y"] = rng.poisson(np.exp(0.5 + 0.4 * df["x"]))
    >>> fam = sp.custom_family(lambda mu: mu, bounds=(0, None), dispersion=1.0)
    >>> a = sp.glm("y ~ x", data=df, family=fam, link="log")
    >>> b = sp.glm("y ~ x", data=df, family="poisson")
    >>> bool(np.allclose(a.params, b.params, atol=1e-8))
    True

    References
    ----------
    [@wedderburn1974quasi]
    """
    from ._glm_families import CustomFamily

    who = "custom_family"
    if not callable(variance):
        raise _refuse(
            who,
            f"variance must be a function of the mean, got {variance!r}.",
            "Write variance=lambda mu: mu * (1 + 0.5 * mu).",
        )
    if deviance is not None and not callable(deviance):
        raise _refuse(
            who, "deviance must be a function (y, mu).", "Leave deviance=None."
        )
    if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
        raise _refuse(
            who, f"bounds={bounds!r} must be a pair.", "For a count: bounds=(0, None)."
        )
    lo = -np.inf if bounds[0] is None else float(bounds[0])
    hi = np.inf if bounds[1] is None else float(bounds[1])
    if not lo < hi:
        raise _refuse(who, f"bounds={bounds!r} is empty.", "Give lower < upper.")
    if dispersion != "pearson":
        try:
            value = float(dispersion)
        except (TypeError, ValueError):
            value = -1.0
        if not np.isfinite(value) or value <= 0:
            raise _refuse(
                who,
                f"dispersion={dispersion!r} is neither 'pearson' nor a positive "
                "number.",
                "Use dispersion=1.0 for a complete variance.",
            )
    from .glm import FAMILIES

    if str(name).lower() in (*FAMILIES, "tweedie"):
        raise _refuse(
            who,
            f"name={name!r} is a built-in family.",
            "Choose another name, or pass that family to sp.glm by name.",
        )
    return CustomFamily(
        variance,
        deviance=deviance,
        bounds=(lo, hi),
        dispersion=dispersion,
        default_link=default_link,
        name=str(name),
    )


def custom_link(
    link: Callable[[np.ndarray], Any],
    inverse: Callable[[np.ndarray], Any],
    deriv: Optional[Callable[[np.ndarray], Any]] = None,
    *,
    name: str = "custom",
) -> Any:
    """A GLM link function given by the user.

    The result goes to ``sp.glm(link=)``, with any family.

    Parameters
    ----------
    link : callable
        ``eta = g(mu)``, vectorised.
    inverse : callable
        ``mu = g^{-1}(eta)``; ``inverse(link(mu))`` must return ``mu``.
    deriv : callable, optional
        ``g'(mu)``. By default a numerical derivative.
    name : str, default 'custom'
        Label shown in the output.

    Returns
    -------
    LinkFunction
        An object for ``sp.glm(..., link=)``.

    Examples
    --------
    >>> import numpy as np, pandas as pd, statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> df = pd.DataFrame({"x": rng.normal(size=300)})
    >>> df["y"] = (rng.random(300) < 1 / (1 + np.exp(-df["x"]))).astype(int)
    >>> logit = sp.custom_link(
    ...     lambda mu: np.log(mu / (1 - mu)), lambda eta: 1 / (1 + np.exp(-eta))
    ... )
    >>> a = sp.glm("y ~ x", data=df, family="binomial", link=logit)
    >>> b = sp.glm("y ~ x", data=df, family="binomial")
    >>> bool(np.allclose(a.params, b.params, atol=1e-8))
    True
    """
    from ._glm_families import CustomLink

    who = "custom_link"
    for label, f in (("link", link), ("inverse", inverse)):
        if not callable(f):
            raise _refuse(
                who,
                f"{label} must be a function, got {f!r}.",
                "Write custom_link(lambda mu: np.log(mu), lambda eta: np.exp(eta)).",
            )
    out = CustomLink(link, inverse, deriv, str(name))
    with np.errstate(all="ignore"):
        back = out.inverse(out.link(_PROBE))
    ok = np.isfinite(back)
    if ok.any() and not np.allclose(back[ok], _PROBE[ok], rtol=1e-6):
        raise _refuse(
            who,
            f"inverse(link(mu)) returns {back.tolist()} for mu = {_PROBE.tolist()}.",
            "The second function must undo the first.",
        )
    if deriv is not None and ok.any():
        numeric = CustomLink(link, inverse, None, "check").deriv(_PROBE)
        given = out.deriv(_PROBE)
        both = np.isfinite(numeric) & np.isfinite(given)
        if not np.allclose(numeric[both], given[both], rtol=1e-4):
            raise _refuse(
                who,
                f"deriv returns {given.tolist()} at mu = {_PROBE.tolist()}, where "
                f"the derivative of link is {numeric.tolist()}.",
                "deriv is d eta / d mu, not d mu / d eta; or leave it out.",
            )
    return out
