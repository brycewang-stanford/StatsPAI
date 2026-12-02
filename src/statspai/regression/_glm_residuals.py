"""Residual types of a fitted GLM (Stata ``predict`` after ``glm``).

``GLMResults`` is the result class of ``sp.glm``: an ``EconometricResults``
whose :meth:`residuals` takes the kind of residual. The definitions are
those of Stata's ``predict, response | pearson | deviance | anscombe |
working`` and are checked against it in ``tests/test_book_mus_misc.py``.
"""

from typing import Any, Tuple

import numpy as np
from scipy import special

from ..core.results import EconometricResults
from ..exceptions import MethodIncompatibility

RESIDUAL_TYPES: Tuple[str, ...] = (
    "response",
    "pearson",
    "deviance",
    "anscombe",
    "working",
)


def _hyp(x: np.ndarray) -> Any:
    """``2F1(2/3, 1/3; 5/3; x)``, the function in the Anscombe transform of
    the binomial family."""
    return np.asarray(special.hyp2f1(2.0 / 3.0, 1.0 / 3.0, 5.0 / 3.0, x), dtype=float)


def _anscombe(family: Any, y: np.ndarray, mu: np.ndarray) -> Any:
    """Anscombe residuals, family by family (Stata [R] glm, Methods)."""
    name = str(getattr(family, "name", "")).lower()
    if name == "gaussian":
        return y - mu
    if name == "poisson":
        return 1.5 * (y ** (2.0 / 3.0) - mu ** (2.0 / 3.0)) / mu ** (1.0 / 6.0)
    if name == "gamma":
        return 3.0 * (np.cbrt(y) - np.cbrt(mu)) / np.cbrt(mu)
    if name == "inverse_gaussian":
        return (np.log(y) - np.log(mu)) / np.sqrt(mu)
    if name == "binomial":
        if not np.all((y == 0) | (y == 1)):
            raise MethodIncompatibility(
                "residuals(type='anscombe'): the binomial Anscombe residual "
                "is implemented for a 0/1 outcome; this fit has shares "
                "(grouped trials).",
                recovery_hint="Use type='pearson' or type='deviance'.",
            )
        num = y ** (2.0 / 3.0) * _hyp(y) - mu ** (2.0 / 3.0) * _hyp(mu)
        return 1.5 * num / (mu * (1.0 - mu)) ** (1.0 / 6.0)
    # negative binomial: the integral of V(t)^(-1/3) does not reproduce
    # Stata's number (alpha = 1, y = 0, mu = 1.3585: -1.3316 against
    # -1.4155), and Stata's formula could not be established; refused.
    raise MethodIncompatibility(
        f"residuals(type='anscombe') is not available for family {name!r}.",
        recovery_hint="Use type='pearson' or type='deviance'.",
    )


def glm_residuals(result: Any, type: str) -> Any:
    """One residual per row of the estimation sample, in fit order."""
    info = result.data_info
    if type == "response":
        return info.get("residuals")
    family, link = info.get("family_obj"), info.get("link_obj")
    y, mu = info.get("y"), info.get("fitted_values")
    if family is None or link is None or y is None or mu is None:
        raise MethodIncompatibility(
            f"residuals(type={type!r}) needs the family, link, outcome and "
            "fitted means of the fit, which this result does not store.",
            recovery_hint="Refit with sp.glm(...) and call residuals() on "
            "the result it returns.",
        )
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    if type == "pearson":
        return (y - mu) / np.sqrt(family.variance(mu))
    if type == "working":
        return (y - mu) * link.deriv(mu)
    if type == "deviance":
        unit = family.deviance_residuals(y, mu, np.ones_like(y))
        return np.sign(y - mu) * np.sqrt(np.clip(unit, 0.0, None))
    return _anscombe(family, y, mu)


class GLMResults(EconometricResults):
    """Result of ``sp.glm``: ``EconometricResults`` with typed residuals."""

    def residuals(  # type: ignore[override]
        self, type: Any = "response", as_series: bool = False
    ) -> Any:
        """
        Residuals of the fitted GLM on the estimation sample.

        Parameters
        ----------
        type : {'response', 'pearson', 'deviance', 'anscombe', 'working'}
            ``'response'`` (default) is ``y - mu``. ``'pearson'`` is
            ``(y - mu) / sqrt(V(mu))`` with ``V`` the variance function of
            the family. ``'deviance'`` is the signed square root of the
            observation's contribution to the deviance. ``'anscombe'``
            applies the family's normalising transform to ``y`` and ``mu``
            (not available for the negative binomial family or for
            grouped binomial shares).
            ``'working'`` is ``(y - mu) * d eta / d mu``, the residual of
            the last IRLS step. These are Stata's ``predict, response``,
            ``pearson``, ``deviance``, ``anscombe`` and ``working`` after
            ``glm``: none of them is divided by the dispersion or
            multiplied by the weight of the row (R's
            ``residuals(fit, 'pearson' | 'deviance')`` multiply by the
            square root of the prior weight). After a
            ``cbind(successes, failures)`` fit they are on the scale of the
            share.
        as_series : bool, default False
            ``True`` returns a ``pd.Series`` indexed by the labels of the
            rows the fit used (:attr:`sample_index`).

        Returns
        -------
        np.ndarray or pd.Series

        Notes
        -----
        ``residuals(True)`` keeps its earlier meaning, ``as_series=True``.
        Before 1.48 the first positional argument was ``as_series``, so
        ``residuals('pearson')`` returned the response residuals as a
        Series; a string is now read as the type and an unknown one is
        refused.

        Examples
        --------
        >>> import numpy as np, pandas as pd, statspai as sp
        >>> rng = np.random.default_rng(0)
        >>> df = pd.DataFrame({"x": rng.normal(size=200)})
        >>> df["y"] = rng.poisson(np.exp(0.2 + 0.5 * df["x"]))
        >>> fit = sp.glm("y ~ x", data=df, family="poisson")
        >>> mu = fit.fitted_values()
        >>> bool(np.allclose(fit.residuals("pearson"),
        ...                  fit.residuals() / np.sqrt(mu)))
        True
        """
        if isinstance(type, (bool, np.bool_)):
            # residuals(True): the positional as_series of the old signature
            type, as_series = "response", bool(type)
        kind = str(type).lower() if isinstance(type, str) else type
        if kind not in RESIDUAL_TYPES:
            raise MethodIncompatibility(
                f"residuals(): unknown type {type!r}.",
                recovery_hint="Use one of " + ", ".join(RESIDUAL_TYPES) + ".",
                diagnostics={"type": repr(type), "allowed": list(RESIDUAL_TYPES)},
            )
        values = glm_residuals(self, kind)
        if not as_series:
            return values
        from ..core._fitted_series import sample_series

        return sample_series(values, self.sample_index, "residuals", "residuals()")
