"""Residual types of a fitted GLM (Stata ``predict`` after ``glm``).

``GLMResults`` is the result class of ``sp.glm``: an ``EconometricResults``
whose :meth:`residuals` takes the kind of residual. The definitions are
those of Stata's ``predict, response | pearson | deviance | anscombe |
working`` and are checked against it in ``tests/test_book_mus_misc.py``.
"""

from typing import Any, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import special

from ..core._reframe import centred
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
    # the variance of a share is V(mu) / trials
    root = np.sqrt(_case_weights(result)[0])
    if type == "pearson":
        return root * (y - mu) / np.sqrt(family.variance(mu))
    if type == "working":
        return (y - mu) * link.deriv(mu)
    if type == "deviance":
        unit = family.deviance_residuals(y, mu, np.ones_like(y))
        return root * np.sign(y - mu) * np.sqrt(np.clip(unit, 0.0, None))
    return _anscombe(family, y, mu)


def _case_weights(result: Any) -> Tuple[np.ndarray, np.ndarray]:
    """``(trials, weight)`` of each row: the number of trials of a
    ``cbind(successes, failures)`` outcome, which belongs to the model, and
    the weight the user gave, which says how often the row counts. Analytic
    weights (Gaussian family) have no scale: they are divided by their mean."""
    n = len(result.data_info["y"])
    one = np.ones(n)
    w = getattr(result, "_prior_weights", None)
    w = one if w is None else np.asarray(w, dtype=float)
    if result.model_info.get("family") == "gaussian":
        w = w / w.mean()
    grouped = getattr(result, "_grouped_fw", None)
    if grouped is None:
        return one, w
    if isinstance(grouped, pd.Series):
        idx = result.data_info.get("sample_index")
        grouped = grouped if idx is None else grouped.loc[idx]
    fw = np.asarray(grouped, dtype=float) * one
    return w / fw, fw


def glm_leverage(result: Any) -> np.ndarray:
    """Diagonal of ``W^(1/2) X (X'WX)^{-1} X' W^(1/2)`` with the expected
    information, for one copy of each row."""
    info = result.data_info
    X, mu = np.asarray(info["X"], dtype=float), np.asarray(info["fitted_values"])
    family, link = info["family_obj"], info["link_obj"]
    trials, user = _case_weights(result)
    W = trials / (family.variance(mu) * link.deriv(mu) ** 2)
    labels = result.model_info.get("constraints")
    frame = centred(X, far=0.0)
    X = frame.Z
    if labels:
        from ._glm_extras import restrict

        X = X @ restrict(labels, list(info["var_names"]), frame).N
    root = X * np.sqrt(W)[:, None]
    R: np.ndarray = np.asarray(np.linalg.qr(root * np.sqrt(user)[:, None], mode="r"))
    half = np.linalg.solve(R.T, root.T)
    return np.asarray(np.sum(half**2, axis=0))


def _dispersion(result: Any) -> float:
    """Estimated dispersion, 1 for a family whose variance is complete
    (``scale=`` rescales a covariance and is not used, as in Stata)."""
    phi = float(result.diagnostics.get("Dispersion", 1.0))
    w = getattr(result, "_prior_weights", None)
    if w is not None and result.model_info.get("family") == "gaussian":
        phi = phi / float(np.mean(w))
    return phi


def _require_design(result: Any, what: str) -> None:
    needed = ("X", "y", "fitted_values", "family_obj", "link_obj")
    if any(result.data_info.get(k) is None for k in needed):
        raise MethodIncompatibility(
            f"{what} needs the design matrix and the family of the fit, which "
            "this result does not store.",
            recovery_hint="Refit with sp.glm(...).",
        )


class GLMResults(EconometricResults):
    """Result of ``sp.glm``: ``EconometricResults`` with typed residuals and
    influence statistics."""

    _prior_weights: Optional[np.ndarray] = None
    _grouped_fw: Any = None

    def influence(self) -> pd.DataFrame:
        """
        Leverage, scaled residuals and Cook's distance of every row.

        Returns
        -------
        pd.DataFrame
            One row per observation of the estimation sample, indexed by its
            labels: ``hat`` (diagonal of the weighted hat matrix), ``pearson``
            and ``deviance`` residuals, ``standardized_pearson`` and
            ``standardized_deviance`` (divided by ``sqrt(phi (1 - hat))``: R's
            ``rstandard``) and ``cooksd``.

        Notes
        -----
        Stata ``predict, hat`` / ``cooksd`` after ``glm``:
        ``cooksd = r^2 h / (k phi (1 - h)^2)`` with ``r`` the Pearson
        residual, ``h`` the leverage under the expected information, ``k``
        the number of coefficients and ``phi`` the dispersion (1 for the
        binomial, Poisson and negative binomial families). Stata's
        ``standardized`` residuals divide by ``sqrt(1 - h)`` only; they are
        ``residuals(type, standardized=True)``. A row with a frequency or
        analytic weight gets the leverage of one copy; the trials of a
        ``cbind()`` outcome belong to the row.

        Examples
        --------
        >>> import numpy as np, pandas as pd, statspai as sp
        >>> rng = np.random.default_rng(0)
        >>> df = pd.DataFrame({"x": rng.normal(size=200)})
        >>> df["y"] = rng.poisson(np.exp(0.2 + 0.5 * df["x"]))
        >>> fit = sp.glm("y ~ x", data=df, family="poisson")
        >>> infl = fit.influence()
        >>> bool(abs(infl["hat"].sum() - 2) < 1e-8)  # two coefficients
        True

        References
        ----------
        [@pregibon1981logistic]
        """
        _require_design(self, "influence()")
        h = glm_leverage(self)
        phi = _dispersion(self)
        k = int(self.data_info["df_model"]) + 1
        pearson = glm_residuals(self, "pearson")
        deviance = glm_residuals(self, "deviance")
        with np.errstate(divide="ignore", invalid="ignore"):
            shrink = np.sqrt(np.where(h < 1.0, 1.0 - h, np.nan) * phi)
            out = {
                "hat": h,
                "pearson": pearson,
                "deviance": deviance,
                "standardized_pearson": pearson / shrink,
                "standardized_deviance": deviance / shrink,
                "cooksd": pearson**2 * h / (k * phi * (1.0 - h) ** 2),
            }
        index = self.data_info.get("sample_index")
        return pd.DataFrame(out, index=index)

    def residuals(  # type: ignore[override]
        self,
        type: Any = "response",
        as_series: bool = False,
        *,
        standardized: bool = False,
        studentized: bool = False,
        modified: bool = False,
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
            ``cbind(successes, failures)`` fit ``'response'`` and
            ``'working'`` are on the scale of the share, as in R;
            ``'pearson'`` and ``'deviance'`` count the trials of the row, so
            their squares add up to the Pearson statistic and the deviance.
        as_series : bool, default False
            ``True`` returns a ``pd.Series`` indexed by the labels of the
            rows the fit used (:attr:`sample_index`).
        standardized : bool, default False
            Divide by ``sqrt(1 - h)``, ``h`` the leverage (Stata ``predict,
            standardized``). R's ``rstandard`` divides by the square root of
            the dispersion as well: :meth:`influence`.
        studentized : bool, default False
            Divide by the square root of the dispersion (Stata ``predict,
            studentized``); no change for the binomial, Poisson and negative
            binomial families.
        modified : bool, default False
            Multiply by the square root of the row's weight (Stata
            ``predict, modified``).
            The three combine, as in Stata.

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
        if standardized or studentized or modified:
            _require_design(self, "residuals()")
            values = np.asarray(values, dtype=float)
            if standardized:
                h = glm_leverage(self)
                with np.errstate(divide="ignore", invalid="ignore"):
                    values = values / np.sqrt(np.where(h < 1.0, 1.0 - h, np.nan))
            if studentized:
                values = values / np.sqrt(_dispersion(self))
            if modified:
                values = values * np.sqrt(_case_weights(self)[1])
        if not as_series:
            return values
        from ..core._fitted_series import sample_series

        return sample_series(values, self.sample_index, "residuals", "residuals()")
