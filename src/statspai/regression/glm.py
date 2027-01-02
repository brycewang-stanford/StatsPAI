"""
Generalized Linear Model (GLM) implementation with IRLS estimation

Supports binomial, poisson, gamma, gaussian, inverse_gaussian, and negative_binomial
families with flexible link functions, robust/clustered standard errors, and
marginal effects computation.

References
----------
- McCullagh, P. and Nelder, J.A. (1989). Generalized Linear Models, 2nd ed.
- Hardin, J.W. and Hilbe, J.M. (2007). Generalized Linear Models and Extensions.
- Cameron, A.C. and Trivedi, P.K. (2005). Microeconometrics: Methods and Applications. [@mccullagh1989generalized]
"""

import copy
import re
import warnings
from typing import Any, Dict, List, Optional, Sequence, Type, Union

import numpy as np
import pandas as pd
from scipy import special

from .._aliases import accepts_aliases
from .._deferred import optimize, stats
from .._frame_input import accepts_frames
from .._input_validation import MissingPolicy, checks_input
from ..core._call_record import records_call
from ..core._linalg import pinv as _pinv
from ..core._reframe import CENTRE_ALL, reframe
from ..core._vcov_spec import markout_clusters
from ..core.base import BaseEstimator, BaseModel
from ..core.results import EconometricResults
from ..core.utils import _coerce_string_extension_dtypes, create_design_matrices
from ..exceptions import (
    ColumnNotFound,
    ConvergenceWarning,
    DataInsufficient,
    MethodIncompatibility,
)
from ..output._lineage import records_provenance
from ._design_rows import design_frame, design_rows
from ._glm_fit import glm_log_likelihood, irls, nb_alpha_newton, null_mean, opg_glm_cov
from ._glm_residuals import GLMResults
from ._nb_loglik import nb_log_pmf


def _require_string(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise MethodIncompatibility(
            f"`{name}` must be a string.",
            diagnostics={name: repr(value)},
        )
    return value


def _require_dataframe(value: Any, name: str) -> pd.DataFrame:
    if not isinstance(value, pd.DataFrame):
        raise MethodIncompatibility(
            f"`{name}` must be a pandas DataFrame.",
            diagnostics={name: value.__class__.__name__},
        )
    return value


def _require_open_unit_float(value: Any, name: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"`{name}` must be a number in (0, 1).",
            diagnostics={name: repr(value)},
        ) from exc
    if not np.isfinite(out) or not 0.0 < out < 1.0:
        raise MethodIncompatibility(
            f"`{name}` must be in (0, 1).",
            diagnostics={name: out},
        )
    return out


def _require_positive_float(value: Any, name: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"`{name}` must be a positive finite number.",
            diagnostics={name: repr(value)},
        ) from exc
    if not np.isfinite(out) or out <= 0.0:
        raise MethodIncompatibility(
            f"`{name}` must be a positive finite number.",
            diagnostics={name: out},
        )
    return out


def _require_int_at_least(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool):
        raise MethodIncompatibility(
            f"`{name}` must be an integer >= {minimum}.",
            diagnostics={name: repr(value), "minimum": minimum},
        )
    try:
        out = int(value)
    except (TypeError, ValueError) as exc:
        raise MethodIncompatibility(
            f"`{name}` must be an integer >= {minimum}.",
            diagnostics={name: repr(value), "minimum": minimum},
        ) from exc
    if out != value or out < minimum:
        raise MethodIncompatibility(
            f"`{name}` must be an integer >= {minimum}.",
            diagnostics={name: repr(value), "minimum": minimum},
        )
    return out


def _coerce_column_list(value: Any, name: str) -> List[str]:
    if isinstance(value, str):
        cols = [value]
    else:
        try:
            cols = list(value)
        except TypeError as exc:
            raise MethodIncompatibility(
                f"`{name}` must be a column name or list of column names.",
                diagnostics={name: repr(value)},
            ) from exc
    bad = [c for c in cols if not isinstance(c, str) or not c]
    if bad:
        raise MethodIncompatibility(
            f"`{name}` must contain only non-empty string column names.",
            diagnostics={name: cols, "invalid_columns": bad},
        )
    return cols


def _as_float_array(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=float)


# ---------------------------------------------------------------------------
# Link functions
# ---------------------------------------------------------------------------


class LinkFunction:
    """Base class for GLM link functions."""

    name: str = "link"

    def link(self, mu: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def inverse(self, eta: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def deriv(self, mu: np.ndarray) -> np.ndarray:
        """d eta / d mu"""
        raise NotImplementedError

    def valid_eta(self, eta: np.ndarray) -> bool:
        """Whether a linear predictor lies in the domain of the link
        (R ``family$valideta``). IRLS halves a step that leaves it."""
        return bool(np.all(np.isfinite(eta)))


class IdentityLink(LinkFunction):
    name = "identity"

    def link(self, mu: np.ndarray) -> np.ndarray:
        return mu

    def inverse(self, eta: np.ndarray) -> np.ndarray:
        return eta

    def deriv(self, mu: np.ndarray) -> np.ndarray:
        return np.ones_like(mu)


class LogLink(LinkFunction):
    name = "log"

    def link(self, mu: np.ndarray) -> np.ndarray:
        return _as_float_array(np.log(np.clip(mu, 1e-20, None)))

    def inverse(self, eta: np.ndarray) -> np.ndarray:
        return _as_float_array(np.exp(np.clip(eta, -500, 500)))

    def deriv(self, mu: np.ndarray) -> np.ndarray:
        return _as_float_array(1.0 / np.clip(mu, 1e-20, None))


class LogitLink(LinkFunction):
    name = "logit"

    def link(self, mu: np.ndarray) -> np.ndarray:
        mu = np.clip(mu, 1e-15, 1 - 1e-15)
        return _as_float_array(np.log(mu / (1 - mu)))

    def inverse(self, eta: np.ndarray) -> np.ndarray:
        eta = np.clip(eta, -500, 500)
        return _as_float_array(1.0 / (1.0 + np.exp(-eta)))

    def deriv(self, mu: np.ndarray) -> np.ndarray:
        mu = np.clip(mu, 1e-15, 1 - 1e-15)
        return _as_float_array(1.0 / (mu * (1 - mu)))


class ProbitLink(LinkFunction):
    name = "probit"

    def link(self, mu: np.ndarray) -> np.ndarray:
        mu = np.clip(mu, 1e-15, 1 - 1e-15)
        return _as_float_array(stats.norm.ppf(mu))

    def inverse(self, eta: np.ndarray) -> np.ndarray:
        return _as_float_array(stats.norm.cdf(eta))

    def deriv(self, mu: np.ndarray) -> np.ndarray:
        mu = np.clip(mu, 1e-15, 1 - 1e-15)
        return _as_float_array(1.0 / stats.norm.pdf(stats.norm.ppf(mu)))


class InverseLink(LinkFunction):
    name = "inverse"

    def link(self, mu: np.ndarray) -> np.ndarray:
        return _as_float_array(1.0 / np.clip(mu, 1e-20, None))

    def inverse(self, eta: np.ndarray) -> np.ndarray:
        return _as_float_array(1.0 / np.clip(eta, 1e-20, None))

    def deriv(self, mu: np.ndarray) -> np.ndarray:
        return _as_float_array(-1.0 / np.clip(mu**2, 1e-40, None))

    def valid_eta(self, eta: np.ndarray) -> bool:
        # the mean of every family this link serves here is positive
        return bool(np.all(np.isfinite(eta)) and np.all(eta > 0))


class CLogLogLink(LinkFunction):
    name = "cloglog"

    def link(self, mu: np.ndarray) -> np.ndarray:
        mu = np.clip(mu, 1e-15, 1 - 1e-15)
        return _as_float_array(np.log(-np.log1p(-mu)))

    def inverse(self, eta: np.ndarray) -> np.ndarray:
        eta = np.clip(eta, -500, 500)
        return _as_float_array(-np.expm1(-np.exp(eta)))

    def deriv(self, mu: np.ndarray) -> np.ndarray:
        mu = np.clip(mu, 1e-15, 1 - 1e-15)
        return _as_float_array(1.0 / ((1 - mu) * (-np.log1p(-mu))))


class LogLogLink(LinkFunction):
    """Log-log link, ``eta = -log(-log(mu))``, ``mu = exp(-exp(-eta))``
    (Stata ``glm, link(loglog)``): the mirror image of the complementary
    log-log link, with the long tail towards zero."""

    name = "loglog"

    def link(self, mu: np.ndarray) -> np.ndarray:
        mu = np.clip(mu, 1e-15, 1 - 1e-15)
        return _as_float_array(-np.log(-np.log(mu)))

    def inverse(self, eta: np.ndarray) -> np.ndarray:
        eta = np.clip(eta, -500, 500)
        return _as_float_array(np.exp(-np.exp(-eta)))

    def deriv(self, mu: np.ndarray) -> np.ndarray:
        mu = np.clip(mu, 1e-15, 1 - 1e-15)
        return _as_float_array(-1.0 / (mu * np.log(mu)))


class CauchitLink(LinkFunction):
    """Cauchy quantile link, ``eta = tan(pi (mu - 1/2))``.

    The heavy-tailed member of the binary-link family (R ``binomial(link =
    "cauchit")``): fitted probabilities approach 0 and 1 far more slowly
    than under logit or probit, so a few observations the linear index
    predicts badly move the fit less.
    """

    name = "cauchit"

    def link(self, mu: np.ndarray) -> np.ndarray:
        mu = np.clip(mu, 1e-15, 1 - 1e-15)
        return _as_float_array(np.tan(np.pi * (mu - 0.5)))

    def inverse(self, eta: np.ndarray) -> np.ndarray:
        return _as_float_array(0.5 + np.arctan(eta) / np.pi)

    def deriv(self, mu: np.ndarray) -> np.ndarray:
        mu = np.clip(mu, 1e-15, 1 - 1e-15)
        eta = np.tan(np.pi * (mu - 0.5))
        return _as_float_array(np.pi * (1.0 + eta**2))


class RobitLink(LinkFunction):
    """Student-t quantile link, ``mu = T_dof(eta)`` (Liu 2004).

    Binary regression whose latent error is Student-t rather than
    logistic or normal. With few degrees of freedom an observation far
    on the wrong side of the fitted index costs little likelihood, so
    isolated miscoded or atypical outcomes move the coefficients less
    than under logit. ``dof = 1`` is the cauchit link, ``dof -> inf``
    the probit link; with ``dof = 7`` the curve is close to the
    logistic one after dividing the index by about 1.55.

    ``unit_variance=True`` rescales the latent error to variance one
    (scale ``sqrt((dof - 2) / dof)``, needs ``dof > 2``), the
    parameterisation of Gelman, Hill and Vehtari (2020). The fitted
    probabilities are the same; the coefficients are multiplied by that
    scale.
    """

    name = "robit"

    def __init__(self, dof: float = 7.0, unit_variance: bool = False):
        if not dof > 0:
            raise MethodIncompatibility(
                f"The robit link needs positive degrees of freedom; got {dof}."
            )
        if unit_variance and not dof > 2:
            raise MethodIncompatibility(
                "A unit-variance robit link needs more than 2 degrees of freedom."
            )
        self.dof = float(dof)
        self.scale = float(np.sqrt((dof - 2.0) / dof)) if unit_variance else 1.0
        self.name = f"robit({dof:g})"

    def link(self, mu: np.ndarray) -> np.ndarray:
        mu = np.clip(mu, 1e-15, 1 - 1e-15)
        return _as_float_array(self.scale * stats.t.ppf(mu, self.dof))

    def inverse(self, eta: np.ndarray) -> np.ndarray:
        return _as_float_array(stats.t.cdf(np.asarray(eta) / self.scale, self.dof))

    def deriv(self, mu: np.ndarray) -> np.ndarray:
        mu = np.clip(mu, 1e-15, 1 - 1e-15)
        z = stats.t.ppf(mu, self.dof)
        return _as_float_array(self.scale / stats.t.pdf(z, self.dof))


class PowerLink(LinkFunction):
    """Power link ``eta = mu**power`` (``power=0`` is the log link).

    ``link="power(p)"`` (or Stata's ``"power p"``) builds one; the
    canonical link of the inverse-Gaussian family is ``power(-2)``.
    """

    name = "power"

    def __init__(self, power: float = 1.0):
        self.power = float(power)
        if self.power != 1.0:
            self.name = f"power({self.power:g})"

    def link(self, mu: np.ndarray) -> np.ndarray:
        if self.power == 0:
            return _as_float_array(np.log(np.clip(mu, 1e-20, None)))
        if self.power == 1:  # the identity, negative values included
            return _as_float_array(np.asarray(mu, dtype=float))
        return _as_float_array(np.clip(mu, 1e-20, None) ** self.power)

    def inverse(self, eta: np.ndarray) -> np.ndarray:
        if self.power == 0:
            return _as_float_array(np.exp(np.clip(eta, -500, 500)))
        if self.power == 1:
            return _as_float_array(np.asarray(eta, dtype=float))
        return _as_float_array(np.clip(eta, 1e-20, None) ** (1.0 / self.power))

    def deriv(self, mu: np.ndarray) -> np.ndarray:
        if self.power == 0:
            return _as_float_array(1.0 / np.clip(mu, 1e-20, None))
        if self.power == 1:
            return np.ones_like(np.asarray(mu, dtype=float))
        return _as_float_array(
            self.power * np.clip(mu, 1e-20, None) ** (self.power - 1)
        )

    def valid_eta(self, eta: np.ndarray) -> bool:
        if self.power in (0.0, 1.0):
            return bool(np.all(np.isfinite(eta)))
        return bool(np.all(np.isfinite(eta)) and np.all(eta > 0))


class SqrtLink(LinkFunction):
    name = "sqrt"

    def link(self, mu: np.ndarray) -> np.ndarray:
        return _as_float_array(np.sqrt(np.clip(mu, 0, None)))

    def inverse(self, eta: np.ndarray) -> np.ndarray:
        return _as_float_array(np.clip(eta, 0, None) ** 2)

    def deriv(self, mu: np.ndarray) -> np.ndarray:
        return _as_float_array(0.5 / np.sqrt(np.clip(mu, 1e-20, None)))

    def valid_eta(self, eta: np.ndarray) -> bool:
        return bool(np.all(np.isfinite(eta)) and np.all(eta > 0))


class NBinomialLink(LinkFunction):
    """Canonical link of the negative binomial with a known ``alpha``,
    ``eta = log(alpha mu / (1 + alpha mu))`` (Stata ``glm,
    family(nbinomial #) link(nbinomial)``). The linear predictor is
    negative."""

    name = "nbinomial"

    def __init__(self, alpha: float = 1.0):
        self.alpha = float(alpha)

    def link(self, mu: np.ndarray) -> np.ndarray:
        am = self.alpha * np.clip(mu, 1e-20, None)
        return _as_float_array(np.log(am / (1.0 + am)))

    def inverse(self, eta: np.ndarray) -> np.ndarray:
        e = np.exp(np.clip(eta, -500, -1e-15))
        return _as_float_array(e / (self.alpha * (1.0 - e)))

    def deriv(self, mu: np.ndarray) -> np.ndarray:
        mu = np.clip(mu, 1e-20, None)
        return _as_float_array(1.0 / (mu * (1.0 + self.alpha * mu)))

    def valid_eta(self, eta: np.ndarray) -> bool:
        return bool(np.all(np.isfinite(eta)) and np.all(eta < 0))


LINK_FUNCTIONS: Dict[str, Type[LinkFunction]] = {
    "identity": IdentityLink,
    "log": LogLink,
    "logit": LogitLink,
    "probit": ProbitLink,
    "inverse": InverseLink,
    "cloglog": CLogLogLink,
    "loglog": LogLogLink,
    "cauchit": CauchitLink,
    "power": PowerLink,
    "sqrt": SqrtLink,
}


# ---------------------------------------------------------------------------
# Family distributions
# ---------------------------------------------------------------------------


class Family:
    """Base class for exponential family distributions."""

    name: str = "family"
    canonical_link: str = "identity"
    # link used when none is given; the canonical one unless set
    default_link: Optional[str] = None

    def variance(self, mu: np.ndarray) -> np.ndarray:
        """Variance function V(mu)."""
        raise NotImplementedError

    def deviance_residuals(
        self,
        y: np.ndarray,
        mu: np.ndarray,
        weights: np.ndarray,
    ) -> np.ndarray:
        """Unit deviance d(y, mu)."""
        raise NotImplementedError

    def deviance(self, y: np.ndarray, mu: np.ndarray, weights: np.ndarray) -> float:
        """Total deviance = sum(w * d(y, mu))."""
        d = self.deviance_residuals(y, mu, weights)
        return float(np.sum(weights * d))

    def log_likelihood(
        self, y: np.ndarray, mu: np.ndarray, weights: np.ndarray, scale: float
    ) -> float:
        """Log-likelihood (may be overridden for exact form)."""
        raise NotImplementedError

    def initialize_mu(self, y: np.ndarray) -> np.ndarray:
        """Starting values for mu."""
        return y.copy()

    def dispersion(
        self, y: np.ndarray, mu: np.ndarray, weights: np.ndarray, df_resid: int
    ) -> float:
        """Estimate dispersion (phi). 1.0 for binomial/poisson."""
        return float(self.deviance(y, mu, weights) / df_resid)


class Gaussian(Family):
    name = "gaussian"
    canonical_link = "identity"

    def variance(self, mu: np.ndarray) -> np.ndarray:
        return np.ones_like(mu)

    def deviance_residuals(
        self,
        y: np.ndarray,
        mu: np.ndarray,
        weights: np.ndarray,
    ) -> np.ndarray:
        return _as_float_array((y - mu) ** 2)

    def log_likelihood(
        self,
        y: np.ndarray,
        mu: np.ndarray,
        weights: np.ndarray,
        scale: float,
    ) -> float:
        n = len(y)
        return float(
            -0.5
            * (n * np.log(2 * np.pi * scale) + np.sum(weights * (y - mu) ** 2) / scale)
        )


class Binomial(Family):
    name = "binomial"
    canonical_link = "logit"

    def variance(self, mu: np.ndarray) -> np.ndarray:
        mu = np.clip(mu, 1e-15, 1 - 1e-15)
        return _as_float_array(mu * (1 - mu))

    def deviance_residuals(
        self,
        y: np.ndarray,
        mu: np.ndarray,
        weights: np.ndarray,
    ) -> np.ndarray:
        mu = np.clip(mu, 1e-15, 1 - 1e-15)
        # Use safe log to avoid 0*log(0) warnings
        y_safe = np.clip(y, 1e-15, None)
        omy_safe = np.clip(1 - y, 1e-15, None)
        d = np.where(y > 0, 2 * y * np.log(y_safe / mu), 0.0) + np.where(
            y < 1, 2 * (1 - y) * np.log(omy_safe / (1 - mu)), 0.0
        )
        return _as_float_array(d)

    def log_likelihood(
        self,
        y: np.ndarray,
        mu: np.ndarray,
        weights: np.ndarray,
        scale: float,
    ) -> float:
        mu = np.clip(mu, 1e-15, 1 - 1e-15)
        return float(np.sum(weights * (y * np.log(mu) + (1 - y) * np.log(1 - mu))))

    def initialize_mu(self, y: np.ndarray) -> np.ndarray:
        return np.clip((y + 0.5) / 2.0, 0.01, 0.99)

    def dispersion(
        self,
        y: np.ndarray,
        mu: np.ndarray,
        weights: np.ndarray,
        df_resid: int,
    ) -> float:
        return 1.0


class Poisson(Family):
    name = "poisson"
    canonical_link = "log"

    def variance(self, mu: np.ndarray) -> np.ndarray:
        return np.clip(mu, 1e-20, None)

    def deviance_residuals(
        self,
        y: np.ndarray,
        mu: np.ndarray,
        weights: np.ndarray,
    ) -> np.ndarray:
        mu = np.clip(mu, 1e-20, None)
        y_safe = np.clip(y, 1e-20, None)
        d = np.where(y > 0, 2 * (y * np.log(y_safe / mu) - (y - mu)), 2 * mu)
        return d

    def log_likelihood(
        self,
        y: np.ndarray,
        mu: np.ndarray,
        weights: np.ndarray,
        scale: float,
    ) -> float:
        mu = np.clip(mu, 1e-20, None)
        return float(np.sum(weights * (y * np.log(mu) - mu - special.gammaln(y + 1))))

    def initialize_mu(self, y: np.ndarray) -> np.ndarray:
        return np.clip(y, 0.1, None)

    def dispersion(
        self,
        y: np.ndarray,
        mu: np.ndarray,
        weights: np.ndarray,
        df_resid: int,
    ) -> float:
        return 1.0


class Gamma(Family):
    name = "gamma"
    canonical_link = "inverse"

    def variance(self, mu: np.ndarray) -> np.ndarray:
        return np.clip(mu, 1e-20, None) ** 2

    def deviance_residuals(
        self,
        y: np.ndarray,
        mu: np.ndarray,
        weights: np.ndarray,
    ) -> np.ndarray:
        mu = np.clip(mu, 1e-20, None)
        y = np.clip(y, 1e-20, None)
        return _as_float_array(2 * (-np.log(y / mu) + (y - mu) / mu))

    def log_likelihood(
        self,
        y: np.ndarray,
        mu: np.ndarray,
        weights: np.ndarray,
        scale: float,
    ) -> float:
        mu = np.clip(mu, 1e-20, None)
        y = np.clip(y, 1e-20, None)
        nu = 1.0 / scale  # shape parameter
        return float(
            np.sum(
                weights
                * (
                    nu * np.log(nu)
                    - special.gammaln(nu)
                    + (nu - 1) * np.log(y)
                    - nu * y / mu
                    - nu * np.log(mu)
                )
            )
        )

    def initialize_mu(self, y: np.ndarray) -> np.ndarray:
        return np.clip(y, 0.1, None)


class InverseGaussian(Family):
    name = "inverse_gaussian"
    # 1 / mu^2: R ``inverse.gaussian()`` and Stata ``glm, family(igaussian)``.
    # Through 1.47 the default was 1 / mu, which is not canonical here.
    canonical_link = "power(-2)"

    def variance(self, mu: np.ndarray) -> np.ndarray:
        return np.clip(mu, 1e-20, None) ** 3

    def deviance_residuals(
        self,
        y: np.ndarray,
        mu: np.ndarray,
        weights: np.ndarray,
    ) -> np.ndarray:
        mu = np.clip(mu, 1e-20, None)
        y = np.clip(y, 1e-20, None)
        return _as_float_array((y - mu) ** 2 / (y * mu**2))

    def log_likelihood(
        self,
        y: np.ndarray,
        mu: np.ndarray,
        weights: np.ndarray,
        scale: float,
    ) -> float:
        mu = np.clip(mu, 1e-20, None)
        y = np.clip(y, 1e-20, None)
        lam = 1.0 / scale
        return float(
            np.sum(
                weights
                * (
                    0.5 * np.log(lam / (2 * np.pi * y**3))
                    - lam * (y - mu) ** 2 / (2 * mu**2 * y)
                )
            )
        )

    def initialize_mu(self, y: np.ndarray) -> np.ndarray:
        return np.clip(y, 0.1, None)


class NegativeBinomial(Family):
    """
    Negative Binomial (NB2) family.

    Variance = mu + alpha * mu^2 where alpha is the overdispersion parameter.
    Alpha is estimated via MLE as part of the fitting procedure.
    """

    name = "negative_binomial"
    # The canonical link needs a known alpha; the log link is the default.
    # Through 1.47 "log" was flagged canonical, so the fit stopped on the
    # deviance rule alone and the default variance used the expected
    # information where Stata's glm uses the observed one.
    canonical_link = "nbinomial"
    default_link = "log"

    def __init__(self, alpha: float = 1.0, fixed: bool = False):
        self.alpha = alpha
        # fixed=True: alpha is known (Stata ``family(nbinomial #)``), so
        # the fit does not estimate it.
        self.fixed = fixed

    def variance(self, mu: np.ndarray) -> np.ndarray:
        mu = np.clip(mu, 1e-20, None)
        return mu + self.alpha * mu**2

    def deviance_residuals(
        self,
        y: np.ndarray,
        mu: np.ndarray,
        weights: np.ndarray,
    ) -> np.ndarray:
        mu = np.clip(mu, 1e-20, None)
        y_safe = np.clip(y, 1e-20, None)
        alpha = self.alpha
        if alpha < 1e-20:
            # Degenerate to Poisson
            return _as_float_array(
                np.where(
                    y > 0,
                    2 * (y * np.log(y_safe / mu) - (y - mu)),
                    2 * mu,
                )
            )
        inv_alpha = 1.0 / alpha
        d = 2 * (
            np.where(y > 0, y * np.log(y_safe / mu), 0.0)
            - (y + inv_alpha) * np.log((1 + alpha * y) / (1 + alpha * mu))
        )
        return _as_float_array(d)

    def log_likelihood(
        self,
        y: np.ndarray,
        mu: np.ndarray,
        weights: np.ndarray,
        scale: float,
    ) -> float:
        mu = np.clip(mu, 1e-20, None)
        alpha = self.alpha
        return float(np.sum(weights * nb_log_pmf(y, mu, 1.0 / alpha)))

    def initialize_mu(self, y: np.ndarray) -> np.ndarray:
        return np.clip(y, 0.1, None)

    def dispersion(
        self,
        y: np.ndarray,
        mu: np.ndarray,
        weights: np.ndarray,
        df_resid: int,
    ) -> float:
        return 1.0


FAMILIES: Dict[str, Type[Family]] = {
    "gaussian": Gaussian,
    "binomial": Binomial,
    "poisson": Poisson,
    "gamma": Gamma,
    "inverse_gaussian": InverseGaussian,
    "negative_binomial": NegativeBinomial,
}


def require_outcome_in_support(
    y: Any, family: "Family", who: str, dependent_var: Any = "y"
) -> None:
    """Refuse an outcome outside the support of ``family``.

    IRLS on a negative count or on a "proportion" of 2 does not fail, it
    returns coefficients of order 1e15. Non-integer counts are allowed
    (PPML), and so are proportions in [0, 1] (fractional / grouped
    binomial). Shared by ``sp.glm``, ``sp.gee`` and ``sp.gam``.
    """
    _y = np.asarray(y, dtype=float)
    if isinstance(family, (Poisson, NegativeBinomial)):
        _n_bad = int(np.sum(_y < 0))
        _support = "non-negative"
    elif isinstance(family, Binomial):
        _n_bad = int(np.sum((_y < 0) | (_y > 1)))
        _support = "in [0, 1] (a 0/1 outcome or a proportion)"
    elif family.name == "tweedie":
        _strict = getattr(family, "power", 1.5) >= 2.0
        _n_bad = int(np.sum(_y <= 0 if _strict else _y < 0))
        _support = "positive" if _strict else "non-negative"
    elif hasattr(family, "mean_ok"):  # sp.custom_family(bounds=)
        _lo, _hi = getattr(family, "bounds")
        _n_bad = int(np.sum((_y < _lo) | (_y > _hi)))
        _support = f"in [{_lo:g}, {_hi:g}], the bounds= of the family"
    else:
        _n_bad = 0
    if _n_bad:
        raise MethodIncompatibility(
            f"{who}: the outcome '{dependent_var}' has {_n_bad} "
            f"value(s) outside the support of the {family.name} "
            f"family; it must be {_support}.",
            recovery_hint=(
                "Check the outcome coding. For counts of successes out "
                "of several trials use cbind(successes, failures) ~ x, "
                "or the share with weights= set to the number of trials."
            ),
            diagnostics={
                "family": family.name,
                "n_out_of_support": _n_bad,
                "y_min": float(np.min(_y)),
                "y_max": float(np.max(_y)),
            },
        )


def _get_family(family: Any) -> Family:
    if isinstance(family, Family):  # sp.custom_family
        out = copy.copy(family)
        if hasattr(out, "deviance_exists"):
            out.deviance_exists = True
        return out
    family = _require_string(family, "family")
    key = family.lower().replace("-", "_").replace(" ", "_")
    if key == "tweedie":
        from ._glm_families import Tweedie

        return Tweedie()
    if key not in FAMILIES:
        raise MethodIncompatibility(
            f"Unknown family '{family}'. Choose from: "
            f"{', '.join([*FAMILIES, 'tweedie'])}",
            recovery_hint=(
                "Use family='gaussian', 'binomial', 'poisson', 'gamma', "
                "'inverse_gaussian', 'negative_binomial' or 'tweedie', or an "
                "object from sp.custom_family()."
            ),
            diagnostics={"family": family, "valid": sorted([*FAMILIES, "tweedie"])},
        )
    return FAMILIES[key]()


_CBIND_LHS = re.compile(r"^\s*cbind\(\s*([^,()]+?)\s*,\s*([^()]+?)\s*\)\s*~")


def _grouped_binomial(
    match: Any,
    formula: str,
    data: pd.DataFrame,
    family: str,
    weights: Any,
    robust: Any = "nonrobust",
    cluster: Any = None,
) -> tuple:
    """``cbind(successes, failures) ~ x`` as a share weighted by trials.

    R's way of writing a binomial regression on grouped counts. The
    likelihood of ``successes`` out of ``successes + failures`` trials is
    the Bernoulli likelihood of the share with the number of trials as a
    frequency weight, which is how the fit is carried out.

    User ``weights`` are frequency weights on the groups (Stata ``glm s x
    [fw=w], family(binomial n)``: each row stands for ``w`` identical
    groups), so the fit weight is ``w * trials``. Only the model-based
    variance is offered with them: a robust or clustered variance of
    replicated groups is not the sandwich of the weighted rows.
    """
    if "binomial" not in str(family).lower():
        raise MethodIncompatibility(
            "A cbind(successes, failures) outcome is for family='binomial'.",
            recovery_hint="Pass family='binomial'.",
            diagnostics={"family": family},
        )
    user_w: Optional[np.ndarray] = None
    if weights is not None:
        if str(robust).lower() not in ("nonrobust", "oim") or cluster is not None:
            raise MethodIncompatibility(
                "With a cbind(successes, failures) outcome, weights= is read "
                "as frequency weights on the groups and only the model-based "
                "variance is available.",
                recovery_hint=(
                    "Drop robust= / cluster=, or expand the rows by the "
                    "weights and fit without weights=."
                ),
                diagnostics={"weights": weights, "robust": str(robust)},
            )
        if not isinstance(weights, str) or weights not in data.columns:
            raise MethodIncompatibility(
                f"weights={weights!r} is not a column of the data.",
                recovery_hint="Pass the name of the weight column.",
                diagnostics={"weights": repr(weights)},
            )
        user_w = np.asarray(data[weights], dtype=float)
        if np.any(user_w[np.isfinite(user_w)] < 0):
            raise MethodIncompatibility(
                "Frequency weights must be non-negative.",
                recovery_hint="Check the weight column.",
                diagnostics={"weights": weights},
            )
    try:
        successes = np.asarray(data.eval(match.group(1)), dtype=float)
        failures = np.asarray(data.eval(match.group(2)), dtype=float)
    except (
        SyntaxError,
        NameError,
        KeyError,
        TypeError,
        ValueError,
        AttributeError,
        pd.errors.UndefinedVariableError,
    ) as exc:
        raise MethodIncompatibility(
            f"Could not evaluate cbind({match.group(1)}, {match.group(2)}) "
            f"on the data: {exc}",
            recovery_hint="Use column names or arithmetic on columns.",
            diagnostics={"formula": formula},
        ) from exc
    trials = successes + failures
    if user_w is not None:
        both = np.isfinite(trials) & np.isfinite(user_w)
        if both.any() and np.array_equal(user_w[both], trials[both]):
            raise MethodIncompatibility(
                "With a cbind(successes, failures) outcome the number of "
                "trials is the weight already; weights= equal to the trials "
                "would count every trial twice.",
                recovery_hint=(
                    "Drop weights=. weights= here are frequency weights on "
                    "the groups (Stata [fw=w], family(binomial n))."
                ),
                diagnostics={"weights": weights},
            )
    bad = (successes < 0) | (failures < 0)
    if np.any(bad[np.isfinite(trials)]):
        raise MethodIncompatibility(
            "Successes and failures must be non-negative counts.",
            recovery_hint="Check the two columns inside cbind().",
            diagnostics={"n_negative": int(np.sum(bad))},
        )
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(trials > 0, successes / trials, np.nan)
    label = f"cbind({match.group(1)}, {match.group(2)})"
    fit_w = trials if user_w is None else trials * user_w
    frame = data.assign(**{label: share, "_trials": fit_w})
    if user_w is not None:
        frame["_group_fw"] = user_w
    keep = trials > 0
    if user_w is not None:
        # a group with weight 0 stands for no group (Stata drops it)
        keep = keep & (user_w != 0)
    frame = frame.loc[keep]
    rhs = formula.split("~", 1)[1]
    return f'Q("{label}") ~{rhs}', frame, "_trials"


_ROBIT_SPEC = re.compile(r"^robit(?:\(([0-9.eE+]+)(,unit)?\))?$")
_POWER_SPEC = re.compile(r"^power\s*(?:\(\s*([-+0-9.eE]+)\s*\)|\s([-+0-9.eE]+))$")


def _get_link(link: Any, family: Family) -> LinkFunction:
    if isinstance(link, LinkFunction):  # sp.custom_link
        return link
    if link is None:
        link = family.default_link or family.canonical_link
    link = _require_string(link, "link")
    key = link.lower().strip()
    if key in ("1/mu^2", "inverse_squared", "inverse squared"):
        key = "power(-2)"
    power = _POWER_SPEC.match(key)
    if power is not None:
        text = power.group(1) or power.group(2)
        try:
            exponent = float(text)
        except ValueError as exc:
            raise MethodIncompatibility(
                f"link={link!r}: the power is not a number.",
                recovery_hint="Write link='power(-2)' or link='power(0.5)'.",
                diagnostics={"link": link},
            ) from exc
        if not np.isfinite(exponent):
            raise MethodIncompatibility(
                f"link={link!r}: the power must be finite.",
                diagnostics={"link": link},
            )
        return PowerLink(exponent)
    if key == "nbinomial":
        if not isinstance(family, NegativeBinomial):
            raise MethodIncompatibility(
                "link='nbinomial' is the canonical link of the negative "
                "binomial; it needs family='negative_binomial'.",
                recovery_hint="Pass family='negative_binomial' or link='log'.",
                diagnostics={"link": link, "family": family.name},
            )
        return NBinomialLink(family.alpha)
    robit = _ROBIT_SPEC.match(key.replace(" ", ""))
    if robit is not None:
        if not isinstance(family, Binomial):
            raise MethodIncompatibility(
                "The robit link is for family='binomial'.",
                recovery_hint="Use family='binomial' with link='robit(dof)'.",
                diagnostics={"link": link},
            )
        dof = float(robit.group(1)) if robit.group(1) else 7.0
        return RobitLink(dof, unit_variance=robit.group(2) is not None)
    if key not in LINK_FUNCTIONS:
        raise MethodIncompatibility(
            f"Unknown link function '{link}'. Choose from: "
            f"{', '.join(LINK_FUNCTIONS.keys())}",
            recovery_hint=(
                "Use one of the supported GLM link functions or omit link "
                "to use the family default."
            ),
            diagnostics={
                "link": link,
                "valid": sorted(LINK_FUNCTIONS) + ["power(p)", "nbinomial"],
            },
        )
    return LINK_FUNCTIONS[key]()


# ---------------------------------------------------------------------------
# GLM Estimator
# ---------------------------------------------------------------------------


class GLMEstimator(BaseEstimator):
    """
    Generalized Linear Model estimator using IRLS

    Implements Iteratively Reweighted Least Squares for maximum likelihood
    estimation of GLM parameters.  This is the low-level engine that
    operates on numpy arrays and ``Family`` / ``LinkFunction`` instances;
    most users should call :func:`statspai.glm` or
    :class:`statspai.GLMRegression`, which accept formulas / column names.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> from statspai.regression.glm import GLMEstimator, Binomial, LogitLink
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> X = np.column_stack([np.ones(n), rng.normal(size=n),
    ...                      rng.normal(size=n)])
    >>> eta = X @ np.array([-0.5, 1.2, -0.8])
    >>> y = rng.binomial(1, 1 / (1 + np.exp(-eta)))
    >>> est = GLMEstimator()
    >>> res = est.estimate(y, X, family=Binomial(), link=LogitLink())
    >>> np.asarray(res["params"]).shape
    (3,)
    >>> bool(res["converged"])
    True
    """

    def estimate(
        self, y: np.ndarray, X: np.ndarray, *args: Any, **kwargs: Any
    ) -> Dict[str, Any]:
        """Fit the model; the arguments are those of :meth:`_estimate`.

        A column far from zero (a timestamp) takes the digits of ``X'WX``.
        So do columns that are close to collinear. Such a design is fitted on
        centred, uncorrelated columns and mapped back; any other goes through
        unchanged.
        """
        frame = reframe(X, "find", rotate=True)
        out = self._estimate(y, frame.Z, *args, **kwargs)
        if frame.changed:
            out["params"] = frame.coef(out["params"])
            out["var_cov"] = frame.vcov(out["var_cov"])
            out["std_errors"] = np.sqrt(np.diag(out["var_cov"]))
        return out

    def _estimate(
        self,
        y: np.ndarray,
        X: np.ndarray,
        family: Optional[Family] = None,
        link: Optional[LinkFunction] = None,
        robust: str = "nonrobust",
        cluster: Optional[pd.Series] = None,
        weights: Optional[np.ndarray] = None,
        offset: Optional[np.ndarray] = None,
        maxiter: int = 100,
        tol: float = 1e-8,
        alpha_nb: Optional[float] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Estimate GLM parameters via IRLS.

        Parameters
        ----------
        y : np.ndarray
            Response variable (n,).
        X : np.ndarray
            Design matrix (n, k) including intercept if desired.
        family : Family
            Distribution family instance.
        link : LinkFunction
            Link function instance.
        robust : str
            Standard-error type ('nonrobust', 'robust', 'hc0', 'hc1', 'hc2',
            'hc3', 'hac', 'opg').
        cluster : pd.Series, optional
            Cluster variable.
        weights : np.ndarray, optional
            Prior / frequency weights.
        offset : np.ndarray, optional
            Known offset added to the linear predictor.
        maxiter : int
            Maximum IRLS iterations.
        tol : float
            Convergence tolerance on deviance.
        alpha_nb : float, optional
            If family is NB, initial alpha for joint estimation.

        Returns
        -------
        Dict[str, Any]
        """
        maxiter = _require_int_at_least(maxiter, "maxiter", 1)
        tol = _require_positive_float(tol, "tol")
        robust = _require_string(robust, "robust").lower()
        if family is None or link is None:
            raise MethodIncompatibility(
                "GLMEstimator requires family and link instances.",
                diagnostics={
                    "has_family": family is not None,
                    "has_link": link is not None,
                },
            )
        n, k = X.shape
        # Stata [fw=]: whole-number weights declared as frequencies. The fit
        # is the one on the expanded rows, so N is the sum of the weights.
        frequency = bool(kwargs.pop("frequency", False)) and weights is not None
        has_weights = weights is not None
        if weights is None:
            weights = np.ones(n)
        n_obs = int(round(float(np.sum(weights)))) if frequency else n
        if offset is None:
            offset = np.zeros(n)

        joint_nb = None
        if not (isinstance(link, NBinomialLink) and not getattr(family, "fixed", 1)):
            fit = irls(y, X, family, link, weights, offset, maxiter, tol)
        if getattr(family, "estimated", False):  # Tweedie power
            from ._glm_tweedie import estimate_tweedie_power

            def _refit(power: float) -> np.ndarray:
                setattr(family, "power", power)
                return np.asarray(
                    irls(y, X, family, link, weights, offset, maxiter, tol)["mu"]
                )

            power, _ = estimate_tweedie_power(_refit, y, weights)
            setattr(family, "power", power)
            fit = irls(y, X, family, link, weights, offset, maxiter, tol)
        if (
            isinstance(family, NegativeBinomial)
            and not family.fixed
            and isinstance(link, NBinomialLink)
        ):
            from ._glm_extras import nb_canonical_fit

            joint_nb, family.alpha = nb_canonical_fit(y, X, weights, offset, maxiter)
            link.alpha = family.alpha
            fit = irls(
                y,
                X,
                family,
                link,
                weights,
                offset,
                maxiter,
                tol,
                start=joint_nb.theta[:-1],
            )
        elif isinstance(family, NegativeBinomial) and not family.fixed:
            # Joint ML of (beta, alpha): alternate the profile alpha and
            # IRLS at that alpha until alpha settles, so the reported
            # coefficients maximise the likelihood at the reported alpha
            # (Stata ``glm, family(nbinomial ml)`` = ``nbreg``). Through
            # 1.47 alpha moved every fifth IRLS step and once more after
            # convergence, leaving beta short of the maximum.
            for _outer in range(200):
                new_alpha = self._estimate_nb_alpha(y, fit["mu"], weights, family.alpha)
                change = abs(np.log(new_alpha) - np.log(family.alpha))
                family.alpha = new_alpha
                fit = irls(
                    y,
                    X,
                    family,
                    link,
                    weights,
                    offset,
                    maxiter,
                    tol,
                    start=fit["params"],
                )
                if change < 1e-10:
                    break
            else:
                warnings.warn(
                    "glm: the negative binomial alpha did not settle in 200 "
                    "alternations of IRLS and the profile likelihood."
                )
        params, mu, converged = fit["params"], fit["mu"], fit["converged"]
        iteration = fit["n_iter"] - 1
        dev_new, dev_old = fit["dev_new"], fit["dev_old"]

        if fit["boundary"]:
            warnings.warn(
                f"glm: the {family.name} likelihood with the {link.name} link "
                "has no maximum with every fitted mean inside the range of the "
                "family. The fit stopped at the edge; its coefficients are not "
                "maximum likelihood estimates and its standard errors do not "
                "apply. Use a link that keeps the mean in range (logit, or a "
                "Poisson model with robust errors for a risk ratio).",
                ConvergenceWarning,
            )
        elif not converged:
            warnings.warn(
                f"IRLS did not converge after {maxiter} iterations. "
                f"Last deviance change: {np.abs(dev_new - dev_old):.2e}"
            )

        # The reported probabilities / means are the inverse link of the
        # final linear predictor. The clamp above only keeps the IRLS
        # weights, variance and deviance finite; reporting the clamped mu
        # floored fitted probabilities at 1e-15 while predict(data) on the
        # same rows returned the exact inverse link (GitHub issue #53).
        # statsmodels and sp.logit report the exact value too (R clamps
        # eta at +-30 on both paths, so it floors at 2.2e-16).
        fitted_mean = np.asarray(link.inverse(X @ params + offset), dtype=float)

        if isinstance(family, Binomial) and np.all((y == 0) | (y == 1)):
            from .logit_probit import _warn_if_separated

            _warn_if_separated(y, fitted_mean, X, weights)

        # ----------------------------------------------------------------
        # Variance-covariance matrix
        # ----------------------------------------------------------------
        V = family.variance(mu)
        g_prime = link.deriv(mu)
        W = weights / (V * g_prime**2)
        W = np.clip(W, 1e-20, 1e20)

        # (X' W X)^{-1}
        XtWX = X.T @ (X * W[:, np.newaxis])
        try:
            XtWX_inv = np.linalg.inv(XtWX)
        except np.linalg.LinAlgError:
            XtWX_inv = _pinv(XtWX)
            warnings.warn("Singular X'WX, using pseudo-inverse for covariance")

        # Pearson residuals
        pearson_resid = (y - mu) / np.sqrt(V)

        # Scale (dispersion)
        df_resid = n_obs - k
        phi = family.dispersion(y, mu, weights, df_resid)
        # The reported dispersion and the covariance of the gamma and
        # inverse-Gaussian families use the Pearson statistic, as R
        # ``summary.glm`` and Stata ``glm`` both do (a gamma fit with a log
        # link, n = 40: 0.3624 in both, deviance / df is 0.4470). The
        # likelihood uses R's deviance / n (``glm_log_likelihood``).
        if family.name in ("gamma", "inverse_gaussian", "tweedie"):
            phi = float(np.sum(weights * pearson_resid**2) / df_resid)

        # Bread: the observed information, Stata ``glm``'s default vce(oim)
        # and the bread of its vce(robust) / vce(cluster). It equals the
        # IRLS expected information X'WX for a canonical link; for any other
        # link the (y - mu) term does not vanish and the two differ (0.1% on
        # probit, 1% on a cloglog robust SE). ``information='expected'``
        # reproduces the IRLS / R ``glm`` convention.
        information = str(kwargs.pop("information", "observed")).lower()
        if information not in ("observed", "expected"):
            raise MethodIncompatibility(
                f"glm: information must be 'observed' or 'expected', got "
                f"{information!r}.",
            )
        bread = XtWX_inv
        if information == "observed" and link.name != family.canonical_link:
            # HC2 / HC3 divide by 1 - leverage, and the leverage belongs to
            # the expected information, so that is their bread too (R
            # sandwich::vcovHC); sp.probit / sp.cloglog do the same
            if cluster is not None or robust not in ("hc2", "hc3"):
                bread = self._observed_information_inverse(
                    X, y, mu, weights, family, link
                )

        # ``scale=``: the factor on the model-based covariance. Left alone,
        # it is 1 for the binomial and Poisson families -- the variance the
        # likelihood implies. ``'x2'`` (Pearson chi-squared / df) and
        # ``'dev'`` (deviance / df) estimate it instead, which is the
        # quasi-likelihood covariance (Stata ``glm, scale(x2)``, R's
        # ``quasipoisson``): valid when the mean is right and the variance
        # is proportional to the family's.
        scale = kwargs.pop("scale", None)
        vcov_scale = phi
        if scale is not None:
            if cluster is not None or robust != "nonrobust":
                raise MethodIncompatibility(
                    "glm: scale= rescales the model-based covariance; a "
                    "robust or clustered covariance does not use it.",
                    recovery_hint="Pass scale= or a robust covariance, not both.",
                    diagnostics={"scale": scale, "robust": robust},
                )
            if isinstance(scale, str):
                key = scale.lower()
                if key in ("x2", "pearson"):
                    vcov_scale = float(np.sum(weights * pearson_resid**2) / df_resid)
                elif key in ("dev", "deviance"):
                    vcov_scale = float(family.deviance(y, mu, weights) / df_resid)
                else:
                    raise MethodIncompatibility(
                        f"glm: scale={scale!r} is not 'x2', 'dev' or a number.",
                        recovery_hint="Use scale='x2' for the Pearson estimate.",
                    )
            else:
                vcov_scale = float(scale)
                if not np.isfinite(vcov_scale) or vcov_scale <= 0:
                    raise MethodIncompatibility(
                        f"glm: scale must be positive, got {scale!r}.",
                    )

        lnalpha_se = None
        if joint_nb is not None:
            from ._glm_extras import nb_canonical_cov

            V_joint = nb_canonical_cov(
                joint_nb, robust, cluster, weights, frequency, n_obs
            )
            var_cov = V_joint[:-1, :-1] * (1.0 if scale is None else vcov_scale)
            lnalpha_se = float(np.sqrt(V_joint[-1, -1]))
        elif frequency and (cluster is not None or robust != "nonrobust"):
            var_cov = self._frequency_cov(
                X, y, mu, V, g_prime, weights, bread, robust, cluster, n_obs
            )
        elif cluster is not None:
            var_cov = self._cluster_cov(
                X, y, mu, V, g_prime, weights, bread, cluster, n, k
            )
        elif robust == "nonrobust":
            var_cov = vcov_scale * bread
        elif robust == "robust":
            # Stata ``glm, vce(robust)``: the HC0 sandwich times N/(N-1).
            var_cov = (n / (n - 1.0)) * self._robust_cov(
                X, y, mu, V, g_prime, weights, bread, "hc0", n, k
            )
        elif robust in ("hc0", "hc1", "hc2", "hc3"):
            var_cov = self._robust_cov(
                X, y, mu, V, g_prime, weights, bread, robust, n, k
            )
        elif robust == "hac":
            lags = kwargs.get("lags", None)
            if lags is None:
                lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
            kernel = kwargs.get("hac_kernel") or "bartlett"
            var_cov = self._hac_cov(
                X, y, mu, V, g_prime, weights, bread, n, k, lags, kernel
            )
        elif robust == "opg":
            S = self._score_obs(X, y, mu, V, g_prime, weights)
            var_cov = opg_glm_cov(S, phi)
        else:
            raise MethodIncompatibility(
                f"Unknown robust option: {robust}",
                recovery_hint=(
                    "Use robust='nonrobust', 'hc0', 'hc1', 'hc2', 'hc3', "
                    "'hac' or 'opg'."
                ),
                diagnostics={
                    "robust": robust,
                    "valid": ["nonrobust", "hc0", "hc1", "hc2", "hc3", "hac", "opg"],
                },
            )

        std_errors = np.sqrt(np.diag(var_cov))

        # Fitted values & residuals (response scale, unclamped; see above)
        fitted_values = fitted_mean
        residuals = y - fitted_values

        # Deviance residuals (signed)
        unit_dev = family.deviance_residuals(y, mu, weights)
        deviance_resid = np.sign(y - mu) * np.sqrt(np.clip(unit_dev, 0, None))

        # Deviance, log-likelihood, information criteria
        deviance = family.deviance(y, mu, weights)
        ll = glm_log_likelihood(family, y, mu, weights, frequency)
        # with an offset the null model is intercept + offset (R glm)
        # (and that of the unconstrained design when there are constraints)
        null_X, null_off = kwargs.get("null_design") or (X, offset)
        null_mu = null_mean(y, null_X, family, link, weights, null_off, maxiter, tol)
        null_dev = family.deviance(y, null_mu, weights)
        ll_null = glm_log_likelihood(family, y, null_mu, weights, frequency)

        # Stata glm reports the gamma and inverse Gaussian likelihoods at
        # dispersion 1; sp.estat(result, "ic", version="stata") reads this.
        ll_unit = None
        if family.name in ("gamma", "inverse_gaussian") and (
            frequency or not has_weights
        ):
            ll_unit = float(family.log_likelihood(y, mu, weights, 1.0))

        aic = -2 * ll + 2 * k
        bic = -2 * ll + np.log(n_obs) * k
        pseudo_r2 = 1.0 - deviance / null_dev if null_dev > 0 else np.nan
        pearson_chi2 = np.sum(weights * pearson_resid**2)

        return {
            "params": params,
            "std_errors": std_errors,
            "var_cov": var_cov,
            "fitted_values": fitted_values,
            "residuals": residuals,
            "pearson_residuals": pearson_resid,
            "deviance_residuals": deviance_resid,
            "nobs": n_obs,
            "n_rows": n,
            "df_model": k - 1,
            "df_resid": df_resid,
            "deviance": deviance,
            "null_deviance": null_dev,
            "pearson_chi2": pearson_chi2,
            "log_likelihood": ll,
            "log_likelihood_null": ll_null,
            "log_likelihood_unit": ll_unit,
            "aic": aic,
            "bic": bic,
            "pseudo_r2": pseudo_r2,
            "dispersion": phi,
            "vcov_scale": vcov_scale,
            "scale": scale,
            "information": information,
            "hac_lags": lags if robust == "hac" else None,
            "hac_kernel": kernel if robust == "hac" else None,
            "lnalpha_se": lnalpha_se,
            "converged": converged,
            "n_iter": iteration + 1,
        }

    # ------------------------------------------------------------------
    # Robust / clustered covariance helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _observed_information_inverse(
        X: np.ndarray,
        y: np.ndarray,
        mu: np.ndarray,
        weights: np.ndarray,
        family: "Family",
        link: LinkFunction,
    ) -> np.ndarray:
        """Inverse observed information for beta, dispersion factored out.

        With ``h(mu) = 1 / (V(mu) g'(mu))`` the score of observation i is
        ``w_i (y_i - mu_i) h(mu_i) x_i`` and minus its derivative is
        ``w_i x_i x_i' (h - (y - mu) h') / g'``. The first term alone is the
        IRLS expected information; ``h'`` vanishes for a canonical link.
        ``h'`` is a central difference with a step relative to ``mu``, whose
        truncation error is far below the 1e-6 parity budget.
        """

        def h(m: np.ndarray) -> np.ndarray:
            return _as_float_array(1.0 / (family.variance(m) * link.deriv(m)))

        g_prime = link.deriv(mu)
        step = 1e-6 * np.maximum(np.abs(mu), 1e-8)
        h_prime = (h(mu + step) - h(mu - step)) / (2.0 * step)
        w_obs = weights * (h(mu) - (y - mu) * h_prime) / g_prime
        info = X.T @ (X * w_obs[:, np.newaxis])
        try:
            return _as_float_array(np.linalg.inv(info))
        except np.linalg.LinAlgError:
            warnings.warn("Singular observed information; using pseudo-inverse")
            return _as_float_array(_pinv(info))

    @staticmethod
    def _score_obs(
        X: np.ndarray,
        y: np.ndarray,
        mu: np.ndarray,
        V: np.ndarray,
        g_prime: np.ndarray,
        weights: np.ndarray,
    ) -> np.ndarray:
        """Per-observation score contributions (n, k)."""
        r = (y - mu) / V
        w = weights / g_prime
        return _as_float_array(X * (r * w)[:, np.newaxis])

    def _robust_cov(
        self,
        X: np.ndarray,
        y: np.ndarray,
        mu: np.ndarray,
        V: np.ndarray,
        g_prime: np.ndarray,
        weights: np.ndarray,
        bread: np.ndarray,
        robust_type: str,
        n: int,
        k: int,
    ) -> np.ndarray:
        """Sandwich HC0-HC3 covariance."""
        S = self._score_obs(X, y, mu, V, g_prime, weights)

        if robust_type == "hc0":
            meat = S.T @ S
        elif robust_type == "hc1":
            meat = (n / (n - k)) * S.T @ S
        elif robust_type == "hc2":
            XtWX_inv = bread
            W_diag = weights / (V * g_prime**2)
            h = np.sum((X * W_diag[:, np.newaxis]) * (X @ XtWX_inv), axis=1)
            S_adj = S / np.sqrt(np.clip(1 - h, 1e-10, None))[:, np.newaxis]
            meat = S_adj.T @ S_adj
        elif robust_type == "hc3":
            XtWX_inv = bread
            W_diag = weights / (V * g_prime**2)
            h = np.sum((X * W_diag[:, np.newaxis]) * (X @ XtWX_inv), axis=1)
            S_adj = S / np.clip(1 - h, 1e-10, None)[:, np.newaxis]
            meat = S_adj.T @ S_adj
        else:
            raise MethodIncompatibility(
                f"Unknown HC type: {robust_type}",
                diagnostics={"robust_type": robust_type},
            )

        return _as_float_array(bread @ meat @ bread)

    def _frequency_cov(
        self,
        X: np.ndarray,
        y: np.ndarray,
        mu: np.ndarray,
        V: np.ndarray,
        g_prime: np.ndarray,
        weights: np.ndarray,
        bread: np.ndarray,
        robust_type: str,
        cluster: Optional[pd.Series],
        n_obs: int,
    ) -> np.ndarray:
        """Robust or clustered covariance under frequency weights.

        A row that stands for ``w`` identical observations adds
        ``w * s s'`` to the meat (``s`` the score of one copy), has the
        leverage of one copy (``h / w``), and the small-sample factors
        count ``N = sum(w)``. Copies share a cluster, so the cluster meat
        is the one on the weighted scores; rows of weight zero are not in
        the sample. Every number is the one the expanded rows give.
        """
        k = X.shape[1]
        pos = weights > 0
        if cluster is not None:
            kept = np.asarray(cluster)[pos]
            if len(pd.unique(kept)) < 2:
                raise MethodIncompatibility(
                    "cluster-robust GLM inference requires at least two "
                    "clusters with a positive frequency weight.",
                )
            return self._cluster_cov(
                X[pos],
                y[pos],
                mu[pos],
                V[pos],
                g_prime[pos],
                weights[pos],
                bread,
                pd.Series(kept),
                int(pos.sum()),
                k,
            )
        if robust_type not in ("robust", "hc0", "hc1", "hc2", "hc3"):
            raise MethodIncompatibility(
                f"glm: robust={robust_type!r} cannot be combined with "
                "frequency weights. A HAC variance reads the rows as one "
                "series in time order, and copies of a row have no order.",
                recovery_hint="Use robust='robust' or cluster=.",
                diagnostics={"robust": robust_type, "weights_as": "frequency"},
            )
        S = self._score_obs(X, y, mu, V, g_prime, weights)
        w = weights[pos]
        per_copy = S[pos] / np.sqrt(w)[:, np.newaxis]
        factor = 1.0
        if robust_type == "robust":
            factor = n_obs / (n_obs - 1.0)
        elif robust_type == "hc1":
            factor = n_obs / (n_obs - k)
        elif robust_type in ("hc2", "hc3"):
            W_diag = weights / (V * g_prime**2)
            h = np.sum((X * W_diag[:, np.newaxis]) * (X @ bread), axis=1)[pos] / w
            shrink = np.clip(1 - h, 1e-10, None)
            if robust_type == "hc2":
                shrink = np.sqrt(shrink)
            per_copy = per_copy / shrink[:, np.newaxis]
        meat = per_copy.T @ per_copy
        return _as_float_array(factor * bread @ meat @ bread)

    def _cluster_cov(
        self,
        X: np.ndarray,
        y: np.ndarray,
        mu: np.ndarray,
        V: np.ndarray,
        g_prime: np.ndarray,
        weights: np.ndarray,
        bread: np.ndarray,
        cluster: pd.Series,
        n: int,
        k: int,
    ) -> np.ndarray:
        """Clustered (sandwich) covariance."""
        S = self._score_obs(X, y, mu, V, g_prime, weights)
        cluster_arr = np.asarray(cluster)
        clusters = np.unique(cluster_arr)
        n_clusters = len(clusters)

        meat = np.zeros((k, k))
        for cid in clusters:
            idx = cluster_arr == cid
            s_c = S[idx].sum(axis=0)
            meat += np.outer(s_c, s_c)

        # Stata ``glm, vce(cluster)``: G/(G-1) only. This used to carry the
        # regress-family (N-1)/(N-K) factor as well, which Stata's glm does
        # not apply.
        correction = n_clusters / (n_clusters - 1)
        return _as_float_array(correction * bread @ meat @ bread)

    def _hac_cov(
        self,
        X: np.ndarray,
        y: np.ndarray,
        mu: np.ndarray,
        V: np.ndarray,
        g_prime: np.ndarray,
        weights: np.ndarray,
        bread: np.ndarray,
        n: int,
        k: int,
        lags: Optional[int] = None,
        kernel: str = "bartlett",
    ) -> np.ndarray:
        """HAC covariance (Newey-West with the default kernel).

        ``V = B [G_0 + sum_{j=1..L} (1 - j/(L+1)) (G_j + G_j')] B`` with
        ``G_j = sum_t s_t s_{t-j}'`` the *unnormalised* score autocovariance
        sums and ``B`` the unnormalised inverse information passed in as
        ``bread`` (Newey & West 1987; ``sandwich::NeweyWest(adjust=FALSE,
        prewhite=FALSE)``, statsmodels ``cov_type='HAC'``). No small-sample
        factor, the ``hac_small=False`` default of ``sp.regress``. Through
        1.39.1 each ``G_j`` was divided by ``n`` while ``B`` was not, which
        made every standard error too small by ``sqrt(n)``.
        """
        S = self._score_obs(X, y, mu, V, g_prime, weights)
        if lags is None:
            lags = int(np.floor(4 * (n / 100) ** (2 / 9)))

        from ._glm_hac import hac_meat

        return _as_float_array(bread @ hac_meat(S, lags, kernel) @ bread)

    # ------------------------------------------------------------------
    # NB alpha estimation
    # ------------------------------------------------------------------

    @staticmethod
    def _estimate_nb_alpha(
        y: np.ndarray,
        mu: np.ndarray,
        weights: np.ndarray,
        alpha_init: float,
    ) -> float:
        """Profile MLE for NB2 overdispersion parameter alpha."""

        def neg_ll(log_alpha: float) -> float:
            return -float(np.sum(weights * nb_log_pmf(y, mu, np.exp(-log_alpha))))

        try:
            res = optimize.minimize_scalar(
                neg_ll,
                bounds=(np.log(1e-6), np.log(1e4)),
                method="bounded",
                options={"xatol": 1e-10},
            )
            found = float(np.exp(res.x))
            if not 1e-5 < found < 1e3:
                return found  # at (or near) a bound: no interior optimum
            polished = nb_alpha_newton(y, mu, weights, found)
            # At the maximum the two values differ by rounding only, so an
            # exact comparison would keep the 1e-8 bracketing answer on some
            # platforms and the Newton one on others.
            best = neg_ll(res.x)
            slack = 1e-12 * max(1.0, abs(best))
            if np.isfinite(polished) and neg_ll(np.log(polished)) <= best + slack:
                return polished
            return found
        except Exception as exc:
            from ..core._fallback import warn_fallback

            warn_fallback(
                "NB2 dispersion (alpha) profile likelihood",
                exc,
                "keeping the starting value of alpha, so the reported "
                "dispersion is not a maximum-likelihood estimate",
            )
            return alpha_init


# ---------------------------------------------------------------------------
# GLM Model class
# ---------------------------------------------------------------------------


class GLMRegression(BaseModel):
    """
    Generalized Linear Model with IRLS estimation.

    Parameters
    ----------
    formula : str, optional
        Model formula (e.g. ``"y ~ x1 + x2"``).
    data : pd.DataFrame, optional
        Data frame containing the variables.
    y : np.ndarray, optional
        Response array (alternative to formula).
    X : np.ndarray, optional
        Design matrix (alternative to formula).
    var_names : list of str, optional
        Variable names when using ``y``/``X`` directly.
    family : str or Family
        Distribution family.
    link : str, LinkFunction or None
        Link function (``None`` selects canonical link).
    nb_alpha : float, optional
        Known ``alpha`` of the negative binomial family (not estimated).
    tweedie_power : float, optional
        Power of the variance function of the Tweedie family.

    Examples
    --------
    >>> import statspai as sp
    >>> import numpy as np
    >>> import pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 300
    >>> x1 = rng.normal(size=n)
    >>> x2 = rng.normal(size=n)
    >>> eta = -0.5 + 1.2 * x1 - 0.8 * x2
    >>> y = rng.binomial(1, 1 / (1 + np.exp(-eta)))
    >>> df = pd.DataFrame({"y": y, "x1": x1, "x2": x2})
    >>> model = sp.GLMRegression(formula="y ~ x1 + x2", data=df,
    ...                          family="binomial")
    >>> results = model.fit()
    >>> len(results.params)   # intercept + x1 + x2
    3
    >>> print(results.summary())  # doctest: +SKIP
    """

    def __init__(
        self,
        formula: Optional[str] = None,
        data: Optional[pd.DataFrame] = None,
        y: Optional[np.ndarray] = None,
        X: Optional[np.ndarray] = None,
        var_names: Optional[List[str]] = None,
        family: Any = "gaussian",
        link: Any = None,
        nb_alpha: Optional[float] = None,
        tweedie_power: Optional[float] = None,
    ) -> None:
        super().__init__()
        if formula is not None:
            formula = _require_string(formula, "formula")
        if data is not None:
            data = _require_dataframe(data, "data")
        self.formula = formula
        self.data = data
        self.y = y
        self.X = X
        self.var_names = var_names
        self.family_name = family
        self.link_name = link
        self.family = _get_family(family)
        if nb_alpha is not None:
            if not isinstance(self.family, NegativeBinomial):
                raise MethodIncompatibility(
                    "nb_alpha= fixes the dispersion of the negative binomial "
                    f"family; family={family!r} has none.",
                    recovery_hint="Pass family='negative_binomial' or drop nb_alpha=.",
                    diagnostics={"family": str(family), "nb_alpha": nb_alpha},
                )
            self.family.alpha = _require_positive_float(nb_alpha, "nb_alpha")
            self.family.fixed = True
        if tweedie_power is not None:
            from ._glm_families import tweedie_with_power

            self.family = tweedie_with_power(self.family, tweedie_power)
        self.link = _get_link(link, self.family)
        self.estimator = GLMEstimator()
        self._design_info = None

    def fit(
        self,
        robust: str = "nonrobust",
        cluster: Optional[str] = None,
        weights: Optional[str] = None,
        offset: Optional[str] = None,
        exposure: Optional[str] = None,
        maxiter: int = 100,
        tol: float = 1e-8,
        alpha: float = 0.05,
        **kwargs: Any,
    ) -> EconometricResults:
        """
        Fit the GLM.

        Parameters
        ----------
        robust : str
            Standard-error type; see :func:`statspai.glm` (``'opg'`` and
            Stata's ``'hac nwest L'`` included; ``lags=`` may be passed as
            a keyword).
        cluster : str, optional
            Cluster variable name.
        weights : str, optional
            Weight variable name.
        offset : str, optional
            Offset variable name.
        exposure : str, optional
            Exposure variable name (log added as offset).
        maxiter : int
            Maximum IRLS iterations.
        tol : float
            Convergence tolerance.
        alpha : float
            Significance level for confidence intervals.

        Returns
        -------
        EconometricResults
        """
        maxiter = _require_int_at_least(maxiter, "maxiter", 1)
        tol = _require_positive_float(tol, "tol")
        alpha = _require_open_unit_float(alpha, "alpha")
        # --- prepare design matrices ---
        design_index = None
        design_pos = None
        if self.formula is not None and self.data is not None:
            # positional, so that repeated index labels do not multiply rows
            _frame = design_frame(self.data)
            y_df, X_df = create_design_matrices(self.formula, _frame)
            self._design_info = getattr(X_df, "design_info", None)
            design_pos, design_index = design_rows(self.data, _frame, y_df.index)
            self.y = y_df.values.ravel()
            self.X = X_df.values
            self.var_names = list(X_df.columns)
            self.dependent_var = y_df.columns[0]
        elif self.y is not None and self.X is not None:
            if self.var_names is None:
                self.var_names = [f"x{i}" for i in range(self.X.shape[1])]
            self.dependent_var = "y"
        else:
            raise MethodIncompatibility(
                "Must provide either (formula, data) or (y, X).",
                recovery_hint=(
                    "Pass a model formula with a DataFrame, or pass both y "
                    "and X arrays."
                ),
                diagnostics={
                    "has_formula": self.formula is not None,
                    "has_data": self.data is not None,
                    "has_y": self.y is not None,
                    "has_X": self.X is not None,
                },
            )

        # A dependent regressor has no maximum-likelihood coefficient; IRLS
        # used to run to its iteration limit and return values of order 1e14.
        from ..core._collinear import drop_collinear

        self.X, self.var_names, collinear_omitted, _ = drop_collinear(
            np.asarray(self.X, dtype=float),
            self.var_names,
            "glm",
            formula=self.formula if self.data is not None else None,
            design_info=getattr(self, "_design_info", None),
            stacklevel=4,
        )

        n = len(self.y)
        if n == 0:
            raise DataInsufficient(
                "No rows remain for GLM estimation.",
                recovery_hint="Provide at least one complete estimation row.",
                diagnostics={"nobs": 0},
            )

        require_outcome_in_support(self.y, self.family, "glm", self.dependent_var)

        def _aligned_numeric_column(column: str, role: str) -> np.ndarray:
            if self.data is None:
                raise MethodIncompatibility(f"{role} requires data=.")
            if column not in self.data.columns:
                raise ColumnNotFound.from_missing(
                    {role: column},
                    list(self.data.columns),
                    message=f"{role} column '{column}' is not in data.",
                    extra_diagnostics={"column": column, "role": role},
                )
            series = self.data[column]
            if design_pos is not None:
                series = series.iloc[design_pos]
            if len(series) != n:
                raise MethodIncompatibility(
                    f"{role} length does not match the estimation sample.",
                    diagnostics={
                        "role": role,
                        "length": int(len(series)),
                        "nobs": int(n),
                    },
                )
            if series.isna().any():
                raise MethodIncompatibility(
                    f"{role} contains missing values in the estimation sample.",
                    recovery_hint=(
                        "Drop or impute missing auxiliary values before "
                        "fitting the GLM."
                    ),
                    diagnostics={"role": role, "column": column},
                )
            try:
                values = series.to_numpy(dtype=float)
            except (TypeError, ValueError) as exc:
                raise MethodIncompatibility(
                    f"{role} column '{column}' must be numeric.",
                    diagnostics={"column": column, "role": role},
                ) from exc
            if not np.isfinite(values).all():
                raise MethodIncompatibility(
                    f"{role} column '{column}' must contain finite values.",
                    diagnostics={"column": column, "role": role},
                )
            return np.asarray(values, dtype=float)

        # Weights, offset, exposure
        w = None
        if weights:
            w = _aligned_numeric_column(weights, "weights")
            if (w < 0).any() or not (w > 0).any():
                raise MethodIncompatibility(
                    "weights must be non-negative with at least one positive " "value.",
                    diagnostics={"column": weights},
                )

        off = np.zeros(n)
        if offset:
            off = _aligned_numeric_column(offset, "offset")
        if exposure:
            exposure_values = _aligned_numeric_column(exposure, "exposure")
            if (exposure_values <= 0).any():
                raise MethodIncompatibility(
                    "GLMRegression.fit(): exposure must be strictly positive.",
                    diagnostics={"column": exposure},
                )
            off = off + np.log(exposure_values)

        # vce='opg' and Stata's 'hac nwest L' are taken out first; the
        # shared grammar has neither.
        from ._glm_fit import split_glm_vce

        robust, _opg, _lags, _kernel = split_glm_vce(
            robust, cluster, weights, kwargs.pop("lags", None)
        )
        _asked = kwargs.pop("hac_kernel", None)
        # Stata grammar: vce='robust' / True / 'cluster firm' / 'oim' ...
        from ..core._vcov_spec import parse_se_request

        _se = parse_se_request(
            robust,
            cluster,
            function="glm",
            supported=(
                "nonrobust",
                "robust",
                "hc0",
                "hc1",
                "hc2",
                "hc3",
                "hac",
                "cluster",
            ),
        )
        robust, cluster = _se.kind, _se.cluster
        if _opg:
            robust = "opg"
        if _lags is not None:
            if robust != "hac":
                raise MethodIncompatibility(
                    f"glm: lags= sets the Newey-West window of robust='hac'; "
                    f"the variance asked for is {robust!r}.",
                    recovery_hint="Pass robust='hac' with lags=, or drop lags=.",
                    diagnostics={"robust": robust, "lags": _lags},
                )
            kwargs["lags"] = _lags
        if _asked is not None:
            from ._glm_hac import hac_kernel_name

            _asked = hac_kernel_name(_asked)
            if robust != "hac" or _kernel not in (None, _asked):
                raise MethodIncompatibility(
                    f"glm: hac_kernel={_asked!r} needs robust='hac' and no other "
                    f"kernel; the variance asked for is {robust!r}"
                    + (f" with kernel {_kernel!r}." if _kernel else "."),
                    recovery_hint="Pass robust='hac', lags=4, hac_kernel='parzen'.",
                    diagnostics={"robust": robust, "hac_kernel": _asked},
                )
            _kernel = _asked
        if robust == "hac":
            kwargs["hac_kernel"] = _kernel or "bartlett"

        cluster_var = None
        if cluster:
            if self.data is None:
                raise MethodIncompatibility("cluster requires data=.")
            if cluster not in self.data.columns:
                raise ColumnNotFound.from_missing(
                    {"cluster": cluster},
                    list(self.data.columns),
                    message=f"cluster column '{cluster}' is not in data.",
                    extra_diagnostics={"column": cluster},
                )
            cluster_var = self.data[cluster]
            if design_pos is not None:
                cluster_var = cluster_var.iloc[design_pos]
            if len(cluster_var) != n:
                raise MethodIncompatibility(
                    "cluster length does not match the estimation sample.",
                    diagnostics={"length": int(len(cluster_var)), "nobs": int(n)},
                )
            if cluster_var.isna().any():
                raise MethodIncompatibility(
                    "cluster contains missing labels in the estimation sample.",
                    diagnostics={"column": cluster},
                )
            if len(pd.unique(cluster_var)) < 2:
                raise MethodIncompatibility(
                    "cluster-robust GLM inference requires at least two " "clusters.",
                    diagnostics={"column": cluster},
                )

        # weights_as= is a statement about the weights, read here; it is
        # not an option of the estimator.
        _weights_as = kwargs.pop("weights_as", None)
        # Declared frequency weights that are whole numbers are Stata's
        # [fw=]: N is their sum and a robust variance counts every copy.
        # Fractional ones are importance weights and keep the row count.
        # ``cbind(successes, failures)`` has already turned its trials into
        # weights, so the declaration no longer describes ``w`` there.
        _fw = (
            _weights_as == "frequency"
            and w is not None
            and bool(kwargs.pop("_fweight_ok", True))
            and bool(np.array_equal(w, np.round(w)))
        )
        kwargs.pop("_fweight_ok", None)
        if _fw:
            kwargs["frequency"] = True

        # constraints: the reduced design with b0 in the offset
        X_fit, off_fit, restriction = self.X, off, None
        _constraints = kwargs.pop("constraints", None)
        if _constraints is not None:
            from ._glm_extras import restrict

            # Centred always: a constraint such as year = 0.02 puts year * 0.02
            # into the offset, and the search starts far off with the raw year.
            frame = reframe(self.X, "find", CENTRE_ALL)
            restriction = restrict(_constraints, list(self.var_names), frame)
            X_fit = frame.Z @ restriction.N
            off_fit = off + frame.Z @ restriction.b0
            kwargs["null_design"] = (self.X, off)

        # --- estimate ---
        results = self.estimator.estimate(
            y=self.y,
            X=X_fit,
            family=self.family,
            link=self.link,
            robust=robust,
            cluster=cluster_var,
            weights=w,
            offset=off_fit,
            maxiter=maxiter,
            tol=tol,
            **kwargs,
        )
        if restriction is not None:
            from ._glm_extras import unrestrict

            unrestrict(results, restriction, frame)

        # --- marginal effects (AME) ---
        marginal_effects = self._compute_marginal_effects(
            results["params"], self.X, self.link, self.family
        )
        me_series = pd.Series(marginal_effects, index=self.var_names)

        # --- build EconometricResults ---
        params = pd.Series(results["params"], index=self.var_names)
        std_errors = pd.Series(results["std_errors"], index=self.var_names)

        se_label = (
            robust if robust != "nonrobust" else ("cluster" if cluster else "nonrobust")
        )

        model_info = {
            "omitted": collinear_omitted,
            "model_type": "GLM",
            "method": "IRLS (MLE)",
            "family": self.family.name,
            "link": self.link.name,
            "robust": se_label,
            "cluster": cluster,
            "n_clusters": (
                int(pd.unique(cluster_var).size) if cluster_var is not None else None
            ),
            "scale": results.get("scale"),
            "vcov_scale": results.get("vcov_scale"),
            # Observed vs expected information changes the SE on a
            # non-canonical link (Stata glm vs R glm); validation_scope reads it.
            "information": results.get("information"),
            "converged": results["converged"],
            "n_iter": results["n_iter"],
        }
        if _fw:
            # nobs is the sum of the frequencies (Stata e(N)); the arrays
            # in data_info keep one row per row of the data
            model_info["n_rows"] = int(results["n_rows"])
        if w is not None:
            from ..core._agent_summary import note_weight_diagnostics

            _gaussian = self.family.name.lower() in ("gaussian", "normal")
            note_weight_diagnostics(
                model_info,
                w,
                (
                    "cluster"
                    if cluster_var is not None
                    else ("classical" if robust == "nonrobust" else "robust")
                ),
                entry="sp.glm",
                robust_option="robust='robust' (Stata [pw=])",
                classical_reading=(
                    "analytic weights (Stata [aw=])"
                    if _gaussian
                    else "frequency weights (Stata [fw=])"
                ),
                classical_assumption=(
                    "precisions (error variance proportional to 1 / w)"
                    if _gaussian
                    else "frequencies (each row standing for w identical "
                    "observations)"
                ),
                cluster_keys=(
                    np.asarray(cluster_var)
                    if cluster_var is not None and len(cluster_var) == len(w)
                    else None
                ),
                cluster=cluster,
                weights_as=_weights_as,
            )
        # Picklable design recipe for postestimation (sp.margins rebuilds
        # the design, incl. C() factors and I() transforms, from it).
        if self.formula is not None:
            model_info["formula"] = self.formula
        for _key, _spec in (
            ("offset", offset),
            ("exposure", exposure),
            ("weights", weights),
        ):
            if isinstance(_spec, str):
                model_info[_key] = _spec

        data_info = {
            "nobs": results["nobs"],
            "df_model": results["df_model"],
            "df_resid": results["df_resid"],
            # z / chi2 inference, as Stata's glm (default and robust vce).
            "inference": "z",
            "dependent_var": self.dependent_var,
            "fitted_values": results["fitted_values"],
            "residuals": results["residuals"],
            "pearson_residuals": results["pearson_residuals"],
            "deviance_residuals": results["deviance_residuals"],
            "X": self.X,
            "y": self.y,
            "var_cov": results["var_cov"],
            "var_names": self.var_names,
            "marginal_effects": me_series,
            "family_obj": self.family,
            "link_obj": self.link,
        }
        if design_index is not None and len(design_index) == len(self.y):
            # labels of the rows the fit used (e(sample)), in fit order
            data_info["sample_index"] = design_index
        if self._design_info is not None and self.data is not None:
            from ..postestimation._design import fitted_factor_levels

            # for predict(): which values of each factor the fit saw
            seen = fitted_factor_levels(self._design_info, self.data.columns)
            if seen:
                data_info["factor_levels"] = seen

        diagnostics = {
            "Deviance": results["deviance"],
            "Null deviance": results["null_deviance"],
            "Pearson chi2": results["pearson_chi2"],
            "Dispersion": results["dispersion"],
            "Log-Likelihood": results["log_likelihood"],
            "Log-Likelihood (null)": results["log_likelihood_null"],
            "AIC": results["aic"],
            "BIC": results["bic"],
            "Pseudo R-squared": results["pseudo_r2"],
        }

        if results.get("log_likelihood_unit") is not None:
            model_info["ll_dispersion1"] = results["log_likelihood_unit"]
        if isinstance(self.family, NegativeBinomial):
            diagnostics["NB alpha"] = self.family.alpha
            model_info["nb_alpha_fixed"] = bool(self.family.fixed)
            if results.get("lnalpha_se") is not None:
                model_info["lnalpha"] = float(np.log(self.family.alpha))
                model_info["lnalpha_se"] = results["lnalpha_se"]
        if self.family.name == "tweedie":
            model_info["tweedie_power"] = diagnostics["Tweedie power"] = float(
                getattr(self.family, "power")
            )
            model_info["tweedie_power_estimated"] = bool(
                getattr(self.family, "estimated", False)
            )
        if robust == "hac":
            model_info["hac_lags"] = results.get("hac_lags")
            model_info["hac_kernel"] = results.get("hac_kernel")
        if restriction is not None:
            model_info["constraints"] = list(restriction.labels)

        model_info["alpha"] = alpha
        # one per fitted row, times the trials of a cbind() outcome: the
        # weights of the likelihood (sp.profile_ci); None without weights
        data_info["fit_weights"] = w
        results_obj = GLMResults(
            params=params,
            std_errors=std_errors,
            model_info=model_info,
            data_info=data_info,
            diagnostics=diagnostics,
        )

        results_obj._prior_weights = w
        self._results = results_obj
        self.is_fitted = True
        return results_obj

    @accepts_frames
    def predict(
        self,
        data: Optional[pd.DataFrame] = None,
        type: str = "response",
        offset: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Generate predictions from the fitted model.

        Parameters
        ----------
        data : pd.DataFrame, optional
            New data for prediction. Uses training data if ``None``.
        type : str
            ``'response'`` (mean), ``'link'`` (linear predictor), or
            ``'variance'`` (variance function evaluated at predicted mu).
        offset : np.ndarray, optional
            Offset for new data.

        Returns
        -------
        np.ndarray
        """
        if not self.is_fitted:
            raise MethodIncompatibility(
                "GLMRegression.predict(): Model must be fitted before prediction.",
                recovery_hint="Call fit() before predict().",
                diagnostics={"is_fitted": False},
            )
        assert self._results is not None  # guaranteed by is_fitted
        valid_types = {"response", "link", "variance"}
        if not isinstance(type, str) or type not in valid_types:
            raise MethodIncompatibility(
                "`type` must be 'response', 'link', or 'variance'; " f"got {type!r}.",
                recovery_hint="Choose one of: response, link, variance.",
                diagnostics={"type": repr(type), "valid": sorted(valid_types)},
            )

        if data is not None:
            if self.formula is None:
                raise MethodIncompatibility(
                    "Out-of-sample prediction requires the model to have been "
                    "fit with a formula (not raw y, X arrays).",
                    recovery_hint=(
                        "Fit GLMRegression with formula=... and data=..., or "
                        "call predict() without new data for in-sample fitted "
                        "values."
                    ),
                    diagnostics={"formula": None},
                )
            if not isinstance(data, pd.DataFrame):
                raise MethodIncompatibility(
                    "Out-of-sample GLM prediction requires a pandas DataFrame.",
                    recovery_hint=(
                        "Pass a DataFrame containing the fitted formula's "
                        "right-hand-side variables."
                    ),
                    diagnostics={"data_type": data.__class__.__name__},
                )
            if self.var_names is None:
                raise MethodIncompatibility(
                    "Model variable names are unavailable; refit the model "
                    "before out-of-sample prediction.",
                    recovery_hint=(
                        "Refit GLMRegression with a formula-backed design before "
                        "calling predict(data=...)."
                    ),
                    diagnostics={"missing_state": "var_names"},
                )

            from patsy import PatsyError, build_design_matrices, dmatrix

            # pandas >= 3.0 string columns are StringDtype, which patsy cannot
            # sniff; coerce to object so prediction rebuilds the same design.
            data = _coerce_string_extension_dtypes(
                data,
                (
                    self._design_info
                    if self._design_info is not None
                    else self.formula.split("~", 1)[1]
                ),
            )

            try:
                if self._design_info is not None:
                    X_new = build_design_matrices(
                        [self._design_info],
                        data,
                        return_type="dataframe",
                    )[0]
                else:
                    from ..core.utils import formula_eval_env, r_formula_idioms

                    rhs = r_formula_idioms(self.formula.split("~", 1)[1].strip())

                    X_new = dmatrix(
                        rhs,
                        data,
                        eval_env=formula_eval_env(),
                        return_type="dataframe",
                    )
            except (PatsyError, KeyError, ValueError) as exc:
                if isinstance(exc, PatsyError):
                    from ..core.utils import raise_if_formula_names_missing

                    raise_if_formula_names_missing(
                        self.formula.split("~", 1)[1],
                        data,
                        exc,
                        context="predict: the prediction design matrix",
                    )
                raise MethodIncompatibility(
                    "GLMRegression.predict(): "
                    "Could not build prediction design matrix from new data.",
                    recovery_hint=(
                        "Check that new data contains the formula regressors "
                        "and only categorical levels seen during model fitting."
                    ),
                    diagnostics={"formula": self.formula, "error": str(exc)},
                ) from exc
            var_names = list(self.var_names)
            missing = [nm for nm in var_names if nm not in X_new.columns]
            if missing:
                raise MethodIncompatibility(
                    f"New data is missing columns produced by the formula: {missing}",
                    recovery_hint=(
                        "Use data compatible with the fitted formula design, "
                        "or refit the model with the desired design."
                    ),
                    diagnostics={"missing_columns": missing},
                )
            X_pred = X_new[var_names].values
        else:
            if self.X is None:
                raise MethodIncompatibility(
                    "Prediction design matrix is unavailable.",
                    recovery_hint="Refit the model before prediction.",
                    diagnostics={"missing_state": "X"},
                )
            X_pred = self.X

        params = np.asarray(self._results.params)
        if X_pred.shape[1] != params.shape[0]:
            raise MethodIncompatibility(
                "Prediction design matrix shape does not match model " "parameters.",
                recovery_hint="Refit the model or pass formula-compatible data.",
                diagnostics={
                    "n_columns": int(X_pred.shape[1]),
                    "n_parameters": int(params.shape[0]),
                },
            )

        eta = X_pred @ params
        if offset is not None:
            try:
                offset_arr = np.asarray(offset, dtype=float).ravel()
            except (TypeError, ValueError) as exc:
                raise MethodIncompatibility(
                    "Prediction offset must be numeric.",
                    recovery_hint="Pass a numeric offset vector aligned to data.",
                    diagnostics={"offset": repr(offset)},
                ) from exc
            if offset_arr.shape[0] == 1 and X_pred.shape[0] != 1:
                offset_arr = np.full(X_pred.shape[0], offset_arr[0], dtype=float)
            if offset_arr.shape[0] != X_pred.shape[0]:
                raise MethodIncompatibility(
                    "Prediction offset length does not match prediction rows.",
                    recovery_hint=(
                        "Pass one offset value for each row in the prediction " "data."
                    ),
                    diagnostics={
                        "offset_length": int(offset_arr.shape[0]),
                        "n_rows": int(X_pred.shape[0]),
                    },
                )
            if not np.isfinite(offset_arr).all():
                raise MethodIncompatibility(
                    "Prediction offset must contain only finite values.",
                    recovery_hint="Drop or impute non-finite offset values.",
                    diagnostics={"offset": repr(offset)},
                )
            eta = eta + offset_arr

        if type == "link":
            return np.asarray(eta, dtype=float)
        mu = self.link.inverse(eta)
        if type == "response":
            return np.asarray(mu, dtype=float)
        if type == "variance":
            return np.asarray(self.family.variance(mu), dtype=float)
        raise MethodIncompatibility(
            "Unknown prediction type.",
            diagnostics={"type": type, "valid": sorted(valid_types)},
        )

    # ------------------------------------------------------------------
    # Marginal effects
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_marginal_effects(
        params: np.ndarray,
        X: np.ndarray,
        link: LinkFunction,
        family: Family,
    ) -> np.ndarray:
        """
        Average Marginal Effects (AME).

        For each covariate j:  AME_j = (1/n) * sum_i [ d mu / d x_j ]_i
        where  d mu / d x_j = beta_j / g'(mu_i)
        """
        eta = X @ params
        mu = link.inverse(eta)
        g_prime = link.deriv(mu)  # d eta / d mu
        # d mu / d eta = 1 / g'(mu)
        dmu_deta = 1.0 / g_prime
        # AME_j = mean( beta_j * dmu_deta )
        ame = params * np.mean(dmu_deta)
        return np.asarray(ame, dtype=float)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@records_call("glm")
@accepts_aliases(vce="robust")
@checks_input("glm", outcome=("formula", "y"))
@records_provenance("sp.glm")
@markout_clusters
def glm(
    formula: Optional[str] = None,
    data: Optional[pd.DataFrame] = None,
    y: Optional[str] = None,
    x: Optional[Union[str, List[str]]] = None,
    family: Any = "gaussian",
    link: Any = None,
    robust: str = "nonrobust",
    cluster: Optional[str] = None,
    weights: Optional[str] = None,
    offset: Optional[str] = None,
    exposure: Optional[str] = None,
    maxiter: int = 100,
    tol: float = 1e-8,
    alpha: float = 0.05,
    information: str = "observed",
    scale: Optional[Union[str, float]] = None,
    weights_as: Optional[str] = None,
    *,
    missing: MissingPolicy = "drop",
    lags: Optional[int] = None,
    nb_alpha: Optional[float] = None,
    hac_kernel: Optional[str] = None,
    tweedie_power: Optional[float] = None,
    constraints: Optional[Union[str, Sequence[str]]] = None,
    crit_dist: Optional[str] = None,
) -> EconometricResults:
    """
    Fit a Generalized Linear Model.

    Provides a Stata-like interface for GLM estimation with IRLS,
    supporting robust and clustered standard errors.

    Parameters
    ----------
    formula : str, optional
        Model formula (e.g. ``"y ~ x1 + x2"``). With
        ``family="binomial"`` the outcome may be grouped counts written
        the R way, ``"cbind(successes, failures) ~ x"``: the share of
        successes is fitted with the number of trials as weight.
        ``weights=`` there are frequency weights on the groups (Stata
        ``glm s x [fw=w], family(binomial n)``), multiplied into the
        trials; only the model-based variance is offered with them.
        Coefficients, standard errors and deviance are those of the
        binomial model; the reported log-likelihood is that of the
        ungrouped 0 / 1 data and omits the binomial coefficients, a
        constant that cancels in likelihood-ratio tests.
    data : pd.DataFrame, optional
        Data frame containing the variables.
    y : str, optional
        Name of the dependent variable (alternative to formula).
    x : list of str, optional
        Names of independent variables (alternative to formula).
    family : str or Family, default ``"gaussian"``
        Distribution family. One of ``"gaussian"``, ``"binomial"``,
        ``"poisson"``, ``"gamma"``, ``"inverse_gaussian"``,
        ``"negative_binomial"``, ``"tweedie"`` (variance ``phi mu^p``, see
        ``tweedie_power=``; default link log), or an object from
        :func:`statspai.custom_family`. ``"quasipoisson"`` and
        ``"quasibinomial"`` (R's names) fit the Poisson / binomial mean
        model with ``scale="x2"``: same coefficients, standard errors
        multiplied by the square root of the Pearson dispersion, so
        overdispersed counts do not produce overconfident intervals.
    link : str, LinkFunction or None
        Link function, by name or from :func:`statspai.custom_link`. If
        ``None`` the canonical link for the chosen
        family is used (for ``"inverse_gaussian"`` that is ``1 / mu^2``,
        ``"power(-2)"``; through 1.47 it was ``1 / mu``). Options:
        ``"identity"``, ``"log"``, ``"logit"``, ``"probit"``,
        ``"inverse"``, ``"cloglog"``, ``"loglog"`` (``mu = exp(-exp(-eta))``,
        Stata ``link(loglog)``), ``"cauchit"``, ``"sqrt"``,
        ``"power(p)"`` (``eta = mu**p``; Stata ``link(power p)``, also
        written ``"power p"``; ``"1/mu^2"`` is ``"power(-2)"``),
        ``"nbinomial"`` (``eta = log(alpha mu / (1 + alpha mu))``, the
        canonical negative binomial link), and for a
        binary outcome ``"robit(dof)"``: a Student-t link with ``dof``
        degrees of freedom (``"robit"`` alone is 7), robust to isolated
        outcomes the index predicts badly; ``"robit(dof,unit)"`` scales
        the latent error to variance one.
    robust : str, default ``"nonrobust"``
        Standard-error type (``"nonrobust"``, ``"robust"``,
        ``"hc0"``-``"hc3"``, ``"hac"``, ``"opg"``). ``"opg"`` is Stata's
        ``vce(opg)``: ``(N - 1) / N`` times the inverse outer product of
        the scores, times the squared dispersion for the Gaussian, gamma
        and inverse-Gaussian families (not with ``cluster=`` or
        ``weights=``). ``"hac"`` is the Newey-West variance over the rows
        in data order (sort them by time first); Stata's
        ``"hac nwest L"``, ``"hac gallant L"`` and ``"hac anderson L"``
        spellings set the kernel and the lags too.
    cluster : str, optional
        Variable name for clustered standard errors.
    weights : str, optional
        Variable name for observation weights. Alone they are frequency
        weights (Stata ``[fw=]`` / ``[iw=]``), or analytic weights
        (``[aw=]``) for the gaussian family; for sampling weights say so
        with ``weights_as='sampling'``.
    weights_as : {'analytic', 'frequency', 'sampling'}, optional
        What the weights are. The model-based reading is ``'analytic'``
        for ``family='gaussian'`` and ``'frequency'`` for every other
        family; the other of the two is refused. ``'frequency'`` with
        whole-number weights is Stata's ``[fw=]`` in full, the fit on the
        data with every row repeated ``w`` times: ``nobs`` is the sum of
        the weights (the row count is ``model_info['n_rows']``), the
        residual degrees of freedom and BIC use it, and ``robust=`` /
        ``cluster=`` give the variance of the expanded rows; with
        fractional weights it is ``[iw=]``, which keeps the row count and
        the weighted-score sandwich. ``'sampling'`` (Stata
        ``[pw=]``) gives the same coefficients with the robust variance,
        unless ``robust=`` or ``cluster=`` asks for another. Saying which
        also silences the warning about dispersed weights under the
        model-based variance.
    offset : str, optional
        Variable name for offset.
    exposure : str, optional
        Variable name for exposure (``log(exposure)`` is added as offset).
    maxiter : int, default 100
        Maximum number of IRLS iterations.
    tol : float, default 1e-8
        Convergence tolerance on the relative change in deviance.
    alpha : float, default 0.05
        Significance level for confidence intervals.
    information : {'observed', 'expected'}, default 'observed'
        Information matrix used as the variance bread. ``'observed'`` is
        Stata's ``glm`` default ``vce(oim)`` (and the bread of its robust /
        cluster sandwiches); ``'expected'`` is the IRLS Fisher information
        that R's ``glm`` reports. They coincide for canonical links (logit
        binomial, log Poisson, identity Gaussian) and differ otherwise.
        ``robust="hc2"`` / ``"hc3"`` always use the expected information,
        the one their leverages belong to (R ``sandwich::vcovHC``).
    scale : {'x2', 'dev'} or float, optional
        Factor on the model-based covariance matrix. By default the
        binomial and Poisson families use 1, the variance their likelihood
        implies, and the Gaussian, gamma and inverse-Gaussian families use
        the Pearson chi-squared over the residual degrees of freedom, as R
        ``summary.glm`` and Stata ``glm`` do (through 1.39.3 the gamma and
        inverse-Gaussian families used the deviance; ``scale='dev'`` gives
        that back). Stata's default standard errors are these with the
        observed information, which is the default here; R's use the
        expected information, ``information='expected'``. The two differ
        only for a non-canonical link.
        ``'x2'`` estimates it by the Pearson chi-squared over the
        residual degrees of freedom and ``'dev'`` by the deviance over
        them (Stata ``glm, scale(x2)`` / ``scale(dev)``). With
        ``family='poisson'``, ``scale='x2'`` is the quasi-Poisson
        covariance: standard errors are multiplied by the square root of
        the estimated dispersion, the coefficients are unchanged. It
        cannot be combined with a robust or clustered covariance, which
        does not rely on the variance function at all.
    missing : {'drop', 'raise'} or dict, default 'drop'
        Rows with a missing value in a column the call uses (outcome,
        regressors, weights, cluster). ``'drop'`` deletes them listwise and
        reports the count; ``'raise'`` refuses the data with a
        ``DataInsufficient`` that names each column and its count.
        A dict sets the rule per role, e.g. ``{'response': 'raise',
        'predictors': 'drop'}``: ``'response'`` is the outcome,
        ``'predictors'`` every other column the call uses (weights and
        cluster included), and a role left out is ``'drop'``.
    lags : int, optional
        Number of lags of the Newey-West variance (``robust='hac'``;
        Stata ``vce(hac nwest L)``). Default ``floor(4 (n / 100)^(2/9))``;
        note that Stata's ``vce(hac nwest)`` without a number uses
        ``N - 2``. Refused with any other ``robust=``.
    nb_alpha : float, optional
        Known ``alpha`` of ``family='negative_binomial'`` (variance
        ``mu + alpha mu^2``; Stata ``family(nbinomial #)``). By default
        ``alpha`` is estimated jointly with the coefficients by maximum
        likelihood (Stata ``family(nbinomial ml)``, the ``nbreg``
        estimates). With ``link='nbinomial'`` the standard errors are then
        those of the joint fit and ``model_info['lnalpha_se']`` is given;
        Stata's ``glm, family(nbinomial ml) link(nbinomial)`` holds the
        ``alpha`` of a log-link ``nbreg`` fixed, which ``nb_alpha=`` with
        that value reproduces.
    hac_kernel : {'bartlett', 'parzen', 'qs'}, optional
        Kernel of ``robust='hac'``: Newey-West (Stata ``nwest``, the
        default), Gallant (``gallant``) or Andrews' quadratic spectral
        (``anderson``), whose weights do not end at ``lags``.
    tweedie_power : float, optional
        Power ``p`` of ``family='tweedie'``: 1 is the Poisson variance, 2
        the gamma, 3 the inverse Gaussian, and between 1 and 2 the outcome
        has an atom at zero. By default ``p`` is chosen in (1, 2) by
        maximum profile likelihood; the standard errors take it as known.
    constraints : str or list of str, optional
        Linear constraints on the coefficients, in the grammar of
        ``sp.test``: ``"x1 = x2"``, ``["x1 = 0.4", "x2 + x3 = 1"]`` (Stata
        ``constraint`` / ``glm, constraints()``). The residual degrees of
        freedom count the free coefficients; a coefficient fixed by the
        constraints has standard error 0.
    crit_dist : {'normal', 't'}, optional
        Reference distribution of the p-values and limits. ``'normal'``
        (default) is Stata's ``glm``, whatever the family. ``'t'`` is t with
        ``N - K`` degrees of freedom, R's ``summary.glm`` for the families
        whose dispersion is estimated (gaussian, gamma, inverse gaussian,
        quasi), and ``G - 1`` with ``cluster=``.

    Returns
    -------
    EconometricResults
        Fitted model results with coefficients, standard errors,
        diagnostics, and marginal effects.

    Notes
    -----
    For families with an estimated dispersion (``gamma``, ``gaussian``,
    ``inverse_gaussian``) the log-likelihood behind ``aic`` / ``bic`` is
    evaluated at R's dispersion estimate, the deviance over ``n`` (over
    the sum of the weights for gamma and inverse Gaussian), as R
    ``logLik`` does; for the Gaussian family this is the
    maximum-likelihood variance and Stata ``glm`` reports the same value.
    Through 1.47 it used the deviance over ``n - k``. For gamma and
    inverse Gaussian Stata ``glm`` evaluates it at dispersion 1, so the
    information criteria differ while coefficients and standard errors
    agree. ``sp.estat(result, "ic", version="stata")`` returns Stata's
    (``estat ic``: ``ll``, ``AIC``, ``BIC``), and
    ``model_info["ll_dispersion1"]`` holds that log-likelihood (no
    weights, or ``weights_as="frequency"``). The header of Stata ``glm``
    prints the AIC divided by N. ``aic`` / ``bic`` count the
    ``k`` coefficients only (R adds one for the dispersion).

    The null deviance and the null log-likelihood are those of R
    ``glm``'s null model: the offset (``offset=`` / ``exposure=``) plus an
    intercept when the model has a constant, and ``linkinv(offset)``
    without one (``linkinv(0)`` with no offset). Through 1.47 they ignored
    the offset, and a model without a constant used ``mean(y)``.

    The Gaussian family treats the scale as a nuisance: ``Dispersion`` is
    the residual mean square over ``n - k`` and no standard error is
    reported for it. For the maximum-likelihood ``ln(sigma)`` with its
    (robust) standard error, as Stata ``ml model lf`` with a ``/lnsigma``
    equation reports it, fit the normal likelihood with ``sp.mle``
    (``vce='robust'``), parameterised by the coefficients and
    ``ln(sigma)``.

    IRLS halves a step that takes the linear predictor out of the domain
    of the link (a negative ``eta`` under ``sqrt`` or ``power(p)``) or the
    mean out of the support of the family, as R ``glm.fit`` does; if no
    halving helps, ``ConvergenceFailure`` is raised.

    Examples
    --------
    Build a small frame with a binary, a count, and a positive outcome:

    >>> import statspai as sp
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> n = 400
    >>> x1 = rng.normal(0, 1, n)
    >>> x2 = rng.normal(0, 1, n)
    >>> admit = (rng.uniform(size=n)
    ...          < 1 / (1 + np.exp(-(0.5 * x1 + 0.3 * x2)))).astype(int)
    >>> counts = rng.poisson(np.exp(0.2 + 0.3 * x1 + 0.1 * x2))
    >>> cost = rng.gamma(2.0, np.exp(0.5 + 0.2 * x1))
    >>> df = pd.DataFrame({'admit': admit, 'counts': counts,
    ...                    'cost': cost, 'x1': x1, 'x2': x2})

    Logistic regression:

    >>> res = sp.glm("admit ~ x1 + x2", data=df, family="binomial")
    >>> sorted(res.params.index)
    ['Intercept', 'x1', 'x2']

    Poisson with robust (HC1) standard errors:

    >>> res = sp.glm("counts ~ x1 + x2", data=df, family="poisson",
    ...              robust="hc1")
    >>> bool(np.isfinite(res.params['x1']))
    True

    Negative binomial:

    >>> res = sp.glm("counts ~ x1 + x2", data=df,
    ...              family="negative_binomial")
    >>> bool(np.isfinite(res.params['x1']))
    True

    Gamma with a log link:

    >>> res = sp.glm("cost ~ x1 + x2", data=df, family="gamma", link="log")
    >>> bool(np.isfinite(res.params['x1']))
    True

    A robit (Student-t link) fit of the binary outcome:

    >>> res = sp.glm("admit ~ x1 + x2", data=df, family="binomial",
    ...              link="robit(4)")
    >>> bool(res.params['x1'] > 0)
    True

    Equal slopes, and the leverage and Cook's distance of every row:

    >>> res = sp.glm("counts ~ x1 + x2", data=df, family="poisson",
    ...              constraints="x1 = x2")
    >>> bool(abs(res.params['x1'] - res.params['x2']) < 1e-12)
    True
    >>> list(res.influence().columns)[:2]
    ['hat', 'pearson']

    Notes
    -----
    A regressor that is an exact linear combination of earlier ones (all
    the indicators of a category next to the constant, a duplicated
    column) has no maximum-likelihood coefficient. It is omitted with a
    note, the later member of the dependent set going first as in Stata,
    and listed in ``result.model_info["omitted"]``. With a binary outcome
    a ``ConvergenceWarning`` is raised when the outcome is separated by
    the linear index.

    The identity, power and (for a binary outcome) log links let a fitted
    mean leave the range of the family. Steps are shortened to stay inside.
    When the likelihood rises up to the edge there is no maximum to report:
    a ``ConvergenceWarning`` says so, and the numbers returned are only the
    last point inside.

    References
    ----------
    liu2004robit, gelman2020regression, dunn2005series (Tweedie),
    wedderburn1974quasi (user-defined variance)
    """
    # Handle y/x style specification
    if data is not None:
        data = _require_dataframe(data, "data")
    if formula is None and y is not None and x is not None and data is not None:
        y = _require_string(y, "y")
        x_terms = _coerce_column_list(x, "x")
        formula = f"{y} ~ {' + '.join(x_terms)}"

    if formula is None or data is None:
        raise MethodIncompatibility(
            "Must provide (formula, data) or (y, x, data).",
            recovery_hint=(
                "Pass a Patsy formula and DataFrame, or pass y/x column "
                "names with data."
            ),
            diagnostics={
                "has_formula": formula is not None,
                "has_data": data is not None,
                "has_y": y is not None,
                "has_x": x is not None,
            },
        )

    from ..core._agent_summary import resolve_weights_as
    from ..core._reference_dist import pick_crit_dist

    dist = pick_crit_dist(
        crit_dist,
        function="glm",
        default="normal",
        t_rule="N - K, or G - 1 with clustered standard errors",
    )

    weights_as = resolve_weights_as(
        weights_as,
        has_weights=weights is not None,
        native=(
            "analytic" if str(family).lower() in ("gaussian", "normal") else "frequency"
        ),
        entry=f"sp.glm(family={str(family)!r})",
    )
    if (
        weights_as == "sampling"
        and cluster is None
        and str(robust).lower() == "nonrobust"
    ):
        robust = "robust"

    grouped = _CBIND_LHS.match(formula) if isinstance(formula, str) else None
    if grouped is not None and data is not None:
        formula, data, weights = _grouped_binomial(
            grouped, formula, data, family, weights, robust, cluster
        )

    quasi = str(family).lower().replace("-", "").replace("_", "")
    if quasi in ("quasipoisson", "quasibinomial"):
        # R's spelling of "same mean model, dispersion estimated from the
        # Pearson statistic"; the coefficients are those of the base family.
        family = quasi[len("quasi") :]
        if scale is None and robust == "nonrobust" and cluster is None:
            scale = "x2"

    model = GLMRegression(
        formula=formula,
        data=data,
        family=family,
        link=link,
        nb_alpha=nb_alpha,
        tweedie_power=tweedie_power,
    )
    fitted = model.fit(
        lags=lags,
        _fweight_ok=grouped is None,
        robust=robust,
        cluster=cluster,
        weights_as=weights_as,
        weights=weights,
        offset=offset,
        exposure=exposure,
        maxiter=maxiter,
        tol=tol,
        alpha=alpha,
        information=information,
        scale=scale,
        hac_kernel=hac_kernel,
        constraints=constraints,
    )
    if grouped is not None and data is not None:
        trials_fw = data["_group_fw"] if "_group_fw" in data else 1.0
        setattr(fitted, "_grouped_fw", trials_fw)
    if grouped is not None and data is not None and "_group_fw" in data.columns:
        _frequency_group_count(fitted, data)
    if dist == "t":
        n_clusters = fitted.model_info.get("n_clusters")
        if n_clusters:
            fitted.data_info["df_inference"] = float(n_clusters) - 1.0
        fitted.data_info["inference"] = "t"
        fitted._compute_statistics()
    return fitted


def _frequency_group_count(fitted: Any, frame: pd.DataFrame) -> None:
    """``nobs`` of a grouped binomial fit with frequency weights on the
    groups: the number of groups they stand for (Stata ``e(N)`` after
    ``glm s x [fw=w], family(binomial n)``); the row count goes to
    ``model_info['n_rows']``."""
    idx = fitted.data_info.get("sample_index")
    fw = frame["_group_fw"]
    total = float(fw.loc[idx].sum()) if idx is not None else float(fw.sum())
    n_rows = fitted.data_info.get("nobs")
    k = len(fitted.params)
    fitted.model_info["n_rows"] = n_rows
    fitted.data_info["nobs"] = int(round(total)) if total == round(total) else total
    fitted.data_info["df_resid"] = total - k
