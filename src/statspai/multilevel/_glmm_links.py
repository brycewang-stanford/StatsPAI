"""
Binomial GLMM families with probit and complementary log-log links.

``meglm(family="binomial", link="probit" | "cloglog")`` (Stata
``meprobit`` / ``mecloglog``).  The GLMM kernels call the family through
``mu = inv_link(eta)`` followed by the score / weight / log density of
``mu``.  For these two links the tails of ``mu`` cannot be represented
accurately near 0 and 1, so the families carry the linear predictor
itself through that slot: ``inv_link`` is the identity and every other
method reads its ``mu`` argument as ``eta``.  :meth:`mean` returns the
probability for predictions.

With ``y`` successes out of ``w`` trials:

* probit, ``lambda(x) = phi(x) / Phi(x)``:
  score ``y lambda(eta) - (w - y) lambda(-eta)``; observed information
  ``y lambda(eta)(eta + lambda(eta)) + (w - y) lambda(-eta)(lambda(-eta) - eta)``;
  Fisher weight ``w phi^2 / (Phi (1 - Phi))``.
* cloglog, ``a = exp(eta)``, ``mu = 1 - exp(-a)``:
  score ``y a / expm1(a) - (w - y) a``; observed information
  ``(w - y) a - y a (expm1(a) - a e^a) / expm1(a)^2``; Fisher weight
  ``w a^2 / expm1(a)``.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy import special

from ..exceptions import MethodIncompatibility
from ._formula import formula_interface
from .glmm import _Family

__all__ = [
    "BINOMIAL_LINKS",
    "binomial_link_family",
    "meprobit",
    "mecloglog",
    "meoprobit",
]

BINOMIAL_LINKS = ("logit", "probit", "cloglog")


def _log_coef(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)
    if np.all(w == 1.0):
        # Bernoulli (0 <= y <= w is checked upstream): log C(1, y) = 0
        # exactly; skipping three gammaln calls halves the cost of the
        # likelihood in the quadrature loops.
        return np.zeros(np.broadcast(y, w).shape)
    return np.asarray(
        special.gammaln(w + 1.0)
        - special.gammaln(y + 1.0)
        - special.gammaln(w - y + 1.0)
    )


def _mills(x: np.ndarray) -> np.ndarray:
    """``phi(x) / Phi(x)`` on the log scale; asymptotic series far left."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    far = x < -30.0
    xn = x[~far]
    out[~far] = np.exp(-0.5 * xn * xn - 0.5 * np.log(2 * np.pi) - special.log_ndtr(xn))
    xf = x[far]
    out[far] = -xf / (1.0 - 1.0 / xf**2 + 3.0 / xf**4)
    return out


class _BinomialProbit(_Family):
    name = "binomial"
    link = "probit"

    @staticmethod
    def inv_link(eta: np.ndarray) -> np.ndarray:
        return np.asarray(eta, dtype=float)

    @staticmethod
    def mean(eta: np.ndarray) -> np.ndarray:
        return np.asarray(special.ndtr(eta))

    @staticmethod
    def irls_weight(
        mu: np.ndarray, w: np.ndarray, dispersion: Optional[float]
    ) -> np.ndarray:
        eta = np.asarray(mu, dtype=float)
        # phi^2 / (Phi (1 - Phi)) = lambda(eta) * lambda(-eta)
        return np.asarray(w * _mills(eta) * _mills(-eta))

    @staticmethod
    def score_eta(
        y: np.ndarray, mu: np.ndarray, w: np.ndarray, dispersion: Optional[float]
    ) -> np.ndarray:
        eta = np.asarray(mu, dtype=float)
        return np.asarray(y * _mills(eta) - (w - y) * _mills(-eta))

    @classmethod
    def obs_weight(
        cls, y: np.ndarray, mu: np.ndarray, w: np.ndarray, dispersion: Optional[float]
    ) -> np.ndarray:
        eta = np.asarray(mu, dtype=float)
        lp, lm = _mills(eta), _mills(-eta)
        return np.asarray(y * lp * (eta + lp) + (w - y) * lm * (lm - eta))

    @staticmethod
    def log_lik_vec(
        y: np.ndarray, mu: np.ndarray, w: np.ndarray, dispersion: Optional[float]
    ) -> np.ndarray:
        eta = np.asarray(mu, dtype=float)
        return np.asarray(
            _log_coef(y, w)
            + y * special.log_ndtr(eta)
            + (w - y) * special.log_ndtr(-eta)
        )


class _BinomialCloglog(_Family):
    name = "binomial"
    link = "cloglog"

    @staticmethod
    def inv_link(eta: np.ndarray) -> np.ndarray:
        return np.asarray(eta, dtype=float)

    @staticmethod
    def mean(eta: np.ndarray) -> np.ndarray:
        return np.asarray(-np.expm1(-np.exp(np.clip(eta, -700.0, 30.0))))

    @staticmethod
    def _a(mu: np.ndarray) -> np.ndarray:
        mu = np.asarray(mu, dtype=float)
        return np.asarray(np.exp(np.minimum(np.maximum(mu, -700.0), 30.0)))

    @classmethod
    def irls_weight(
        cls, mu: np.ndarray, w: np.ndarray, dispersion: Optional[float]
    ) -> np.ndarray:
        a = cls._a(mu)
        return np.asarray(w * a * (a / np.expm1(a)))

    @classmethod
    def score_eta(
        cls, y: np.ndarray, mu: np.ndarray, w: np.ndarray, dispersion: Optional[float]
    ) -> np.ndarray:
        a = cls._a(mu)
        with np.errstate(over="ignore"):  # a / expm1(a) -> 0 for a > 709
            return np.asarray(y * (a / np.expm1(a)) - (w - y) * a)

    @classmethod
    def obs_weight(
        cls, y: np.ndarray, mu: np.ndarray, w: np.ndarray, dispersion: Optional[float]
    ) -> np.ndarray:
        a = cls._a(mu)
        with np.errstate(over="ignore"):  # em = inf -> g = dg = 0 for a > 709
            em = np.expm1(a)
        g = a / em  # a / (e^a - 1)
        # d/d eta of g = a g'(a), g'(a) = (em - a e^a) / em^2 = g/a - g (1 + 1/em)
        dg = g - g * a * (1.0 + 1.0 / em)
        return np.asarray((w - y) * a - y * dg)

    @classmethod
    def log_lik_vec(
        cls, y: np.ndarray, mu: np.ndarray, w: np.ndarray, dispersion: Optional[float]
    ) -> np.ndarray:
        a = cls._a(mu)
        log_mu = np.log(-np.expm1(-a))
        return np.asarray(_log_coef(y, w) + y * log_mu - (w - y) * a)


def binomial_link_family(link: str) -> _Family:
    """The binomial family object for ``link`` (probit or cloglog)."""
    if link == "probit":
        return _BinomialProbit()
    if link == "cloglog":
        return _BinomialCloglog()
    raise MethodIncompatibility(f"binomial_link_family: unsupported link {link!r}")


# ---------------------------------------------------------------------------
# Stata-named entry points
# ---------------------------------------------------------------------------


@formula_interface
def meprobit(
    data: pd.DataFrame,
    y: str,
    x_fixed: Optional[Sequence[str]] = None,
    group: Union[str, Sequence[str], None] = None,
    x_random: Optional[Sequence[str]] = None,
    trials: Optional[str] = None,
    nAGQ: int = 1,
    **kw: Any,
) -> Any:
    """Random-effects probit regression (Stata ``meprobit``).

    ``sp.meglm(..., family="binomial", link="probit")``.  ``nAGQ=1``
    (default) is the Laplace approximation (Stata ``intmethod(laplace)``);
    ``nAGQ=k`` is mode-curvature adaptive quadrature; Stata's default is
    ``nAGQ=7, intmethod="mvaghermite"``.

    Parameters
    ----------
    data : DataFrame
        Long-format data.
    y : str
        Binary outcome (successes when ``trials`` is given), or an lme4
        formula ``"y ~ x + (1 | g)"`` in place of ``x_fixed``, ``group``
        and ``x_random`` (see :func:`mixed`).
    x_fixed : list of str
        Fixed-effect regressors; an intercept is added.
    group : str or list of str
        Grouping column, or nested levels outermost first.
    x_random : list of str, optional
        Random slopes (innermost level when ``group`` is a list).
    trials : str, optional
        Column of binomial trial counts.
    nAGQ : int, default 1
        Quadrature points per random effect; 1 is the Laplace
        approximation.
    **kw
        Passed to :func:`meglm` (``vce``, ``cluster``, ``crossed``,
        ``cov_type``, ``noconstant``, ``offset``, ``maxiter``, ``tol``,
        ``alpha``, ``intmethod``).

    Returns
    -------
    MEGLMResult

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> g = np.repeat(np.arange(30), 10)
    >>> x = rng.normal(size=300)
    >>> u = rng.normal(0, 0.6, 30)[g]
    >>> y = (0.2 + 0.7 * x + u + rng.normal(size=300) > 0).astype(float)
    >>> df = pd.DataFrame({"y": y, "x": x, "gid": g})
    >>> res = sp.meprobit(df, "y", ["x"], "gid")
    >>> res.link
    'probit'
    """
    from .glmm import meglm

    return meglm(
        data,
        y,
        x_fixed,
        group,
        family="binomial",
        x_random=x_random,
        trials=trials,
        nAGQ=nAGQ,
        link="probit",
        **kw,
    )


@formula_interface
def mecloglog(
    data: pd.DataFrame,
    y: str,
    x_fixed: Optional[Sequence[str]] = None,
    group: Union[str, Sequence[str], None] = None,
    x_random: Optional[Sequence[str]] = None,
    trials: Optional[str] = None,
    nAGQ: int = 1,
    **kw: Any,
) -> Any:
    """Random-effects complementary log-log regression (Stata ``mecloglog``).

    ``sp.meglm(..., family="binomial", link="cloglog")``: the discrete-time
    proportional-hazards model with a frailty; ``exp(b)`` are hazard
    ratios (Stata ``eform``).

    Parameters
    ----------
    data : DataFrame
        Long-format data.
    y : str
        Binary outcome (successes when ``trials`` is given), or an lme4
        formula ``"y ~ x + (1 | g)"`` in place of ``x_fixed``, ``group``
        and ``x_random`` (see :func:`mixed`).
    x_fixed : list of str
        Fixed-effect regressors; an intercept is added.
    group : str or list of str
        Grouping column, or nested levels outermost first.
    x_random : list of str, optional
        Random slopes (innermost level when ``group`` is a list).
    trials : str, optional
        Column of binomial trial counts.
    nAGQ : int, default 1
        Quadrature points per random effect; 1 is the Laplace
        approximation.
    **kw
        Passed to :func:`meglm` (``vce``, ``cluster``, ``crossed``,
        ``cov_type``, ``noconstant``, ``offset``, ``maxiter``, ``tol``,
        ``alpha``, ``intmethod``).

    Returns
    -------
    MEGLMResult

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(1)
    >>> g = np.repeat(np.arange(30), 10)
    >>> x = rng.normal(size=300)
    >>> u = rng.normal(0, 0.5, 30)[g]
    >>> p = 1.0 - np.exp(-np.exp(-1.0 + 0.5 * x + u))
    >>> y = (rng.uniform(size=300) < p).astype(float)
    >>> df = pd.DataFrame({"y": y, "x": x, "gid": g})
    >>> res = sp.mecloglog(df, "y", ["x"], "gid")
    >>> res.link
    'cloglog'
    """
    from .glmm import meglm

    return meglm(
        data,
        y,
        x_fixed,
        group,
        family="binomial",
        x_random=x_random,
        trials=trials,
        nAGQ=nAGQ,
        link="cloglog",
        **kw,
    )


@formula_interface
def meoprobit(
    data: pd.DataFrame,
    y: str,
    x_fixed: Optional[Sequence[str]] = None,
    group: Union[str, Sequence[str], None] = None,
    x_random: Optional[Sequence[str]] = None,
    nAGQ: int = 1,
    **kw: Any,
) -> Any:
    """Random-effects ordered probit (Stata ``meoprobit``).

    ``sp.meologit(..., link="probit")``: thresholds and coefficients on the
    standard-normal latent scale, R ``ordinal::clmm(link = "probit")``.

    Parameters
    ----------
    data : DataFrame
        Long-format data.
    y : str
        Ordered outcome (numeric codes or an ordered categorical), or an
        lme4 formula (see :func:`mixed`).
    x_fixed : list of str
        Regressors (no intercept: the thresholds take its place).
    group : str
        Grouping column, or nested levels outermost first.
    x_random : list of str, optional
        Random slopes.
    nAGQ : int, default 1
        Quadrature points per random effect; 1 is the Laplace
        approximation.
    **kw
        Passed to :func:`meologit` (``vce``, ``cluster``, ``crossed``,
        ``scale_covariates``, ``threshold_covariates``, ``cov_type``,
        ``noconstant``, ``offset``, ``maxiter``, ``tol``, ``alpha``,
        ``curvature``, ``intmethod``).

    Returns
    -------
    MEGLMResult
        With ``thresholds`` / ``thresholds_se``.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statspai as sp
    >>> rng = np.random.default_rng(0)
    >>> g = np.repeat(np.arange(25), 12)
    >>> x = rng.normal(size=300)
    >>> latent = 0.8 * x + rng.normal(0, 0.5, 25)[g] + rng.normal(size=300)
    >>> y = 1 + (latent > -0.5).astype(int) + (latent > 0.7).astype(int)
    >>> df = pd.DataFrame({"y": y, "x": x, "gid": g})
    >>> res = sp.meoprobit(df, "y", ["x"], "gid")
    >>> res.link
    'probit'
    """
    from ._ordinal import meologit

    return meologit(
        data, y, x_fixed, group, x_random=x_random, nAGQ=nAGQ, link="probit", **kw
    )
