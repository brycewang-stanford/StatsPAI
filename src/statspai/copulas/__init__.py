"""Copulas: families, sampling, estimation and tail dependence.

* :func:`copula` -- a Gaussian, t, Clayton, Gumbel, Frank or Joe copula (or a
  mixture of them) with density, distribution function, draws, Kendall's tau
  and tail dependence.
* :func:`copula_fit` -- maximum pseudo-likelihood, maximum likelihood,
  inference for margins, inversion of Kendall's tau or Spearman's rho.
* :func:`tail_dependence` -- nonparametric tail-dependence coefficients.
* :func:`pseudo_observations` -- ranks divided by ``n + 1``.
"""

from .fit import CopulaFitResult, copula_fit, pseudo_observations
from .model import CopulaModel, copula
from .tail import tail_dependence

__all__ = [
    "copula",
    "copula_fit",
    "tail_dependence",
    "pseudo_observations",
    "CopulaModel",
    "CopulaFitResult",
]
