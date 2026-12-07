"""
Multilevel / mixed-effects models.

Exports
-------
mixed, MixedResult                 Linear mixed effects (Gaussian response)
meglm, melogit, mepoisson,
menbreg, megamma, meologit,
MEGLMResult                        Generalised linear mixed models via
                                   Laplace approximation or adaptive
                                   Gauss-Hermite quadrature (``nAGQ``).
icc                                Intra-class correlation with 95% CI
lrtest                             Likelihood-ratio test between two fitted
                                   mixed models (with chi-bar² boundary
                                   correction when variance components are
                                   being tested)
"""

from ._glmm_links import mecloglog, meoprobit, meprobit
from ._ordinal import meologit
from ._xtpoisson_re import xtpoisson
from .comparison import lrtest
from .diagnostics import icc
from .glmm import MEGLMResult, megamma, meglm, melogit, menbreg, mepoisson
from .lmm import MixedResult, mixed

__all__ = [
    "mixed",
    "MixedResult",
    "meglm",
    "melogit",
    "mepoisson",
    "menbreg",
    "megamma",
    "meologit",
    "meprobit",
    "mecloglog",
    "meoprobit",
    "xtpoisson",
    "MEGLMResult",
    "icc",
    "lrtest",
]
