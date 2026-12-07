"""
Regression module initialization
"""

from ._dispersion_test import dispersiontest
from ._zero_inflation_check import check_zeroinflation
from .count import nbreg, poisson, ppmlhdfe, xtnbreg
from .glm import GLMEstimator, GLMRegression, glm
from .gologit import gologit
from .heckman import heckman
from .heckprobit import heckprobit
from .hetregress import hetprobit, hetregress
from .intreg import intreg
from .iv import IVEstimator, IVRegression, iv, ivreg
from .logit_probit import cloglog, logit, probit
from .mle import mle
from .multinomial import clogit, mlogit, ologit, oprobit
from .ols import OLSEstimator, OLSRegression, regress
from .prais import prais
from .quantile import qreg, sqreg
from .robust_reg import rreg
from .tobit import tobit
from .truncated_count import tnbreg, tpoisson
from .zeroinflated import hurdle, zinb, zip_model

__all__ = [
    "regress",
    "prais",
    "OLSRegression",
    "OLSEstimator",
    "iv",
    "ivreg",
    "IVRegression",
    "IVEstimator",
    "heckman",
    "heckprobit",
    "gologit",
    "intreg",
    "qreg",
    "sqreg",
    "tobit",
    "tpoisson",
    "tnbreg",
    "hetregress",
    "hetprobit",
    "rreg",
    "mle",
    "logit",
    "probit",
    "cloglog",
    "glm",
    "GLMRegression",
    "GLMEstimator",
    "zip_model",
    "zinb",
    "hurdle",
    "dispersiontest",
    "check_zeroinflation",
    "poisson",
    "nbreg",
    "xtnbreg",
    "ppmlhdfe",
    "mlogit",
    "ologit",
    "oprobit",
    "clogit",
]
