"""Financial risk measurement: value at risk, expected shortfall,
distribution fits for returns, and extreme value theory.

* :func:`value_at_risk` -- historical, normal, fitted-distribution or
  GPD-tail VaR and expected shortfall in one entry point.
* :func:`sample_quantile` -- R's nine sample-quantile definitions.
* :func:`fit_distribution` -- ML fit of normal, t, standardised t, skewed
  t, GED and skewed GED distributions (MASS ``fitdistr``, fGarch).
* :func:`hill`, :func:`gpd_fit`, :func:`gev_fit`, :func:`extremal_index`
  -- extreme value tools (evir / evd).
"""

from .evt import (
    ExtremalIndexResult,
    GEVFitResult,
    GPDFitResult,
    HillResult,
    extremal_index,
    gev_fit,
    gpd_fit,
    hill,
)
from .fit import DistributionFitResult, fit_distribution
from .var import RiskMeasureResult, sample_quantile, value_at_risk

__all__ = [
    "value_at_risk",
    "sample_quantile",
    "fit_distribution",
    "hill",
    "gpd_fit",
    "gev_fit",
    "extremal_index",
    "RiskMeasureResult",
    "DistributionFitResult",
    "HillResult",
    "GPDFitResult",
    "GEVFitResult",
    "ExtremalIndexResult",
]
