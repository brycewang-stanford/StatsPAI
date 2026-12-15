"""Financial risk measurement: value at risk, expected shortfall,
distribution fits for returns, and extreme value theory.

* :func:`value_at_risk` -- historical, normal, fitted-distribution or
  GPD-tail VaR and expected shortfall in one entry point.
* :func:`rolling_var` -- one-step-ahead VaR / ES forecasts from a moving
  window (historical, normal, fitted distribution) or the RiskMetrics EWMA.
* :func:`var_backtest` -- violation ratio, Kupiec and Christoffersen LR
  tests and the normalised ES backtest.
* :func:`sample_quantile` -- R's nine sample-quantile definitions.
* :func:`fit_distribution` -- ML fit of normal, t, standardised t, skewed
  t, GED, skewed GED, generalised hyperbolic and generalised lambda
  distributions and the families of MASS ``fitdistr``;
  :func:`compare_distributions` ranks them.
* :func:`hill`, :func:`gpd_fit`, :func:`gev_fit`, :func:`pp_fit`,
  :func:`extremal_index`, :func:`decluster` -- extreme value tools.
* :func:`lmoments` -- sample L-moments.
"""

from .backtest import RollingVaRResult, VaRBacktestResult, rolling_var, var_backtest
from .clusters import DeclusterResult, ExtremalIndexResult, decluster, extremal_index
from .compare import DistributionComparison, compare_distributions
from .evt import GEVFitResult, GPDFitResult, gev_fit, gpd_fit
from .fit import DistributionFitResult, fit_distribution
from .hill import HillResult, hill
from .lmoments import LMomentsResult, lmoments
from .point_process import PointProcessResult, pp_fit
from .var import RiskMeasureResult, sample_quantile, value_at_risk

__all__ = [
    "value_at_risk",
    "rolling_var",
    "var_backtest",
    "sample_quantile",
    "fit_distribution",
    "hill",
    "gpd_fit",
    "gev_fit",
    "extremal_index",
    "decluster",
    "pp_fit",
    "lmoments",
    "compare_distributions",
    "RiskMeasureResult",
    "RollingVaRResult",
    "VaRBacktestResult",
    "DistributionFitResult",
    "HillResult",
    "GPDFitResult",
    "GEVFitResult",
    "ExtremalIndexResult",
    "DeclusterResult",
    "PointProcessResult",
    "LMomentsResult",
    "DistributionComparison",
]
