"""Portfolio choice and portfolio risk.

* :func:`portfolio_optimize` -- minimum-variance, efficient, tangency,
  maximum-diversification, risk-parity, CVaR and drawdown portfolios under
  bounds and linear constraints; :func:`portfolio_frontier` traces the
  efficient frontier.
* :func:`portfolio_risk` -- standard deviation, VaR and ES of a portfolio
  with marginal and component contributions.
* :func:`performance_measures` -- Sharpe, Sortino and information ratios,
  drawdowns and further measures of return series.
* :func:`black_litterman`, :func:`entropy_pooling`,
  :func:`copula_opinion_pooling` -- combine a market model with views.
"""

from .optimize import (
    PortfolioFrontierResult,
    PortfolioResult,
    portfolio_frontier,
    portfolio_optimize,
)
from .performance import PerformanceResult, performance_measures
from .risk import PortfolioRiskResult, portfolio_risk
from .views import (
    BlackLittermanResult,
    EntropyPoolingResult,
    OpinionPoolingResult,
    black_litterman,
    copula_opinion_pooling,
    entropy_pooling,
)

__all__ = [
    "portfolio_optimize",
    "portfolio_frontier",
    "portfolio_risk",
    "performance_measures",
    "black_litterman",
    "entropy_pooling",
    "copula_opinion_pooling",
    "PortfolioResult",
    "PortfolioFrontierResult",
    "PortfolioRiskResult",
    "PerformanceResult",
    "BlackLittermanResult",
    "EntropyPoolingResult",
    "OpinionPoolingResult",
]
