"""Specs: portfolio tools."""

from __future__ import annotations

from typing import Dict, List

from ..registry import FailureMode, FunctionSpec, ParamSpec

_CONSTRAINTS = [
    ParamSpec(
        "shorts",
        "bool",
        False,
        False,
        "Allow negative weights; False gives long-only portfolios",
    ),
    ParamSpec(
        "lower",
        "float | array",
        False,
        None,
        "Lower bound on the weights, one number or one per asset",
    ),
    ParamSpec(
        "upper",
        "float | array",
        False,
        None,
        "Upper bound on the weights, one number or one per asset",
    ),
    ParamSpec(
        "A_ub",
        "array",
        False,
        None,
        "Linear constraints A_ub @ w <= b_ub (group limits)",
    ),
    ParamSpec("b_ub", "array", False, None, "Right-hand side of A_ub"),
    ParamSpec(
        "A_eq",
        "array",
        False,
        None,
        "Linear constraints A_eq @ w == b_eq (factor neutrality)",
    ),
    ParamSpec("b_eq", "array", False, None, "Right-hand side of A_eq"),
    ParamSpec("budget", "float", False, 1.0, "Sum of the weights"),
]

SPECS = [
    FunctionSpec(
        name="portfolio_optimize",
        category="inference",
        description=(
            "Optimal portfolio weights: global minimum variance, efficient "
            "(target return), tangency, mean-variance utility, maximum "
            "diversification, risk parity, minimum tail dependence, minimum"
            " CVaR, minimum conditional drawdown and maximum return under "
            "CVaR or drawdown limits, with short-sale, box and linear "
            "constraints. Covers R quadprog, fPortfolio, PortfolioAnalytics"
            " and FRAPO (PGMV, PMD, PERC, PMTD, PMaxDD, PAveDD, PCDaR)."
        ),
        params=[
            ParamSpec(
                "data",
                "DataFrame | array",
                False,
                None,
                "Returns in decimals, one column per asset, one row per period;"
                " needed by the CVaR, drawdown and tail-dependence objectives",
            ),
            ParamSpec(
                "objective",
                "str",
                False,
                "min_variance",
                "What is optimised; with target_return, min_variance is the "
                "efficient portfolio",
                [
                    "min_variance",
                    "tangency",
                    "max_utility",
                    "max_diversification",
                    "risk_parity",
                    "min_tail_dependence",
                    "min_cvar",
                    "min_cdar",
                    "max_return",
                ],
            ),
            ParamSpec(
                "mean",
                "array",
                False,
                None,
                "Expected returns, instead of the sample means of data",
            ),
            ParamSpec(
                "cov",
                "array",
                False,
                None,
                "Covariance matrix, instead of the sample one of data",
            ),
            ParamSpec(
                "target_return",
                "float",
                False,
                None,
                "Required expected return per period (an equality)",
            ),
            ParamSpec("rf", "float", False, 0.0, "Riskless return per period"),
            ParamSpec(
                "risk_aversion",
                "float",
                False,
                None,
                "Coefficient of max_utility: mean'w - risk_aversion / 2 * " "variance",
            ),
            ParamSpec(
                "mean_uncertainty",
                "float",
                False,
                0.0,
                "max_utility against the worst mean in an ellipsoid: subtracts "
                "mean_uncertainty * sd(w)",
            ),
            *_CONSTRAINTS,
            ParamSpec(
                "fully_invested",
                "bool",
                False,
                True,
                "False: the weights may sum to less than budget (max_return, "
                "max_utility)",
            ),
            ParamSpec(
                "risk_budgets",
                "array",
                False,
                None,
                "Shares of the risk per asset for risk_parity; equal by default",
            ),
            ParamSpec(
                "risk_measure",
                "str",
                False,
                "sd",
                "Risk that risk_parity splits: standard deviation or normal "
                "expected shortfall",
                ["sd", "es"],
            ),
            ParamSpec(
                "alpha",
                "float",
                False,
                0.05,
                "Tail probability of CVaR, CDaR and risk_measure='es'",
            ),
            ParamSpec(
                "max_cvar",
                "float",
                False,
                None,
                "Upper limit on the CVaR of the period return, a positive " "fraction",
            ),
            ParamSpec(
                "max_drawdown",
                "float",
                False,
                None,
                "Upper limit on the maximum drawdown, a positive fraction",
            ),
            ParamSpec(
                "max_average_drawdown",
                "float",
                False,
                None,
                "Upper limit on the average drawdown, a positive fraction",
            ),
            ParamSpec(
                "max_cdar",
                "float",
                False,
                None,
                "Upper limit on the conditional drawdown at alpha, a positive "
                "fraction",
            ),
            ParamSpec(
                "wealth",
                "str",
                False,
                "compound",
                "Cumulative return behind the drawdowns: buy and hold (as R "
                "FRAPO) or the running sum of a rebalanced portfolio",
                ["compound", "additive"],
            ),
            ParamSpec(
                "tail_k",
                "int",
                False,
                None,
                "Observations in the tail for min_tail_dependence; default "
                "floor(sqrt(T))",
            ),
        ],
        returns="PortfolioResult",
        example=('sp.portfolio_optimize(returns, objective="tangency", ' "rf=0.0002)"),
        tags=[
            "portfolio",
            "finance",
            "optimisation",
            "markowitz",
            "tangency",
            "risk parity",
            "cvar",
            "drawdown",
            "diversification",
        ],
        reference=(
            "markowitz1952portfolio; rockafellar2000optimization; "
            "chekhlov2005drawdown; choueifaty2008toward; "
            "maillard2010properties"
        ),
        assumptions=[
            (
                "The mean and covariance, or the past scenarios, describe the "
                "holding period"
            ),
            (
                "Sample means are poor forecasts of expected returns: the "
                "tangency and target-return weights inherit that error"
            ),
        ],
        pre_conditions=[
            (
                "One column of returns per asset without missing values, or "
                "mean= and cov="
            ),
            (
                "A positive definite covariance matrix for the variance-based "
                "objectives"
            ),
        ],
        failure_modes=[
            FailureMode(
                symptom="No weights satisfy all constraints",
                exception="statspai.MethodIncompatibility",
                remedy="Relax the bounds, the target return or the drawdown limit.",
                alternative="sp.portfolio_frontier",
            ),
            FailureMode(
                symptom="The covariance matrix is singular (as many assets as periods)",
                exception="statspai.IdentificationFailure",
                remedy=(
                    "Use a longer sample, fewer assets or a shrinkage covariance "
                    "matrix as cov=."
                ),
                alternative="sp.robust_cov",
            ),
        ],
        alternatives=[
            "portfolio_frontier",
            "portfolio_risk",
            "black_litterman",
            "entropy_pooling",
        ],
        typical_n_min=60,
        validation_status="validated",
        validation_notes=[
            (
                "tests/reference_parity/test_portfolio_parity.py: weights of "
                "the minimum-variance (long-only, with short sales, boxed), "
                "target-return, tangency and maximum-diversification portfolios"
                " against R quadprog; of the drawdown programmes against FRAPO "
                "PMaxDD, PAveDD, PCDaR and PMinCDaR; all within 1e-9"
            ),
            (
                "tests/test_portfolio.py: closed forms, optimality conditions, "
                "risk budgets, the CVaR programme against an independent "
                "formulation (risk parity, minimum tail dependence and minimum "
                "CVaR have no R weights here)"
            ),
        ],
    ),
    FunctionSpec(
        name="portfolio_frontier",
        category="inference",
        description=(
            "Efficient frontier of a set of assets: the least risky "
            "portfolio (volatility or CVaR) at each expected return, with "
            "the weights, the minimum-variance and the tangency portfolio, "
            "under short-sale, box and linear constraints. R fPortfolio "
            "portfolioFrontier, IntroCompFinR efficient.frontier."
        ),
        params=[
            ParamSpec(
                "data",
                "DataFrame | array",
                False,
                None,
                "Returns in decimals, one column per asset",
            ),
            ParamSpec(
                "mean",
                "array",
                False,
                None,
                "Expected returns, instead of the sample means",
            ),
            ParamSpec(
                "cov",
                "array",
                False,
                None,
                "Covariance matrix, instead of the sample one",
            ),
            ParamSpec(
                "n_points",
                "int",
                False,
                25,
                "Number of portfolios, equally spaced in expected return",
            ),
            ParamSpec(
                "targets",
                "array",
                False,
                None,
                "Expected returns to use instead of n_points",
            ),
            ParamSpec(
                "risk",
                "str",
                False,
                "volatility",
                "Risk that is minimised; cvar needs data",
                ["volatility", "cvar"],
            ),
            ParamSpec(
                "rf",
                "float",
                False,
                0.0,
                "Riskless return per period, for the tangency portfolio",
            ),
            *_CONSTRAINTS,
            ParamSpec("alpha", "float", False, 0.05, "Tail probability of the CVaR"),
        ],
        returns="PortfolioFrontierResult",
        example="sp.portfolio_frontier(returns, n_points=20, upper=0.4).table",
        tags=["portfolio", "finance", "efficient frontier", "markowitz", "cvar"],
        reference="markowitz1952portfolio",
        assumptions=[
            (
                "The mean and covariance, or the past scenarios, describe the "
                "holding period"
            )
        ],
        pre_conditions=[
            "At least two assets with different expected returns",
            "No missing returns",
        ],
        failure_modes=[
            FailureMode(
                symptom=(
                    "A requested target return lies above what the constraints " "allow"
                ),
                exception="statspai.MethodIncompatibility",
                remedy=(
                    "Drop that target or relax the bounds; the default grid stays "
                    "inside the attainable range."
                ),
                alternative="",
            ),
            FailureMode(
                symptom="The covariance matrix is singular",
                exception="statspai.IdentificationFailure",
                remedy="Use a longer sample, fewer assets or a regularised cov=.",
                alternative="sp.robust_cov",
            ),
        ],
        alternatives=["portfolio_optimize"],
        typical_n_min=60,
        validation_status="validated",
        validation_notes=[
            (
                "tests/test_portfolio.py: convexity, and every point equals the"
                " sp.portfolio_optimize solution for its target, which "
                "tests/reference_parity/test_portfolio_parity.py compares with "
                "R quadprog"
            )
        ],
    ),
    FunctionSpec(
        name="portfolio_risk",
        category="inference",
        description=(
            "Risk of a portfolio (standard deviation, VaR or expected "
            "shortfall: normal, Cornish-Fisher or historical) and its Euler"
            " decomposition: marginal, component and percentage "
            "contribution, beta and correlation of every asset, with the "
            "diversification and concentration ratios. R "
            "PerformanceAnalytics StdDev / VaR / ES "
            "(portfolio_method='component'), FRAPO dr / cr / rhow."
        ),
        params=[
            ParamSpec(
                "weights",
                "array | Series | dict",
                True,
                None,
                "Portfolio weights; a Series or dict is matched to the assets "
                "by name",
            ),
            ParamSpec(
                "data",
                "DataFrame | array",
                False,
                None,
                "Returns, one column per asset; needed for the modified and "
                "historical methods",
            ),
            ParamSpec(
                "mean",
                "array",
                False,
                None,
                "Expected returns, instead of the sample means",
            ),
            ParamSpec(
                "cov",
                "array",
                False,
                None,
                "Covariance matrix, instead of the sample one",
            ),
            ParamSpec(
                "measure",
                "str",
                False,
                "sd",
                "Risk measure; var and es are reported as positive losses",
                ["sd", "var", "es"],
            ),
            ParamSpec(
                "method",
                "str",
                False,
                "normal",
                "How VaR and ES are computed: normal, Cornish-Fisher / "
                "Edgeworth, or the empirical tail",
                ["normal", "modified", "historical"],
            ),
            ParamSpec("alpha", "float", False, 0.05, "Tail probability of VaR and ES"),
            ParamSpec(
                "ddof",
                "int",
                False,
                None,
                "Divisor T - ddof of the variance: 1 for sd and normal, 0 for "
                "modified; ddof=1 gives R's component version",
            ),
            ParamSpec(
                "bandwidth",
                "float",
                False,
                None,
                "Kernel half-width, in return units, of the historical VaR "
                "components",
            ),
            ParamSpec(
                "es_rule",
                "str",
                False,
                "fractional",
                "Tail that the historical ES averages: the worst alpha * T "
                "periods, or (strict, as in R PerformanceAnalytics) those "
                "strictly beyond the sample quantile",
                ["fractional", "strict"],
            ),
            ParamSpec(
                "type",
                "int",
                False,
                7,
                "Definition of the sample quantile, 1 to 9 as in R quantile()",
            ),
        ],
        returns="PortfolioRiskResult",
        example=(
            'sp.portfolio_risk([0.6, 0.4], returns, measure="es", '
            'method="modified").table'
        ),
        tags=[
            "portfolio",
            "finance",
            "risk budget",
            "component var",
            "expected shortfall",
            "euler",
        ],
        reference="boudt2008estimation",
        assumptions=[
            "Weights are constant over the sample (rebalanced every period)",
            "For method='normal', portfolio returns are normal",
        ],
        pre_conditions=["As many weights as assets", "No missing returns"],
        failure_modes=[
            FailureMode(
                symptom=(
                    "The Cornish-Fisher quantile is not monotone at this alpha "
                    "(strong skewness or kurtosis)"
                ),
                exception="UserWarning",
                remedy="Use method='historical' or fit a distribution.",
                alternative="sp.value_at_risk",
            ),
            FailureMode(
                symptom="The number of weights differs from the number of assets",
                exception="statspai.MethodIncompatibility",
                remedy="Pass one weight per column, or a Series indexed by asset name.",
                alternative="",
            ),
        ],
        alternatives=["portfolio_optimize", "value_at_risk", "performance_measures"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            (
                "tests/reference_parity/test_portfolio_parity.py: component sd,"
                " VaR and ES, normal and modified, against "
                "PerformanceAnalytics; diversification ratios against FRAPO"
            ),
            (
                "tests/test_portfolio.py: the components add up and equal "
                "numerical derivatives"
            ),
        ],
    ),
    FunctionSpec(
        name="performance_measures",
        category="inference",
        description=(
            "Performance table of return series: annualised return and "
            "volatility, Sharpe, Sortino, Omega and Calmar ratios, maximum "
            "and average drawdown, ulcer and pain index, VaR and expected "
            "shortfall, and against a benchmark alpha, beta, tracking "
            "error, information ratio and capture ratios. R "
            "PerformanceAnalytics."
        ),
        params=[
            ParamSpec(
                "data",
                "Series | DataFrame | array",
                True,
                None,
                "Returns in decimals, one column per portfolio, in time order",
            ),
            ParamSpec(
                "benchmark",
                "str | array",
                False,
                None,
                "Benchmark returns, or the name of a column of data",
            ),
            ParamSpec("rf", "float", False, 0.0, "Riskless return per period"),
            ParamSpec(
                "periods",
                "float",
                False,
                252,
                "Periods per year: 252 daily, 52 weekly, 12 monthly",
            ),
            ParamSpec(
                "mar",
                "float",
                False,
                None,
                "Minimum acceptable return per period for the downside "
                "measures; default rf",
            ),
            ParamSpec("alpha", "float", False, 0.05, "Tail probability of VaR and ES"),
            ParamSpec(
                "geometric",
                "bool",
                False,
                True,
                "Compound the returns when annualising and for the drawdowns",
            ),
            ParamSpec(
                "es_rule",
                "str",
                False,
                "fractional",
                "Tail that the historical ES averages: the worst alpha * T "
                "periods, or (strict, as in R PerformanceAnalytics) those "
                "strictly beyond the sample quantile",
                ["fractional", "strict"],
            ),
            ParamSpec(
                "type",
                "int",
                False,
                7,
                "Definition of the sample quantile, 1 to 9 as in R quantile()",
            ),
        ],
        returns="PerformanceResult",
        example=(
            'sp.performance_measures(returns, benchmark="market", ' "periods=12).table"
        ),
        tags=[
            "finance",
            "performance",
            "sharpe ratio",
            "drawdown",
            "sortino",
            "information ratio",
        ],
        assumptions=[
            "Simple returns per period, not log returns and not percentages",
            "Annualising by periods assumes serially uncorrelated returns",
        ],
        pre_conditions=["No missing returns", "Rows in time order"],
        failure_modes=[
            FailureMode(
                symptom=(
                    "Returns in percent: a loss beyond 100 percent cannot be "
                    "compounded"
                ),
                exception="statspai.MethodIncompatibility",
                remedy="Divide the returns by 100, or pass geometric=False.",
                alternative="",
            ),
            FailureMode(
                symptom="Missing returns in one of the series",
                exception="statspai.DataInsufficient",
                remedy="Drop the rows or align the series first.",
                alternative="",
            ),
        ],
        alternatives=["portfolio_risk", "value_at_risk"],
        typical_n_min=30,
        validation_status="validated",
        validation_notes=[
            (
                "tests/reference_parity/test_portfolio_parity.py: 22 measures "
                "of one series with a benchmark against PerformanceAnalytics "
                "(historical VaR / ES use another convention and are not "
                "compared)"
            ),
            "tests/test_portfolio.py: hand computations",
        ],
    ),
    FunctionSpec(
        name="black_litterman",
        category="inference",
        description=(
            "Black-Litterman expected returns: combines the returns implied"
            " by market weights (or a given prior mean) with absolute and "
            "relative views, and returns the posterior mean, its covariance"
            " and the predictive covariance for sp.portfolio_optimize. R "
            "BLCOP, fPortfolio."
        ),
        params=[
            ParamSpec(
                "cov",
                "DataFrame | array",
                True,
                None,
                "Covariance matrix of the returns",
            ),
            ParamSpec(
                "P",
                "DataFrame | array",
                False,
                None,
                "One row per view, one column per asset: (1, -1, 0) is a view "
                "on a difference",
            ),
            ParamSpec("q", "array", False, None, "Expected return of each view"),
            ParamSpec(
                "mean",
                "array",
                False,
                None,
                "Prior expected returns; otherwise implied by market_weights",
            ),
            ParamSpec(
                "market_weights",
                "array",
                False,
                None,
                "Weights of the reference portfolio",
            ),
            ParamSpec(
                "risk_aversion",
                "float",
                False,
                None,
                "Risk aversion of the market, for the implied returns",
            ),
            ParamSpec(
                "tau",
                "float",
                False,
                0.05,
                "Uncertainty of the prior mean relative to cov, about 1 / T",
            ),
            ParamSpec(
                "view_cov",
                "array",
                False,
                None,
                "Variances or covariance of the view errors; default diag(tau P"
                " cov P'); zeros state a view with certainty",
            ),
        ],
        returns="BlackLittermanResult",
        example=(
            "sp.black_litterman(cov, P=[[1, -1, 0]], q=[0.02], "
            "market_weights=w, risk_aversion=2.5)"
        ),
        tags=["portfolio", "finance", "views", "bayesian", "expected returns"],
        reference="black1992global; he2002intuition",
        assumptions=[
            (
                "Returns and view errors are normal and the covariance matrix "
                "is known"
            ),
            "Without mean=, the market portfolio is mean-variance efficient",
        ],
        pre_conditions=[
            "mean=, or market_weights= with risk_aversion=",
            "As many entries in q as rows in P",
        ],
        failure_modes=[
            FailureMode(
                symptom="Neither a prior mean nor market weights are given",
                exception="statspai.MethodIncompatibility",
                remedy="Pass mean=, or market_weights= and risk_aversion=.",
                alternative="",
            ),
            FailureMode(
                symptom="Two views with certainty contradict each other",
                exception="statspai.IdentificationFailure",
                remedy="Give them positive variances in view_cov or drop one.",
                alternative="",
            ),
        ],
        alternatives=[
            "entropy_pooling",
            "copula_opinion_pooling",
            "portfolio_optimize",
        ],
        validation_status="validated",
        validation_notes=[
            (
                "tests/test_portfolio.py: the posterior equals the conditional "
                "normal distribution computed from the joint one, the "
                "generalised least squares form, and the limits of certain and "
                "empty views"
            )
        ],
    ),
    FunctionSpec(
        name="entropy_pooling",
        category="inference",
        description=(
            "Meucci's entropy pooling (fully flexible views): the "
            "probabilities of historical or simulated scenarios that "
            "satisfy equality and inequality views on means, differences, "
            "rankings or any moment, at the smallest relative entropy to "
            "the prior."
        ),
        params=[
            ParamSpec(
                "data",
                "DataFrame | array",
                True,
                None,
                "Scenarios, one column per variable",
            ),
            ParamSpec(
                "views",
                "list[str]",
                True,
                None,
                "Views such as 'A == 0.01', 'A - B >= 0.002', '(A - 0.01)**2 <="
                " 0.0004'; scenario averages are compared",
            ),
            ParamSpec(
                "prior",
                "array",
                False,
                None,
                "Prior probabilities of the scenarios; equal by default",
            ),
            ParamSpec(
                "confidence",
                "float",
                False,
                1.0,
                "Weight of the posterior in the mixture with the prior, in [0, " "1]",
            ),
        ],
        returns="EntropyPoolingResult",
        example='sp.entropy_pooling(returns, ["stocks - bonds >= 0.002"]).mean',
        tags=["portfolio", "finance", "views", "relative entropy", "scenarios"],
        reference="meucci2008fully",
        assumptions=[
            (
                "The scenarios cover the region the views speak about: "
                "probabilities move, scenarios do not"
            )
        ],
        pre_conditions=[
            "Each view is attainable by reweighting the scenarios",
            "Column names usable in expressions",
        ],
        failure_modes=[
            FailureMode(
                symptom="A view lies outside the range of the scenarios",
                exception="statspai.IdentificationFailure",
                remedy="Weaken the view or add scenarios that reach it.",
                alternative="sp.copula_opinion_pooling",
            ),
            FailureMode(
                symptom=(
                    "The posterior rests on a few scenarios: effective_scenarios of"
                    " the result is small"
                ),
                exception="",
                remedy="Weaken the views or lower confidence.",
                alternative="sp.black_litterman",
            ),
        ],
        alternatives=["black_litterman", "copula_opinion_pooling"],
        typical_n_min=100,
        validation_status="validated",
        validation_notes=[
            (
                "tests/test_portfolio.py: the solution satisfies the views at "
                "the minimum relative entropy and shifts the mean of a normal "
                "market as the theory says"
            )
        ],
    ),
    FunctionSpec(
        name="copula_opinion_pooling",
        category="inference",
        description=(
            "Copula opinion pooling: each view is a whole distribution for "
            "a portfolio of the assets, mixed with the market distribution "
            "function at a given confidence, while the copula of the market"
            " scenarios is kept. R BLCOP COPPosterior."
        ),
        params=[
            ParamSpec(
                "data",
                "DataFrame | array",
                True,
                None,
                "Scenarios of the market distribution, one column per asset",
            ),
            ParamSpec(
                "P",
                "DataFrame | array",
                True,
                None,
                "One row per view, one column per asset",
            ),
            ParamSpec(
                "views",
                "list",
                True,
                None,
                "One distribution per view with cdf and ppf methods, e.g. "
                "scipy.stats.norm(0.02, 0.05)",
            ),
            ParamSpec(
                "confidence",
                "float | array",
                False,
                1.0,
                "Weight in [0, 1] of each view",
            ),
        ],
        returns="OpinionPoolingResult",
        example=(
            "sp.copula_opinion_pooling(returns, [[1, -1, 0]], "
            "[scipy.stats.norm(0.01, 0.03)], confidence=0.5).scenarios"
        ),
        tags=["portfolio", "finance", "views", "copula", "scenarios"],
        reference="meucci2005beyond",
        assumptions=[
            (
                "The dependence between the view portfolios is that of the "
                "market scenarios"
            )
        ],
        pre_conditions=[
            "Linearly independent rows of P",
            "A cdf and a ppf for every view",
        ],
        failure_modes=[
            FailureMode(
                symptom="Two rows of P are linearly dependent",
                exception="statspai.IdentificationFailure",
                remedy="State them as one view.",
                alternative="sp.entropy_pooling",
            ),
            FailureMode(
                symptom="A view object has no cdf or ppf",
                exception="statspai.MethodIncompatibility",
                remedy=(
                    "Pass a frozen scipy distribution or the distribution of "
                    "sp.fit_distribution."
                ),
                alternative="",
            ),
        ],
        alternatives=["black_litterman", "entropy_pooling"],
        typical_n_min=200,
        validation_status="validated",
        validation_notes=[
            (
                "tests/test_portfolio.py: the posterior of each view portfolio "
                "has the pooled distribution function, unchanged ranks, and "
                "returns the market at confidence 0"
            )
        ],
    ),
]

EVIDENCE: Dict[str, List[str]] = {
    "portfolio_optimize": [
        "tests/reference_parity/test_portfolio_parity.py",
        "tests/test_portfolio.py",
    ],
    "portfolio_frontier": ["tests/test_portfolio.py"],
    "portfolio_risk": [
        "tests/reference_parity/test_portfolio_parity.py",
        "tests/test_portfolio.py",
    ],
    "performance_measures": [
        "tests/reference_parity/test_portfolio_parity.py",
        "tests/test_portfolio.py",
    ],
    "black_litterman": ["tests/test_portfolio.py"],
    "entropy_pooling": ["tests/test_portfolio.py"],
    "copula_opinion_pooling": ["tests/test_portfolio.py"],
}
