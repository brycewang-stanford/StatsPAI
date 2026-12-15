# Risk, dependence and portfolios

This guide covers the functions for the distribution of returns, extreme
values, copulas, robust covariance matrices and portfolio choice. All of them
take returns in decimals, one column per asset, and report losses as positive
numbers when they report VaR or expected shortfall (`sp.value_at_risk` keeps the
sign of its input).

```python
import numpy as np
import pandas as pd
import statspai as sp

rng = np.random.default_rng(1)
common = 0.01 * rng.standard_t(5, size=1500)
returns = pd.DataFrame(
    {
        "stocks": 0.0004 + common + 0.004 * rng.normal(size=1500),
        "bonds": 0.0002 + 0.1 * common + 0.003 * rng.normal(size=1500),
        "gold": 0.0002 + 0.009 * rng.standard_t(4, size=1500),
    }
)
```

## Which distribution?

`sp.compare_distributions` fits several laws and ranks them by AIC or BIC. The
generalised hyperbolic family (`ghyp`, `hyp`, `nig`, `vg`) and the generalised
lambda distribution (`gld`, `gld_rs`) are available next to the normal, t, GED
and their skewed versions.

```python
table = sp.compare_distributions(
    returns["stocks"], ["normal", "t", "nig"], alpha=0.01
).table

full = sp.fit_distribution(returns["stocks"], "nig")
symmetric = sp.fit_distribution(returns["stocks"], "nig", fixed={"beta": 0})
full.lr_test(symmetric)          # is the skewness needed?
```

A warning that a fit has no interior maximum means the data prefer a limit of
the family (a normal sample under `nig`). The fitted density is still usable,
the single parameters and their standard errors are not.

## Extremes

| Question | Function |
| --- | --- |
| Tail above a threshold | `sp.gpd_fit(x, threshold)` |
| Largest value per block | `sp.gev_fit(x, block)` |
| The `r` largest values per block | `sp.gev_fit(x, block, r=5)` |
| Threshold model with GEV parameters | `sp.pp_fit(x, threshold, npy=250)` |
| Exceedances come in clusters | `sp.decluster(x, threshold, run_length)` |

```python
loss = -returns["stocks"]
u = float(loss.quantile(0.95))
peaks = sp.decluster(loss, u, run_length=3)
tail = sp.gpd_fit(loss, u)
tail.risk_measures([0.99, 0.999], conf=0.95)   # profile-likelihood limits
tail.return_level(20 * 250)                    # 20-year level of daily data
```

`method="pwm"` uses probability-weighted moments, which are more accurate than
maximum likelihood in small samples. Their shape has no likelihood, so only
Wald intervals are offered.

A generalised Pareto fit says nothing about quantiles inside the threshold.
`value_at_risk(p)` refuses them. `extrapolate=True` computes them from the
formula, with a warning, as R `evir::riskmeasures` does silently.

## Dependence

```python
fit = sp.copula_fit(returns[["stocks", "bonds"]], "t")
fit.copula.tail_dependence()
draws = fit.copula.rvs(1000, seed=0)      # uniforms with the fitted dependence
sp.tail_dependence(returns, "lower")     # no model
```

The default `method="mpl"` works on ranks, and its standard errors allow for the
margins being estimated. Returns with volatility clustering should first be
filtered, for instance through the standardised residuals of `sp.garch`.

## Robust covariance

```python
rob = sp.robust_cov(returns, method="mcd")
rob["cov"], rob.outliers.sum()
```

`mcd` is the usual choice, `ogk` is fast with many variables, `s` and `mm` are
more efficient when the data are clean. Any of them can be passed on as `cov=`
below.

## Portfolios

```python
gmv = sp.portfolio_optimize(returns)                           # long only
tan = sp.portfolio_optimize(returns, "tangency", rf=0.0001)
erc = sp.portfolio_optimize(returns, "risk_parity")
es = sp.portfolio_optimize(returns, "min_cvar", alpha=0.05)
dd = sp.portfolio_optimize(returns, "max_return", max_drawdown=0.15)
capped = sp.portfolio_optimize(returns, upper=0.5, cov=rob["cov"])

sp.portfolio_frontier(returns, n_points=15).table
sp.portfolio_risk(gmv.weights, returns, measure="es").table
sp.performance_measures(returns @ gmv.weights, periods=250)
```

`shorts=True` allows negative weights. `A_ub`, `b_ub`, `A_eq` and `b_eq` add
linear constraints.

## Views

Sample means are poor forecasts of expected returns. Three functions combine
them with views:

- `sp.black_litterman`: views on expected returns, normal prior.
- `sp.entropy_pooling`: views on any scenario average, written as text.
- `sp.copula_opinion_pooling`: a whole distribution per view.

```python
S = returns.cov()
bl = sp.black_litterman(
    S, P=[[1, -1, 0]], q=[0.0005], market_weights=[0.5, 0.4, 0.1], risk_aversion=3
)
best = sp.portfolio_optimize(mean=bl.mean, cov=S, objective="tangency")

tilted = sp.entropy_pooling(returns, ["gold >= stocks + 0.0005"])
tilted.effective_scenarios          # few scenarios left means an extreme view
```
