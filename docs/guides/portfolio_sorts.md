# Portfolio sorts

Does a characteristic, such as book-to-market or past return, go with
higher future returns? A portfolio sort answers without a functional form.
Each month the stocks are sorted on the characteristic and split into
groups, the average return of each group becomes a time series, and the
question is whether the top group minus the bottom one earns something on
average.

`sp.portfolio_sort` does all of it. `sp.assign_portfolios` only forms the
groups. `sp.fama_macbeth` is the regression counterpart.

```python
import numpy as np
import pandas as pd
import statspai as sp

rng = np.random.default_rng(0)
months, stocks = 120, 300
df = pd.DataFrame({
    "month": np.repeat(pd.period_range("2005-01", periods=months, freq="M"), stocks),
    "stock": np.tile(np.arange(stocks), months),
    "bm": rng.normal(size=months * stocks),
    "size": rng.lognormal(5, 1.5, size=months * stocks),
    "exchcd": np.tile(np.where(np.arange(stocks) < 120, 1, 3), months),
    "mkt": np.repeat(rng.normal(0.6, 4, months), stocks),
})
df["ret"] = 0.3 * df["bm"] + df["mkt"] + rng.normal(0, 8, len(df))

res = sp.portfolio_sort(df, "ret", "bm", time="month", factors="mkt", lags=6)
print(res.summary())
```

`res.table` has one row per decile and one for `'high-low'`. `res.returns`
holds the series behind them, `res.breakpoints` the cut-offs, and
`res.plot()` draws the means with their confidence intervals.

## The return must come after the characteristic

The function takes no lag. If a row holds June's book-to-market, it must
hold July's return. Sorting on a characteristic measured in the same month
as the return is the most common way to find a spread that nobody could
have earned.

## NYSE breakpoints, value weights, two-way sorts

```python
# NYSE breakpoints, all stocks assigned, value-weighted
sp.portfolio_sort(df, "ret", "bm", time="month",
                  breakpoint_sample="exchcd == 1", weights="size")

# Hold size fixed: book-to-market quintiles inside each size quintile
two = sp.portfolio_sort(df, "ret", "bm", time="month",
                        control="size", control_sort="dependent")
two.grid("mean")

# A 30/40/30 split, independent of two size groups
sp.portfolio_sort(df, "ret", "bm", time="month", cuts=(30, 70),
                  control="size", control_n=2)
```

In a two-way sort the headline is the spread averaged over the control
groups. `control_sort="dependent"` computes the breakpoints within each control
group. The default, an independent sort, uses the same breakpoints in
all of them, and also reports the spread of the control variable.

## Four choices that move the numbers

| choice | default | other implementations |
| --- | --- | --- |
| a value equal to a breakpoint | `ties="lower"`, the portfolio below | Stata `xtile` and R `cut` agree; R `tidyfinance` puts it above, `ties="upper"`; Bali, Engle and Murray put it in both, `ties="both"` |
| quantile definition | `method="linear"`, R type 7 | `tidyfinance` agrees; Stata `xtile` and `portfolio` use type 2, `method="stata"` |
| a stock with a missing return | counts in the breakpoints, not in the average | `tidyfinance` reports no return for that portfolio and month |
| a stock with a missing weight | counts in the breakpoints, not in the value-weighted average | `tidyfinance` agrees |

Ties matter for coarse variables such as a share price, where many stocks
sit exactly on a breakpoint. Two breakpoints can then coincide, and a
one-sided rule leaves the portfolio between them empty, with a warning. The
textbook rule of @bali2016empirical avoids that. Portfolio *k* holds every
stock with a value from breakpoint *k* - 1 to breakpoint *k*, both included,
so a stock on a breakpoint is held twice or more. The neighbouring
portfolios then overlap, which pulls their returns together.
`res.diagnostics["n_extra_memberships"]` counts the repeats. To follow the
book:

```python
res = sp.portfolio_sort(df, "ret", "bm", time="month", ties="both", lags=6)
```

## Rounding can move a stock

With 11 stocks the decile breakpoints are the stocks themselves. In
floating point the seventh one comes out as 7.0000000000000009 in R:

```r
quantile(1:11, seq(0, 1, length.out = 11))[7] - 7
#> 8.881784e-16
```

The cause is `seq()`, which returns 0.6000000000000001 for 0.6. `(0:10) / 10`
does not. A rule that compares the stock with this breakpoint sends it to
the wrong portfolio. In `tidyfinance` 1.0.0, which puts ties above, the
value 7 joins portfolio 6 and portfolio 7 is empty. It can happen whenever
the number of stocks minus one, times a breakpoint's probability, is a whole
number, and with five or ten portfolios it usually does.

In the synthetic panel of our tests 12 of 60 months are affected. The return
of a single decile in one month moves by up to 1.6 percentage points
equal-weighted and 2.1 value-weighted.

StatsPAI computes the positions in exact arithmetic, so a breakpoint that
falls on a stock equals its value and `ties` decides.

## Standard errors

Every mean is the intercept of `sp.regress("r ~ 1", robust="hac",
hac_small=True)`, with Newey-West standard errors [@newey1987simple] as in
Stata `newey`. Without `lags=` the number is `floor(4 (T / 100)^(2/9))`.
Papers often fix it, at six for monthly data for example, so state it.

## Evidence

On one committed panel of 5,928 stock-months:

- the group of every row equals Stata 18 `xtile` for 3, 5, 7 and 10 groups
  of a continuous and of a coarse variable;
- portfolio returns equal R `tidyfinance` 1.0.0 to 1e-10 for one-way,
  NYSE-breakpoint, independent and dependent sorts, equal- and
  value-weighted, once its breakpoints are corrected for rounding;
- means, alphas, standard errors and p-values equal Stata `newey` and R
  `sandwich::NeweyWest` to 1e-10;
- the tables equal those of the Stata command `portfolio`
  [@zhu2022portfolio] to 1e-6.

The test is `tests/reference_parity/test_portfolio_sort_parity.py`.
`ties="both"` has no R or Stata fixture. `tests/test_portfolio_sort.py`
checks every membership and cell return of one-way, independent and
dependent sorts against the definition, on bunched values.

## Not covered

Overlapping holding periods, annual rebalancing, factors built from 2 by 3
sorts, and tests of monotonicity across portfolios. For annual portfolios,
assign them once a year with `sp.assign_portfolios` and merge the group onto
the monthly returns.
