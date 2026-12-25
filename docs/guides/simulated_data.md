# Simulated data with a known answer

A method comparison, a classroom demonstration and an evaluation of an AI
agent all need the same thing: data where the true effect is known. The
functions named `dgp_*` generate such data for the common designs. Each one
takes a `seed`, returns a `DataFrame`, and stores the truth in `df.attrs`.

Every number printed below comes from running the code. The test
`tests/test_simulated_data_guide.py` runs the same calls and checks them.

**Learn the method.** [Chapter 34](https://brycewang-stanford.github.io/statspai-book/chapters/34-crews-evaluation.html) of the free book
*Causal Inference with AI Agents*, with code in Python, Stata and R.

## The generators

| Function | Design | Truth stored in `df.attrs` |
| --- | --- | --- |
| `sp.dgp_rct` | Randomised trial | `true_effect` |
| `sp.dgp_cluster_rct` | Cluster-randomised trial | `true_effect` |
| `sp.dgp_observational` | Selection on observables | `true_effect` |
| `sp.dgp_did` | Difference-in-differences, 2x2 or staggered, optional triple difference | `true_effect` |
| `sp.dgp_panel` | Panel with unit and time effects | `true_effect` |
| `sp.dgp_iv` | Instrumental variables with an unobserved confounder | `true_effect` |
| `sp.dgp_rd` | Sharp or fuzzy regression discontinuity | `true_effect` |
| `sp.dgp_rd_kink` | Regression kink | `true_kink` |
| `sp.dgp_rd_multi` | Several cutoffs | `true_effects`, `cutoffs` |
| `sp.dgp_rd_2d` | Two-dimensional boundary | `true_effect` |
| `sp.dgp_rd_hte` | Discontinuity with heterogeneous effects | `true_ate`, `true_hte_coef` |
| `sp.dgp_rdit` | Discontinuity in time | `true_effect`, `cutoff_period` |
| `sp.dgp_synth` | One treated unit, factor model | `true_effect` |
| `sp.dgp_bunching` | Bunching at a tax kink | `true_effect`, `n_bunchers` |

`sp.dgp_bartik` (shift-share) and `sp.dgp_ddc` (dynamic discrete choice)
return a dictionary and a structural panel; see their docstrings.

```python
import statspai as sp

df = sp.dgp_did(n_units=200, n_periods=10, effect=0.5, seed=42)
df.attrs["true_effect"]
# 0.5
```

## Breaking an assumption by a known amount

Recovering the truth when every assumption holds is the easy half. The more
useful question is whether an estimator or a diagnostic notices when an
assumption fails. The switches below make an assumption fail by an amount
you choose.

| Switch | What it does | Assumption that fails |
| --- | --- | --- |
| `sp.dgp_did(anticipation=k)` | Eventually-treated units get their effect `k` periods before the recorded adoption date | No anticipation |
| `sp.dgp_did(trend_violation=b)` | Eventually-treated units get the extra trend `b * time` | Parallel trends |
| `sp.dgp_iv(exclusion_violation=c)` | Every instrument enters the outcome directly with coefficient `c` | Exclusion restriction |
| `sp.dgp_rd(manipulation=m)` | Units within `m` of the cutoff (as a share of the support's half-width) whose outcome shock is positive sort just above it. Sharp design only | No sorting at the cutoff |
| `sp.dgp_rd(continuity_violation=c)` | The outcome jumps by `c` at the cutoff for reasons other than treatment | Continuity of potential outcomes |
| `sp.dgp_synth(anticipation=k)` | The treated unit gets its effect `k` periods before the recorded start | No anticipation |
| `sp.dgp_synth(spillover=s)` | Every donor gains `s` from the treatment date on | No interference |
| `sp.dgp_synth(level_shift=c)` | The treated unit's outcome is `c` higher in every period | Treated unit inside the donors' range |
| `sp.dgp_observational(overlap_violation=c)` | Every unit with `x1 > c` is treated | Overlap (positivity) |
| `sp.dgp_observational(hidden_confounding=c)` | The outcome gains `c * (treatment - propensity_score)`, the part of selection the covariates do not explain | No unmeasured confounding |

The switches consume no random draws. With the defaults the data are the
same as before the switches existed. With a switch on, the frame differs
from the default one only by the shift in the table, so the bias it causes
can be worked out by hand. `df.attrs["violations"]` records the values in
use.

### Parallel trends

In the 2x2 design half the units are treated from period 5 of 10. The
difference-in-differences of group means is

```python
def did_means(df):
    ever = df["first_treat"].notna()
    post = df["time"] >= 5
    m = lambda a, b: df.loc[a & b, "y"].mean()
    return (m(ever, post) - m(ever, ~post)) - (m(~ever, post) - m(~ever, ~post))

kw = dict(n_units=200, n_periods=10, effect=0.5, seed=42)
base = sp.dgp_did(**kw)
round(did_means(base), 4)
# 0.471
```

Add a differential trend of 0.1 per period. The mean post period is 7 and
the mean pre period is 2, so the treated group gains `0.1 * 5 = 0.5` that
has nothing to do with treatment:

```python
bad = sp.dgp_did(**kw, trend_violation=0.1)
round(did_means(bad), 4)
# 0.971
round(did_means(bad) - did_means(base), 10)
# 0.5
```

The estimate doubles, and the data come with the size of the bias attached.
This is the frame to give `sp.pretrends_test`, an event-study plot or
`sp.honest_did` when you want to see what they report on a violation of
this size.

### Anticipation

With `anticipation=2` the effect of 0.5 is already present in two of the
five pre-periods. The pre-period mean of the treated group rises by
`0.5 * 2 / 5 = 0.2`, and the difference-in-differences falls by the same
amount:

```python
early = sp.dgp_did(**kw, anticipation=2)
round(did_means(early) - did_means(base), 10)
# -0.2
```

### Exclusion restriction

```python
iv = sp.dgp_iv(n=2000, effect=0.5, seed=4)
round(float(sp.ivreg("y ~ (treatment ~ instrument)", data=iv).params["treatment"]), 4)
# 0.5229

leaky = sp.dgp_iv(n=2000, effect=0.5, seed=4, exclusion_violation=0.2)
round(float(sp.ivreg("y ~ (treatment ~ instrument)", data=leaky).params["treatment"]), 4)
# 0.9449
```

With one instrument and no covariates the estimand moves by
`c * Var(z) / Cov(z, treatment)`. A first-stage F statistic is unchanged by
this switch, which is the point: instrument strength says nothing about
exclusion.

### Sorting at a regression discontinuity

With `manipulation=0.4`, units just below the cutoff whose outcome shock is
positive move just above it. Two things follow. The density of the running
variable jumps at the cutoff, and the units just above have better shocks
than the units just below. For any bandwidth inside the window, the second
effect adds `(4/3) * 0.3 * sqrt(2 / pi)`, about 0.32, to the jump in
expectation.

```python
rd = sp.dgp_rd(n=4000, effect=0.3, seed=1)
round(sp.rdrobust(rd, y="y", x="x", c=0).estimate, 4)
# 0.3148
round(sp.rddensity(rd, x="x", c=0).pvalue, 4)
# 0.7437

sorted_rd = sp.dgp_rd(n=4000, effect=0.3, seed=1, manipulation=0.4)
round(sp.rdrobust(sorted_rd, y="y", x="x", c=0).estimate, 4)
# 0.6099
round(sp.rddensity(sorted_rd, x="x", c=0).pvalue, 4)
# 0.0103
```

The estimate doubles, and the density test notices. `sp.rdrobust` runs that
test itself and warns about sorting. A `continuity_violation` is different.
It shifts the estimate by exactly `c` in the sharp design and leaves the
density alone, so no test on the running variable can see it.

### Spillovers onto the donor pool

```python
def sc(df):
    return sp.synth(df, outcome="y", unit="unit", time="time",
                    treated_unit=0, treatment_time=20, placebo=False)

round(sc(sp.dgp_synth(effect=1.0, seed=3)).estimate, 4)
# 1.2268
round(sc(sp.dgp_synth(effect=1.0, seed=3, spillover=0.4)).estimate, 4)
# 0.8268
```

The donors gain 0.4 after the treatment date and nothing changes before it.
The synthetic control weights are fitted on the pre-period, so they stay the
same, and they sum to one. The estimate therefore falls by exactly 0.4. The
pre-period fit is identical in both runs, so it cannot warn you.

A `level_shift` is the opposite case. With `level_shift=4.0` the treated
unit sits above every donor, the pre-period RMSE rises from 0.32 to 2.58,
and the estimate rises from 1.23 to 4.05. Here the pre-period fit is the
diagnostic.

### Overlap

With `overlap_violation=1.0`, every unit with `x1 > 1` is treated, so there
is no control to compare them with:

```python
obs = sp.dgp_observational(n=2000, effect=0.5, seed=0, overlap_violation=1.0)
obs.groupby(obs["x1"] > 1.0)["treatment"].mean().round(3).to_dict()
# {False: 0.496, True: 1.0}
```

A logit propensity model does not see this. It is fitted to a step it cannot
represent, so it smooths over it. In this sample the largest fitted score is
0.92, so checks on the fitted scores stay quiet. `sp.ipw` therefore also
checks the covariates themselves. It cuts each one into quantile bins and
counts the units whose bin holds no unit of the other arm:

```python
fit = sp.ipw(obs, y="y", treat="treatment", covariates=["x1", "x2"], seed=0)
# AssumptionWarning: ipw: 26% of the treated units (300) have values of 'x1'
# (from 1.03 to 3.066) where the sample has no controls. ...
fit.model_info["covariate_support"]["share"]
# 0.2613...
```

The estimate is still close to 0.5, because the effect is constant and the
outcome model extrapolates well. The warning says where that extrapolation
happens. The check is univariate and coarse in small samples (bins hold at
least 50 units), so silence does not prove overlap.

### Selection on unobservables

Treatment in `sp.dgp_observational` is a draw with probability
`propensity_score`. Think of it as `1{V < e(X)}` for a uniform `V`. Then
`U = treatment - e(X)` depends only on `V` and the covariates, so it exists
before treatment, and the frame leaves it out. `hidden_confounding=c` adds
`c * U` to the outcome. Units that took the treatment more than their
covariates predict now have higher outcomes for reasons other than
treatment. At every value of the covariates the treated average of `U` is
higher than the control average by exactly 1. Any estimator that adjusts
for `x1` and `x2` is then off by `c`:

```python
base = sp.dgp_observational(n=2000, effect=0.5, seed=0)
bad = sp.dgp_observational(n=2000, effect=0.5, seed=0, hidden_confounding=0.4)
for d in (base, bad):
    ipw = sp.ipw(d, y="y", treat="treatment", covariates=["x1", "x2"], seed=0)
    ols = sp.regress("y ~ treatment + x1 + x2", data=d)
    print(round(ipw.estimate, 4), round(ols.params["treatment"], 4))
# 0.4631 0.4609
# 0.8631 0.8609
```

Both estimates move by 0.4, and nothing in the frame shows it. Balance
and overlap look the same as in the base frame, because the covariates and
the treatment did not change. Only a sensitivity analysis
(`sp.sensemakr`, `sp.evalue`, `sp.oster_bounds`) speaks to this violation,
and it says how strong an unmeasured confounder would have to be, not
whether one exists.

## What these data are not

The generators are simple on purpose. Effects are constant or mildly
heterogeneous, errors are normal, and the violations are linear. A method
that does well here has passed a necessary check, not a sufficient one.
Results on these data say how an estimator behaves under a stated model.
They do not say that a real study satisfies the assumptions.
