# Simulated data with a known answer

A method comparison, a classroom demonstration and an evaluation of an AI
agent all need the same thing: data where the true effect is known. The
`sp.dgp_*` functions generate such data for the common designs. Each one
takes a `seed`, returns a `DataFrame`, and stores the truth in `df.attrs`.

Every number printed below comes from running the code. The test
`tests/test_simulated_data_guide.py` runs the same calls and checks them.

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
assumption fails. Three switches make an assumption fail by an amount you
choose.

| Switch | What it does | Assumption that fails |
| --- | --- | --- |
| `sp.dgp_did(anticipation=k)` | Eventually-treated units get their effect `k` periods before the recorded adoption date | No anticipation |
| `sp.dgp_did(trend_violation=b)` | Eventually-treated units get the extra trend `b * time` | Parallel trends |
| `sp.dgp_iv(exclusion_violation=c)` | Every instrument enters the outcome directly with coefficient `c` | Exclusion restriction |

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

## What these data are not

The generators are simple on purpose. Effects are constant or mildly
heterogeneous, errors are normal, and the violations are linear. A method
that does well here has passed a necessary check, not a sufficient one.
Results on these data say how an estimator behaves under a stated model.
They do not say that a real study satisfies the assumptions.
