# Treatment that switches off and on again

A subsidy is granted, withdrawn and granted again. A firm joins a programme,
leaves it and comes back. A country democratizes and slides back. In each case
the treatment indicator goes 0, 1, 0, 1 inside one unit, and the estimators
most people reach for first cannot use that panel.

This page shows why, and which StatsPAI estimators take the 0/1 path as it is.

## Why the cohort estimators do not apply

Callaway-Sant'Anna, Sun-Abraham, the imputation estimators, ETWFE and stacked
DiD all describe a unit by one number, the period it was first treated. That
description assumes treatment is absorbing. Stata `csdid` and R `did` make the
same assumption, so the limit is in the method and not in any one package.

When a unit leaves treatment, its later periods are still counted as treated.
Nothing fails and nothing warns, because the estimator never sees the 0/1
column.

Check the panel before choosing anything.

```python
import numpy as np, pandas as pd, statspai as sp

def panel(carry, n=1800, T=14, seed=0):
    """A third never treated, a third enters at 4 and stays, a third is
    treated in 4-6, out in 7-9 and back from 10. The effect is 1.5 while
    treated; after an exit a share `carry` of it survives each period."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        a, eff = rng.normal(), 0.0
        for t in range(1, T + 1):
            d = 0 if i % 3 == 0 else int(t >= 4) if i % 3 == 1 else int(4 <= t <= 6 or t >= 10)
            eff = 1.5 if d else eff * carry
            rows.append({"id": i, "time": t, "d": d,
                         "y": a + 0.3 * t + eff + rng.normal(scale=0.5)})
    df = pd.DataFrame(rows)
    df["g"] = np.where(df["id"] % 3 == 0, 0, 4)   # first-treatment period
    return df

df = panel(carry=0.0)
print(sp.check_absorbing(df, id="id", time="time", treat="d").summary())
# treatment is NOT absorbing: 600 of 1800 units (33.3%) turn treatment off again ...

sp.callaway_santanna(df, y="y", g="g", t="time", i="id").estimate   # 1.34, truth 1.5
```

`sp.did` and `sp.did_workflow` refuse a 0/1 column that reverts and name the
estimators below. `sp.callaway_santanna` cannot refuse, since it is handed the
cohort column only.

## Three questions, not one

With an absorbing treatment "the effect" has one meaning. Here it has three,
and they have different answers.

1. **What does entering treatment do, for as long as the unit stays in?**
2. **What does leaving do?** How much of the effect survives an exit, and for
   how long?
3. **What did the path the unit actually followed do**, compared with never
   changing status?

The estimators differ in which question they answer and in what they assume
about carry-over, the part of the effect that outlives the treatment.

| Estimator | Question | Assumption on carry-over |
| --- | --- | --- |
| `sp.did_multiplegt_dyn` (de Chaisemartin and D'Haultfœuille) | 3, and 1 and 2 with `by_path=` | none |
| `sp.lp_did(nonabsorbing=L)` (Dube, Girardi, Jordà and Taylor) | 1 | effects stop changing `L` periods after an entry or exit |
| `sp.lp_did(first_treatment=True)` | 1, first spell only | none |
| `sp.panel_match` (Imai, Kim and Wang) | 1 with `qoi="att"`, 2 with `qoi="art"` | none beyond `lag` periods |
| `sp.fect` (Liu, Wang and Xu) | 1, averaged over all treated periods | none at all, and it tests this |
| `sp.did_multiplegt` (DID_M) | effect in the period of the switch | no dynamic effects |

## The same panel through each estimator

Two versions of the panel above. In the first the effect vanishes the period
after an exit. In the second 60 percent of it survives each period, so a unit
that left one, two and three periods ago still carries 0.90, 0.54 and 0.32.
The effect of being treated is 1.5 in both.

| | no carry-over | carry-over 0.6 |
| --- | --- | --- |
| `callaway_santanna` on the cohort column | 1.34 | 1.42 |
| `did_multiplegt_dyn`, path "stays in", lags 0 to 6 | 1.52 to 1.58 | 1.52 to 1.58 |
| `did_multiplegt_dyn`, path "leaves and returns", lags 3 to 5 | 0.02, 0.05, 0.04 | 0.92, 0.59, 0.37 |
| `lp_did(nonabsorbing=2)`, lags 0 to 4 | 1.50 to 1.52 | 1.31 to 1.35 |
| `lp_did(nonabsorbing=3)`, lags 0 to 4 | 1.53 to 1.57 | 1.53 to 1.57 |
| `lp_did(first_treatment=True)`, lags 0 to 4 | 1.53 to 1.57 | 1.53 to 1.57 |
| `panel_match(qoi="att")`, leads 0 to 2 | 1.53 (0.06) | 1.42 (0.06) |
| `panel_match(qoi="art")`, leads 0 to 2 | −1.51, −1.50, −1.48 | −0.61, −0.96, −1.16 |
| `fect` | 1.52 (0.02) | 1.32 (0.02) |
| `fect` carry-over test, p-value | 0.57 | 0.00 |

Three things to read off the table.

**The path-by-path event study answers all three questions.** For the units
that leave and return, lags 3 to 5 are the periods spent outside. The row
reads 0.92, 0.59, 0.37 against a truth of 0.90, 0.54, 0.32. That is the
carry-over itself, estimated without assuming anything about it.

**A stabilization window that is too short shows.** With `nonabsorbing=2` a
unit that left three periods ago counts as clean. It still carries 0.32, so
its re-entry looks smaller than it is and the estimate drops to about 1.33.
`nonabsorbing=3` removes those observations and returns 1.55. Refit with a
longer window. If the estimates move, the window was too short.

**Estimators that assume no carry-over are biased when there is some, and
`fect` says so.** Its estimate falls from 1.52 to 1.32 and its carry-over test
rejects. `panel_match` with `lag=3` matches a returning unit on its three
periods outside and takes its starting point for clean, though it still
carries 0.32. Its ATT falls to 1.42.

## The calls

### `sp.did_multiplegt_dyn`: no assumption on carry-over

```python
dyn = sp.did_multiplegt_dyn(df, y="y", group="id", time="time", treatment="d",
                            dynamic=6, placebo=2, by_path=2, seed=1)
for p in dyn.model_info["by_path"]:
    print(p["path"], p["n_switchers"])
    print(p["event_study"][["relative_time", "att", "se"]])
```

Each unit is compared, from the period it first changes status, with units
that have not changed yet. The effect at lag ℓ is the effect of the path
followed over ℓ+1 periods against staying put. Pooled over paths that is a
mixture, since some units are back at 0. `by_path=` separates them, and it is
the option to use when the question is about exit or return.

StataNow's `xtswitchdid` implements the same estimator. `sp.did_multiplegt_dyn`
reproduces the effects, the average total effect and the joint placebo test
that its manual prints. Two settings matter when you compare them. Keep the
rows of a year in which every outcome is missing, so that horizons count
calendar years. And compare raw effects (`raw` in Stata, the default here) if
some outcomes are missing, because the two commands then count the normalizing
dose differently.

### `sp.lp_did`: effect of entering and staying in

```python
r = sp.lp_did(df, y="y", unit="id", time="time", treatment="d",
              horizons=(-2, 5), nonabsorbing=3)
r.model_info["event_study"]          # one row per horizon
r.model_info["pooled"]["post"]       # average over the post window

first = sp.lp_did(df, y="y", unit="id", time="time", treatment="d",
                  horizons=(-2, 5), first_treatment=True)
```

`nonabsorbing=L` assumes the effect of an entry or exit stops changing after
`L` periods. An entry is a treated event when the unit's status was stable for
`L` periods before it and the unit stays in through the horizon. An exit is
not an event. It makes the unit unclean for `L` periods, after which the unit
is a control again. So is a unit that has been treated, without change, for
`L` periods.

`first_treatment=True` keeps each unit's first entry and compares it with
not-yet-treated units (`clean_controls="never_treated"` for never-treated
ones). It needs no stabilization assumption and gives up every later spell.

Both reproduce Stata `lpdid` with its `nonabsorbing()` option. Called with
neither argument on a panel that reverts, `sp.lp_did` warns: every entry is
then an event whether or not the unit stays in, and the lags mix treated and
untreated periods.

By default `sp.lp_did` averages effects with variance weights, which favour
periods where treated and control units are balanced. Add `reweight=True` for
the equally weighted ATT, every treated observation counting the same
(`lpdid`'s `rw`). Report it when effects may differ across entry dates.

The sample shrinks as the horizon grows, so a path can move because units
drop out. Add `fixed_sample=True` to keep the same observations throughout
(`lpdid`'s `nocomp`), and compare the two paths.

Changes are measured from the period before entry. `pre_mean=3` measures them
from the mean of the last three periods, which is steadier when the outcome is
noisy (`lpdid`'s `pmd`). With `nonabsorbing=L` those periods must be clean too.

`controls=`, `y_lags=` (outcome lags), `dy_lags=` (lagged changes) and
`absorb=` (categorical effects) add covariates, as in `lpdid`. With
`y_lags=k` the leads down to -k are fitted exactly and come back as NaN, so
look at deeper leads.

P-values and limits use Student t with G − 1 degrees of freedom, G the number
of clusters, as `lpdid` does (`crit_dist="normal"` gives normal ones).
With few clusters, or few treated ones, add `n_boot=9999` for wild cluster
bootstrap p-values and intervals (`lpdid`'s `bootstrap()`).

#### Shocks that last one period

A hurricane or a strike is 1 in one period and 0 after it, and its effect can
last. The return to 0 is not an exit. Add `one_off=True`, with either call.

```python
storm = sp.lp_did(df, y="y", unit="id", time="time", treatment="hit",
                  horizons=(-2, 5), nonabsorbing=4, one_off=True)
```

Every 1 is then an event. With `nonabsorbing=L` it needs no other shock in the
`L` periods before it nor up to the horizon, and the whole window must be in
the data. With `first_treatment=True` only the first shock counts, and a unit
hit again inside the horizon stays in, so late lags include later shocks.
Without `one_off=True` a unit must stay treated through the horizon, and no
lag after 0 can be estimated. This is `lpdid`'s `oneoff`.

### `sp.panel_match`: entry and exit as separate estimands

```python
att = sp.panel_match(df, y="y", treat="d", id="id", time="time",
                     lag=3, lead=[0, 1, 2], qoi="att",
                     refinement="none", se_method="conditional")
art = sp.panel_match(df, y="y", treat="d", id="id", time="time",
                     lag=3, lead=[0, 1, 2], qoi="art",
                     refinement="none", se_method="conditional")
```

Each unit that switches is matched to units with the same treatment history
over the last `lag` periods. `qoi="art"` is the effect of leaving, against
units that stayed in. Pass `covariates=` with a refinement method to match on
more than the history.

### `sp.fect`: when exits wipe the slate clean

```python
f = sp.fect(df, y="y", treat="d", unit="id", time="time",
            vce="bootstrap", n_boot=200, seed=1, carryover_period=2)
f.model_info["carryover_test"]       # estimate, se, pvalue
```

`fect` imputes the untreated outcome of every treated observation from all
untreated ones, including a unit's own periods after an exit. That is
efficient and it is valid only without carry-over. `carryover_period=2` tests
the first two periods after exits. If the test rejects, use one of the
estimators above.

## Choosing

- Start with `sp.did_multiplegt_dyn(..., by_path=k)`. It assumes least and
  shows what happens after an exit.
- If the event study by path shows the effect gone within `L` periods of an
  exit, `sp.lp_did(nonabsorbing=L)` uses more of the data, and `sp.fect` more
  still when `L` is zero.
- Report the effect of leaving on its own (`sp.panel_match(qoi="art")`, or the
  outside periods of the path event study). It is rarely minus the effect of
  entering.

One caveat holds for every row of the table. Units usually leave for a reason,
often because the treatment was not working for them. Parallel trends then has
to hold for the leavers too, conditional on their history, and none of these
estimators can verify that. The placebo leads are the first check, and
`sp.honest_did` on the event study is the second.

## References

- de Chaisemartin, C. and D'Haultfœuille, X. (2024). Difference-in-Differences
  Estimators of Intertemporal Treatment Effects. *Review of Economics and
  Statistics*. [@dechaisemartin2024difference]
- de Chaisemartin, C. and D'Haultfœuille, X. (2020). Two-way fixed effects
  estimators with heterogeneous treatment effects. *American Economic Review*,
  110, 2964-2996. [@dechaisemartin2020two]
- Dube, A., Girardi, D., Jordà, Ò. and Taylor, A. M. (2025). A Local
  Projections Approach to Difference-in-Differences. *Journal of Applied
  Econometrics*, 40(7), 741-758. [@dube2025local]
- Imai, K., Kim, I. S. and Wang, E. H. (2023). Matching Methods for Causal
  Inference with Time-Series Cross-Sectional Data. *American Journal of
  Political Science*, 67, 587-605. [@imai2023matching]
- Liu, L., Wang, Y. and Xu, Y. (2024). A Practical Guide to Counterfactual
  Estimators for Causal Inference with Time-Series Cross-Sectional Data.
  *American Journal of Political Science*, 68, 160-176. [@liu2024practical]
