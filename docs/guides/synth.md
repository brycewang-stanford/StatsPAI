# Synthetic Control — 20 methods, one package

StatsPAI bundles a synthetic-control workflow with 20 estimator entry
points, 6 inference strategies, automatic comparison, power analysis,
sensitivity diagnostics, and report helpers. Validation strength varies
by method and is reported through method-level metadata and the JSS
evidence ledger.
Validation status remains method-specific; broad API coverage is not a
blanket parity claim.

**Learn the method.** [Chapter 25](https://brycewang-stanford.github.io/statspai-book/chapters/25-synthetic-control.html) of the free book
*Causal Inference with AI Agents*, with code in Python, Stata and R.

## Quick start

```python
import statspai as sp

# Load the California Proposition 99 dataset (Abadie et al. 2010 style)
df = sp.synth.california_tobacco()

# Classic SCM (Abadie, Diamond & Hainmueller 2010)
res = sp.synth(
    df, outcome='cigsale', unit='state', time='year',
    treated_unit='California', treatment_time=1989,
    method='classic',
)
print(res.summary())
```

`sp.synth()` is the unified dispatcher — switch `method=` to run any
of the 20 variants with the same API and return type.

## The 20 methods

| `method=` | Paper | When to use |
|---|---|---|
| `classic` | Abadie, Diamond & Hainmueller (2010) | Baseline. One treated unit, few pre-periods, good donor fit. |
| `penalized` / `ridge` | Doudchenko & Imbens (2016) | When classic weights are unstable; ridge improves extrapolation. |
| `demeaned` | Ferman & Pinto (2021) | When unit fixed effects are large; demean before matching. |
| `unconstrained` / `elastic_net` | Doudchenko & Imbens (2016) | When negative/unbounded weights are theoretically justified. |
| `augmented` / `ascm` | Ben-Michael, Feller & Rothstein (2021) | When no exact pre-treatment fit exists; bias-corrects classic SCM. Several treated units with one date (averaged, as `augsynth` does), `progfunc='ridge'/'none'`, `scm=`, `fixedeff=`, `covariates=`. |
| `sdid` | Arkhangelsky et al. (2021) | Combines DID & SCM; robust to effect heterogeneity. |
| `factor` / `gsynth` | Xu (2017) | Multiple treated units + interactive fixed effects. |
| (`sp.fect`, not a `method=` value) | Liu, Wang & Xu (2024) | Staggered / reversible treatment with many treated units: untreated-cell imputation under two-way FE, interactive FE (`r` factors) or matrix completion (`lam`); by-period ATT path, unit bootstrap / jackknife SEs. |
| `staggered` | Ben-Michael, Feller & Rothstein (2022) | Heterogeneous adoption times. |
| `mc` | Athey et al. (2021) | Many missing cells; matrix completion via nuclear norm. |
| `discos` | Gunsilius (2023) | When treatment affects the whole distribution, not just the mean. Needs individual rows (several per unit and period). |
| `multi_outcome` | Sun (2023) | Multiple correlated outcomes; borrows strength across. |
| `scpi` | Cattaneo, Feng & Titiunik (2021) | Need honest prediction intervals, not placebo p-values. |
| `bayesian` | Vives & Martinez (2024) | Want full posterior; Dirichlet prior + MCMC credible intervals. |
| `bsts` / `causal_impact` | Brodersen et al. (2015) | Structural TS with level/trend and a normal prior on the donor coefficients. The sampler of R `CausalImpact` is `sp.causal_impact`. |
| `penscm` | Abadie & L'Hour (2021) | Many similar donors; pairwise discrepancy penalty ensures interpretability. |
| `fdid` | Li (2024) | Want a *subset* of donors, not weights — simple to communicate. Two standard errors: [see below](#two-standard-errors-for-forward-did). |
| `cluster` | Rho (2024) | Large donor pool; cluster first, then SCM within best cluster. |
| `sparse` / `lasso` | Amjad, Shah & Shen (2018) | High-dimensional donors; L1 picks a handful. |
| `kernel` | RKHS / MMD matching | Nonlinear donor relationships. |
| `kernel_ridge` | Kernel ridge regression | Nonlinear, unconstrained, regularised. |

### Missing and non-finite outcomes

Every method checks the outcome panel before it fits. An `inf` in the
outcome, or a treated unit whose outcome is missing in any period, raises
`DataInsufficient`: the weights are fitted to the treated unit's own
pre-period path, so a gap there cannot be filled by the method. A donor
with a missing period is dropped with an `AssumptionWarning` and listed in
`result.model_info['dropped_donors']`. `method='sdid'` and `'gsynth'` need
a balanced panel and refuse such a donor instead; `method='mc'` keeps it,
since matrix completion is built for missing cells.

### Predictors of the classic estimator (the ADH recipe)

Without predictors, `method='classic'` matches on the pre-treatment
outcomes alone. To match on covariates as Abadie, Diamond and Hainmueller
do, pass `covariates=` (pre-treatment means of the listed columns) or
`special_predictors=`, a list of `(column, periods, op)` tuples. `periods`
is one period, a list of periods, or `slice(first, last)` with both ends
included; `op` is `'mean'` or `'sum'`. This is the Proposition 99
specification of Abadie et al. (2010):

```python
df = sp.datasets.california_prop99()
adh = [
    ("lnincome", slice(1980, 1988), "mean"),
    ("age15to24", slice(1980, 1988), "mean"),
    ("retprice", slice(1980, 1988), "mean"),
    ("beer", slice(1984, 1988), "mean"),
    ("cigsale", 1975, "mean"),
    ("cigsale", 1980, "mean"),
    ("cigsale", 1988, "mean"),
]
r = sp.synth(
    df, outcome="cigsale", unit="state", time="year",
    treated_unit="California", treatment_time=1989,
    special_predictors=adh,
    v_method="regression",   # Stata synth's default V; omit for the nested search
)
r.model_info["weights"]            # Colorado 0.356, Utah 0.344, Nevada 0.217, Connecticut 0.083
r.model_info["predictor_balance"]  # treated, synthetic and donor-mean values
```

`v_method='regression'` takes the predictor weights V from a regression, as
Stata `synth` does without its `nested` option, and reproduces its donor
weights and pre-treatment RMSPE (2.0378503). The default with predictors is a
nested search: it chooses V so that the donor weights fit the pre-treatment
outcomes best. It is slower, about a minute and a half here with the 38
placebos in one process; `n_jobs=-1` fits them in parallel.

That problem has many local optima. Since 1.66 the default looks for the global
one, as R `MSCMT` does. On the real Basque data it gives an effect of −0.876 with
a pre-treatment RMSPE of 0.0759. The earlier default stopped at −0.745 and 0.0816
([same data, several packages](../tasks/synthetic-control-python-packages.md)).
`v_search="multistart"` runs that earlier search, which is quicker. So does an
option that only it has: a ridge penalty, `n_random_starts=`,
`standardize_predictors=False` or `perfect_fit="legacy"`.
`model_info["v_search"]` says which one ran. With more than 15 predictors the
global search can take minutes per fit, and it says so before it starts.

### One treated series: `sp.causal_impact`

`sp.causal_impact` takes one series and its control series in long form
(one row per period). Since 1.62 the default `method="bsts"` fits the model
of R `CausalImpact` 1.4.1. It is a Bayesian local level plus a
spike-and-slab regression on the controls, fitted by MCMC on data
standardised with the pre-period moments, with the same priors, burn-in
rule and summary table.

```python
res = sp.causal_impact(df, y="sales", time="week", intervention_time=40,
                       covariates=["ad_spend", "traffic"])
res.model_info["summary"]        # CausalImpact's table: Average, Cumulative
res.model_info["coefficients"]   # inclusion probability, mean, sd per control
```

`estimate`, `se` and `ci` are the posterior mean, sd and interval of the
average effect. `pvalue` is CausalImpact's one-sided posterior tail-area
probability. `niter` (default 1000), `burnin` (default `SuggestBurn(0.1)`)
and `prior_level_sd` (default 0.01) mean what they mean in R. R always
seeds `bsts` with 1. Our `seed` drives our own stream, so digits differ from
R by Monte Carlo error. The posterior was checked against R `bsts` by 20
seeds per side (T3), and a run at the defaults lands within 0.06 posterior
sd of `CausalImpact()`. There is no seasonal component and no dynamic
regression.

`method="plugin"` keeps the model that was the default up to 1.61, a
regression with an AR(1) state and frequentist intervals. Its numbers are
unchanged.

## Inference strategies

| Strategy | Call | When |
|---|---|---|
| Placebo (in-space) | default | Always available; exchangeable donor pool. |
| Conformal | `method='conformal'` or `conformal_synth()` | Want finite-sample coverage guarantees (Chernozhukov et al. 2021). |
| Prediction intervals | `scpi()` | Account for parameter + residual + design uncertainty. |
| Bootstrap / jackknife | SDID internal | Inference for SDID. |
| Placebo distribution | `sdid(ci_method='placebo')` | SDID with one treated unit; no normal quantile. |
| Bayesian posterior | `bayesian_synth()` | Full credible intervals from MCMC. |
| BSTS posterior | `bsts_synth()` | Kalman filter / smoother posterior draws. |

### Placebo p-values and covariate specifications (classic SCM)

- **p-value.** The in-space placebo p-value is the treated unit's rank among
  itself and its `J` placebos, divided by `J + 1`: a treated unit ranked 3rd
  of 39 gets `3/39`.
- **Confidence interval.** `ci` is the interval that p-value implies: the
  constant effects `C` for which the same rank test, applied after
  subtracting `C` from the treated unit's post-treatment outcomes, does
  not reject (Firpo and Possebom 2018). Zero is outside it exactly when
  the p-value is below `alpha`. It is not symmetric around the estimate
  and is not `estimate -/+ z * se`. With fewer than `1 / alpha - 1`
  donors (19 at 5%) the test cannot reject anything and the interval is
  `(-inf, inf)`; that is the information in the data, not a failure.
  The normal interval around the placebo spread that `ci` held through
  1.38.0 is in `model_info['ci_normal']`.
- **Speed.** With `covariates=` / `special_predictors=` every placebo
  re-solves the nested V-W problem. Pass `n_jobs=-1` to fit placebos in
  parallel; results are bit-identical to the serial loop.
- **Convex hull.** `model_info['in_predictor_hull']` reports (by exact linear
  programming) whether the treated unit's predictors lie inside the donors'
  convex hull. If they do, infinitely many weight vectors fit the predictors
  exactly. The default then takes the one with the best pre-treatment
  outcome fit. With `v_search='multistart'` the rule is
  `perfect_fit='legacy'`: for each V, the minimum-norm weights among those
  that fit equally well.
- **`perfect_fit='exact_balance'`** is the rule of the default. It balances
  *every* predictor exactly and picks the best pre-treatment outcome fit
  among those weights, a convex problem solved in well under a second. On
  Prop 99 with four covariates and Montana as the treated unit the
  pre-treatment sum of squares is 12,417 under this rule and 34,345 under
  `v_search='multistart'`; for Georgia it is 122 against 1,203.

### Two standard errors for forward DID

`method='fdid'` reports the same estimate as Stata `fdid` and, by default,
another standard error.

```python
W = dict(outcome="cigsale", unit="state", time="year",
         treated_unit="California", treatment_time=1989, method="fdid")
df = sp.datasets.california_prop99()
sp.synth(df, **W).se                  # 9.94, spread of the placebos
sp.synth(df, placebo=False, **W).se   # 0.46, Li (2024), what Stata prints
```

The estimate is -13.65 packs in both calls.

- **Placebo (default).** The estimator runs on each donor as if it had been
  treated. `se` is the standard deviation of those effects and `pvalue` the
  treated unit's rank among them (0.13 here). This is the size of effect the
  method finds where there is none. It covers the choice of donors, dependence
  over time, and a unit drifting away from its controls. It needs donors
  comparable to the treated unit. If they are harder to fit, it is too wide.
- **Li (2024), `placebo=False`.** The formula is `s * sqrt(1/T0 + 1/T1)`, with
  `s` the pre-treatment RMSE, `T0` periods before and `T1` after. It uses the
  treated unit alone. It treats the errors around the fit as uncorrelated over
  time, with the same variance after the treatment, and the donors as given.
  Forward selection picks the donors that make `s` small, and the formula does
  not correct for that.

In a simulation with 15 donors that follow the same model as the treated unit,
20 periods before and 10 after, 95% intervals covered the true effect this
often (1,000 samples):

| Errors | Placebo | Li (2024) |
|---|---|---|
| Independent over time | 95% | 84% |
| Autocorrelation 0.5 | 95% | 59% |
| Autocorrelation 0.8 | 94% | 37% |

Use `placebo=False` to reproduce a Stata result or the paper's formula, and say
so next to the number. `sp.geolift(method='fdid')` runs without placebos unless
you pass `placebo=True`, so it reports the formula.

### Staggered adoption and covariates with SDID

`sp.sdid` has two interfaces. `treated_unit=` / `treatment_time=` is the block
design of R `synthdid`. `treat=` takes a 0/1 indicator, as Stata's
`sdid Y unit time W`, and follows Stata `sdid` (Clarke, Pailañir, Athey and
Imbens 2024): units may adopt at different periods, each adoption cohort is
fitted against the never-treated units, and the cohort effects are averaged
by treated units × post periods.

```python
import statspai as sp

res = sp.sdid(df, outcome="y", unit="country", time="year",
              treat="w", se_method="jackknife")
res.model_info["tau_by_cohort"]   # adoption, tau, se, n_treated, T_post, weight

res = sp.sdid(df, outcome="y", unit="country", time="year", treat="w",
              covariates=["lngdp"], covariate_method="projected",
              se_method="bootstrap", seed=1)
```

- `covariate_method="projected"` removes `X β`, with `β` from a two-way
  fixed-effects regression on the never-treated units. Stata's default,
  `optimized`, is not implemented, so the method must be named.
- The jackknife is deterministic and matches Stata to 1e-13; it needs two
  treated units in every cohort. The bootstrap needs more than one treated
  unit when there is a single cohort, and the placebo more never-treated than
  treated units — the same refusals as Stata. `se_method="noinference"`
  returns the point estimate only.
- `sp.did(method="sdid")` reads cohorts from its `treat` column (first
  treated period, 0 = never) and uses this path when there are several.

### One treated unit: the interval of SDID

With one treated unit the placebo standard error is the spread of as many
numbers as there are controls. It is right on average and noisy, so
1.96 standard errors cover too little. In 10,000 simulated panels with 20
controls the default interval covered 92.2%. R `synthdid` gives the same
estimate and the same placebo estimates, and covers 92.9% against our 92.8%
on the same 1,000 panels, so this is the method and not the port.

`ci_method="placebo"` drops the normal quantile and reads the interval and
the p-value from the placebo estimates themselves, as Conley and Taber do for
few treated groups [@conley2011inference]. Every control is a placebo once,
with the other controls as its donors, as in the placebo standard error.
Imbens and Viviano [@imbens2023identification] propose placebo inference for
SDID in a different design, where the placebo units are set aside and are no
donors. The interval covered 94.1% on those panels, and 94.9%
against 93.6% with 40 controls. It is meant for one treated unit. With three
treated units and 20 controls both intervals covered 92.5%.

```python
df = sp.datasets.california_prop99()
res = sp.sdid(df, outcome="cigsale", unit="state", time="year",
              treated_unit="California", treatment_time=1989,
              se_method="placebo", ci_method="placebo", seed=1)
res.ci, res.pvalue
res.model_info["placebo_distribution"]   # one estimate per control
```

On Proposition 99 the default interval is (-37.0, 5.8) with p = 0.153, and
the placebo interval is (-47.4, 16.1) with p = 0.051. The estimate and the
standard error are the same in both. A 95% interval needs at least 19
controls; with fewer it is unbounded, because no effect can be rejected.
The default stays the normal interval, as in R and Stata.

## Research workflow

### Run all methods at once

```python
comp = sp.synth_compare(df, outcome='cigsale', unit='state', time='year',
                        treated_unit='California', treatment_time=1989)
comp.plot()                # overlay all counterfactuals
comp.summary_table()       # ATT, pre-RMSPE, p-value per method
best = sp.synth_recommend(comp)   # auto-pick best by pre-fit + robustness
```

### Power analysis before you commit

```python
power = sp.synth_power(df, outcome='cigsale', unit='state', time='year',
                       treated_unit='California', treatment_time=1989,
                       effect_sizes=[2, 5, 10, 15, 20], n_sims=500)
sp.synth_power_plot(power)

# What's the minimum detectable effect at 80% power?
mde = sp.synth_mde(df, outcome='cigsale', ..., target_power=0.80)
```

### Sensitivity suite

```python
sens = sp.synth_sensitivity(res)            # one-shot: LOO + time + donor + RMSPE
sp.synth_sensitivity_plot(sens)

# or individual components
sp.synth_loo(res)                # leave-one-donor-out
sp.synth_time_placebo(res)       # backdate the treatment time
sp.synth_donor_sensitivity(res)  # random donor-pool subsampling
sp.synth_rmspe_filter(res)       # drop high-residual placebos
```

### Structured report helper

```python
sp.synth_report(res, format='markdown')   # 'text' | 'markdown' | 'latex'
sp.synth_report_to_file(res, 'analysis.md')
```

Produces: abstract, method, weights, placebo distribution, sensitivity,
references — directly pasteable into a paper or appendix.

## Canonical datasets

StatsPAI ships the three canonical SCM datasets as realistic simulations
(same structure as the published data; use for teaching and unit tests):

```python
sp.synth.california_tobacco()      # Prop 99 (1989)
sp.synth.german_reunification()    # Abadie, Diamond & Hainmueller (2015)
sp.synth.basque_terrorism()        # Abadie & Gardeazabal (2003)
```

For real published data, use the `causaldata` R package or the authors'
replication files — StatsPAI does not redistribute copyrighted data.

## Choosing a method

If you are unsure, run `sp.synth_compare(...)` and inspect:

1. **Pre-RMSPE** — lower is better fit.
2. **Consistency across methods** — if classic/ASCM/SDID/MC agree, the
   answer is robust. If they disagree, inspect why.
3. **Placebo distribution** — is the treated-unit effect extreme relative
   to placebos?

Then run `sp.synth_sensitivity(best)` to stress-test the winner.

## References

- Abadie, Diamond & Hainmueller (2010). *JASA* 105(490).
- Abadie & L'Hour (2021). *JASA* 116(536).
- Amjad, Shah & Shen (2018). *JMLR* 19(22).
- Arkhangelsky, Athey, Hirshberg, Imbens & Wager (2021). *AER* 111(12).
- Athey, Bayati, Doudchenko, Imbens & Khosravi (2021). *JASA* 116(536).
- Ben-Michael, Feller & Rothstein (2021). *JASA* 116(536).
- Brodersen, Gallusser, Koehler, Remy & Scott (2015). *AOAS* 9(1).
- Cattaneo, Feng & Titiunik (2021). *JASA* 116(536).
- Chernozhukov, Wüthrich & Zhu (2021). *JASA* 116(536).
- Doudchenko & Imbens (2016). NBER WP 22791.
- Ferman & Pinto (2021). *Quantitative Economics* 12(4).
- Gunsilius (2023). *Econometrica* 91(3).
- Li (2024). Forward Difference-in-Differences.
- Rho (2024). Cluster Synthetic Control Methods.
- Sun (2023). *ReStat* forthcoming.
- Vives & Martinez (2024). *JCGS* forthcoming.
- Xu (2017). *Political Analysis* 25(1).

<!-- AGENT-BLOCK-START: synth -->

## For Agents

**Pre-conditions**
- panel data in long form (unit × time × outcome)
- single treated unit (classic) or a treatment-timing column (staggered)
- ≥ 10 donor (untreated) units with similar pre-treatment trajectories
- ≥ 10 pre-treatment periods (fewer → large weight on any one year)

**Identifying assumptions**
- Treatment effect on the treated is identified by the counterfactual implicit in the donor weights
- No spillover from treated unit to donors (SUTVA)
- Donor pool contains units whose outcomes plausibly track the treated counterfactual
- Pre-treatment fit (RMSPE) is small relative to post-treatment effect for placebo inference

**Failure modes → recovery**

| Symptom | Exception | Remedy | Try next |
| --- | --- | --- | --- |
| Pre-treatment RMSPE > post-treatment effect | `AssumptionWarning` | Poor pre-fit — switch to method='demeaned'/'augmented' or enlarge donor pool. | `sp.synth` |
| Placebo p-value ≥ 0.1 despite visible gap | `AssumptionWarning` | Use inference='conformal' (valid under weak assumptions) or report ranked placebo statistic. | `sp.synth` |
| All weight concentrated on one donor | `AssumptionWarning` | Interpolation bias risk — check method='elastic_net' or augmented SCM. | `sp.synth` |
| Treated unit outside donor convex hull | `IdentificationFailure` | Extrapolation needed — use method='unconstrained' or 'augmented'. | `sp.synth` |

**Alternatives (ranked)**
- `sp.sdid`
- `sp.did`
- `sp.matrix_completion`
- `sp.causal_impact`

**Typical minimum N**: 10

<!-- AGENT-BLOCK-END -->
