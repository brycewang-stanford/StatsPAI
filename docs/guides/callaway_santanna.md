# Staggered Difference-in-Differences — Callaway & Sant'Anna (2021)

StatsPAI implements the Callaway–Sant'Anna estimator from first
principles, matching the R `did` package's core functionality while
adding new convenience layers on top.

## Basic usage

```python
import statspai as sp

cs = sp.callaway_santanna(
    df,
    y='earnings',        # outcome
    g='first_treat',     # first-treatment period (0 = never-treated)
    t='year',            # time period
    i='worker_id',       # unit id
    estimator='dr',      # 'dr' (default), 'ipw', or 'reg'
    control_group='nevertreated',  # or 'notyettreated'
    anticipation=0,      # periods of anticipation (CS2021 §3.2)
)

print(cs.summary())
cs.detail              # one row per (group, time) with ATT + pointwise CI
cs.model_info['event_study']   # event-study aggregation
cs.model_info['pretrend_test'] # joint Wald pre-trend test (both p-values)
cs.model_info['conventions']   # base period, SE method, p-value convention
```

Two defaults differ from R `did` and Stata `csdid`, and `summary()` says
so. The base period is `'universal'` (both programs use `'varying'`): the
post-period ATT(g, t) are the same, the pre-period ones are not. The
pre-test p-value in `pretrend_test['pvalue']` carries a Hotelling-F
small-sample correction; the chi2 p-value the two programs print is
`pretrend_test['pvalue_chi2']` (0.1740 and 0.1681 on `mpdta`). To get
their numbers in one argument, see [One-argument parity](#one-argument-parity-parityr-stata-csdid2).

## Aggregation with uniform bands

The raw `callaway_santanna()` result is a grid of ATT(g, t) estimates.
Collapse to a scalar or an event-study curve with `aggte()`, which
layers the multiplier bootstrap on top (Rademacher weights, matching
the R `did` implementation) and returns *simultaneous* confidence
bands:

```python
es = sp.aggte(cs, type='dynamic',
              n_boot=500, random_state=0,
              balance_e=3)        # balance across cohorts for e ≤ 3

print(es.detail)
# relative_time  att  se  ci_lower  ci_upper  cband_lower  cband_upper ...
```

The `cband_lower` / `cband_upper` columns give a sup-t uniform band —
valid for simultaneous inference across the entire event window,
unlike the pointwise CI.

Other aggregation types:

| `type=` | Meaning |
| --- | --- |
| `'simple'` | cohort-share-weighted overall ATT |
| `'dynamic'` | event-study curve ATT(e) |
| `'group'` | per-cohort average ATT(g) |
| `'calendar'` | per-calendar-time ATT(t) |

## Bootstrap inference at the ATT(g, t) level

R's `att_gt()` defaults to a multiplier bootstrap; Stata's `csdid`
offers it as `wboot`. The same inference surface is available directly
on `callaway_santanna()`:

```python
cs = sp.callaway_santanna(
    df, y='y', g='first_treat', t='year', i='id',
    bstrap=True,            # multiplier-bootstrap SEs (R: bstrap, Stata: wboot)
    biters=999,             # replications        (R: biters, Stata: reps())
    cband=True,             # uniform sup-t bands  (R: cband)
    random_state=42,
)

cs.detail[['group', 'time', 'att', 'se', 'cband_lower', 'cband_upper']]
cs.model_info['crit_val_uniform']   # sup-t critical value (> 1.96)
```

Option mapping:

| StatsPAI | R `did::att_gt` | Stata `csdid` |
| --- | --- | --- |
| `bstrap=True` | `bstrap=TRUE` (default in R) | `wboot` |
| `biters=999` | `biters=999` | `reps(999)` |
| `cband=True` | `cband=TRUE` | (default with `wboot`) |
| `clustervars=['id', 'state']` | `clustervars=c("id", "state")` | `cluster(state)` |
| `boot_weight_type='mammen'` | — (R draws Rademacher) | `wbtype(mammen)` |

Note StatsPAI defaults to `bstrap=False`, R `did` to `bstrap=TRUE`. The
two are different estimators of the same variance, so compare like with
like: StatsPAI's analytic path reproduces R's **analytic** standard
errors (`aggte(..., bstrap=FALSE)`) exactly, and `bstrap=True`
reproduces R's default bootstrap up to the draw. These are
influence-function standard errors, not a delta-method approximation —
the aggregation carries both the covariance between ATT(g, t) cells and
the sampling variability of the estimated cohort-share weights.

The default multiplier weights are Rademacher (±1) because that is what
R `did` actually draws (`BMisc::multiplier_bootstrap`), its Mammen
citation notwithstanding.

### Two-level clustering

`clustervars` mirrors R's `mboot` convention: the unit id is always
implied, at most one *additional* time-invariant variable is allowed,
and clustering requires the bootstrap (analytic SEs would silently
understate within-cluster dependence, so `clustervars` without
`bstrap=True` raises):

```python
cs = sp.callaway_santanna(
    df, y='y', g='first_treat', t='year', i='id',
    bstrap=True, clustervars=['id', 'state'], biters=999, random_state=42,
)
es = sp.aggte(cs, type='dynamic')   # inherits the clustering automatically
```

### Few clusters: the cluster jackknife

The analytic influence-function SE and the multiplier bootstrap rest on the
same asymptotics, and both over-reject when there are few clusters or few
treated clusters [@karim2026improved]. `sp.cs_jackknife` deletes one cluster
at a time, refits every ATT(g, t) and the cohort shares, re-aggregates, and
reports the CV3 standard error with `t(R-1)` inference — the computation of
R `didjack` and Stata `csdidjack`:

```python
jk = sp.cs_jackknife(
    df, y='y', g='first_treat', t='year', i='id',
    type='simple', control_group='nevertreated', estimator='reg',
)
jk.se, jk.ci, jk.model_info['df']          # CV3 SE, t(R-1) interval, R-1
jk.model_info['analytic_se']               # the influence-function SE, for comparison
jk.detail                                  # one row per deleted cluster
```

Every `callaway_santanna` argument except the inference options passes
through. If deleting some cluster leaves the aggregate unidentified (the only
never-treated unit, a cohort carried by one cluster), the call raises and names
that cluster instead of quietly dropping the replicate.

## One-argument parity (`parity='r' | 'stata' | 'csdid2'`)

`parity=` sets every convention on which StatsPAI's default differs from
R `did` 2.5 or Stata `csdid` 1.8, so the numbers of either program come
from one argument. `sp.aggte` inherits it from the fit.

```python
r_fit = sp.callaway_santanna(df, y='lemp', g='first_treat', t='year',
                             i='countyreal', parity='r')
st_fit = sp.callaway_santanna(df, y='lemp', g='first_treat', t='year',
                              i='countyreal', parity='stata')
sp.aggte(st_fit, type='group')        # csdid's estat group, to 1e-10
st_fit.model_info['conventions']      # what was used
```

| convention | StatsPAI default | `parity='r'` | `parity='stata'` |
| --- | --- | --- | --- |
| base period | `'universal'` | `'varying'` | `'varying'` |
| not-yet-treated cutoff | `'period'` | `'period'` | `'cohort'` |
| pre-test p-value | Hotelling F | chi2 | chi2 |
| unbalanced panel | `'pair'` | `'full'` (`'none'` if `allow_unbalanced_panel=True`) | `'pair'` |
| DR pre-period regression term (`variance_convention`) | `'delta'` | `'reference'` | `'reference'` |
| aggregation weights off a balanced panel | cohort shares | cohort shares | each cell's treated count |
| aggregation SEs after `bstrap=True` | bootstrap | bootstrap | analytic (`estat`) |
| cohort-share term in the group average | yes | yes | no |
| bootstrap weights / draws / band | Rademacher / 1000 / pointwise | Rademacher / 1000 / uniform | Mammen / 999 / uniform |

The critical value is normal in both programs, clustered or not.
Always-treated units are dropped by all three. An explicit argument that
contradicts a convention raises (`parity='r', base_period='universal'`);
the bootstrap options stay options and an explicit value is used as
given. Without `bstrap` the SEs are those of `att_gt(bstrap = FALSE)` and
of `csdid` without `wboot`. On `mpdta`, with and without `lpop`, never- and
not-yet-treated comparisons, unit and state clustering, every ATT(g, t),
pre-test and aggregate matches to 1e-10 (1e-7 with the covariate; each
program's logit stops at its own tolerance).
Evidence: `tests/reference_parity/test_cs_parity_switch.py`.

Off a balanced panel the two programs part ways. On repeated
cross-sections (`panel=False`, csdid without `ivar()`) and on an unbalanced
panel (csdid's default pairs), csdid weights every ATT(g, t) in every
`estat` aggregate by its own treated count, the `N_trt` of `e(gtt)`, and
carries the estimation of those counts into the SEs; R weights by cohort
shares. `parity='stata'` uses csdid's rule (`sp.aggte(agg_weights='csdid')`)
and the fit's own simple ATT is then `estat simple`. Both programs use the
`'reference'` sign of the doubly robust pre-period regression term, which
moves the SEs with covariates on repeated cross-sections. `parity='r'`
accepts `allow_unbalanced_panel=True`, an option R has too. On a repeated
cross-section and an unbalanced panel built from `mpdta`, every ATT(g, t),
pre-test and aggregate matches to 1e-10, and with `lpop` to 1e-7 (R) and
1e-6 (Stata, whose SEs differ from R's by 3e-7 there).
Evidence: `tests/reference_parity/test_cs_parity_rc_unbal.py`.

Three sample rules come with `parity='stata'` as well. They matter when a
cohort is treated after the data end, when the periods have gaps, or when
every unit is eventually treated:

- a cohort first treated after the last period is not a never-treated
  control. It is a control only under `notyet`. R `did` and StatsPAI's
  default count it as never treated;
- the base period is exactly one step before treatment. A cell whose base
  period is not in the data is left out. R and StatsPAI's default use the
  last period that is;
- without any never-treated unit, the not-yet-treated units are the
  controls, and a warning says so.

### `csdid2`

`parity='csdid2'` follows `csdid2` 1.3. It is `parity='stata'` with long
gaps as the default (`base_period='universal'`; `csdid2`'s `short` is
`'varying'`) and with a group average whose standard error also carries the
estimation of the cohort shares. `sp.stata("csdid2 y x, ...")` writes it out
for you. On a balanced and an unbalanced panel, with gaps, weights, clusters
and covariates, every ATT(g, t), standard error and aggregate agrees to 1e-7
or better. In two cases `csdid2` has standard errors of its own, and `csdid`
and R `DRDID` agree with StatsPAI instead:

- without `ivar()`, for `method(reg)` and for every method without
  covariates (see [Stata defaults](stata_defaults.md));
- with weights and covariates together, for `method(dripw)`: up to 5% in the
  standard errors, 1e-7 in the estimates.

Weights that change over time raise under `parity='csdid2'`.
Evidence: `tests/reference_parity/test_csdid2_Stata_parity.py`.

## Always-treated units

Units first treated at or before the first period (plus `anticipation`)
have no untreated period. R `did` and `csdid` drop them, and so does
`sp.callaway_santanna` by default (`always_treated='drop'`), with one
warning and the count in `model_info['n_always_treated_dropped']`. Pass
`always_treated='error'` to stop instead.

## Migrating from Stata `csdid`

The option names do **not** line up, and two of the mismatches change
your numbers silently. This table is the mapping.

| `csdid` | StatsPAI | Note |
| --- | --- | --- |
| `method(dripw)` | `estimator='dr'` | default both sides |
| `method(drimp)` | `estimator='drimp'` | the improved doubly robust estimator: tilting propensity score, odds-weighted outcome regression |
| `method(reg)` | `estimator='reg'` | |
| `method(stdipw)` | `estimator='ipw'` **or** `'stdipw'` | ⚠️ see below |
| `method(ipw)` | `estimator='ipw_abadie'` | ⚠️ see below |
| `wboot` | `bstrap=True` or `se_method='wboot'` | |
| `wboot(reps(999))` | `biters=999` | |
| `wboot(wtype(mammen))` | `boot_weight_type='mammen'` | csdid defaults to mammen, StatsPAI to rademacher — R `did` draws rademacher despite citing Mammen |
| `pointwise` | `cband=False` | csdid's default is *uniform*; StatsPAI's is pointwise |
| `long2` | `base_period='universal'` | StatsPAI's default (`summary()` notes it when left unset) |
| (csdid default gaps) | `base_period='varying'` | |
| `asinr` | `notyet_cutoff='asinr'` | |
| (csdid default) | `notyet_cutoff='cohort'` | |
| (R `did`) | `notyet_cutoff='period'` | StatsPAI's default |
| `notyet` | `control_group='notyettreated'` | |
| `pscoretrim(#)` | `pscore_trim=#` | ⚠️ the defaults differ: `csdid` 1.0 (no trimming), StatsPAI 0.995 as R `did`. Pass `pscore_trim=1.0` to reproduce `csdid` when a control's propensity score exceeds 0.995 |
| `saverif(f)` | `sp.influence_functions(res, path=f)` | |
| `estat simple` / `event` / `calendar` | `sp.estat(res, 'simple' \| 'event' \| 'calendar')` | same numbers as `sp.aggte` |
| `estat group` | `sp.estat(res, 'group')` | `sp.aggte(res, type='group', share_variance=False)`: csdid holds the cohort shares fixed in `GAverage` (automatic under `parity='stata'`) |
| `estat pretrend` | `sp.estat(res, 'pretrend')` | same test as `res.model_info['pretrend_test']`; `pvalue` is a Hotelling F unless `parity=`, and `pvalue_chi2` is always there |
| `estat pretrend, window(a b)` | `sp.estat(res, 'pretrend', window=(a, b))` | ⚠️ after `csdid, long2`, csdid's `window(a b)` is `window=(a-1, b-1)`, see `estat event, window()` below |
| `estat attgt` | `sp.estat(res, 'attgt')` | the cells as a table; also with `window=` |
| `estat event, window(a b)` | `sp.estat(res, 'event', window=(a, b))` | `sp.aggte(..., min_e=a, max_e=b)`. ⚠️ After `csdid, long2`, csdid counts negative event times one period later than its own labels: its `window(-3 2)` lists Tm4 to Tp2, which is `window=(-4, 2)` here. A fix is proposed in [stpackages#31](https://github.com/friosavila/stpackages/pull/31) |
| `csdid ..., ipw` (a bare estimator name) | the default, `estimator='dr'` | csdid's syntax ends in `*`, so the word is accepted and ignored; only `method()` selects an estimator |
| `cluster(v)` | `clustervars=['v']` | analytic and bootstrap SEs both honour it |

`method=` takes csdid's names directly, so a call written from a csdid
habit runs: `method='dripw'` is `estimator='dr'`, and `method='ipw'` is
csdid's Abadie IPW, `estimator='ipw_abadie'`. Pass one of `method=` and
`estimator=`, not both. The table above is the one `method=` reads
(added in 1.56.1).

### Covariates that separate a small cohort

With several covariates and a cohort of a few units, the covariates can put
treated units beyond every comparison unit. No propensity score exists for
such an ATT(g, t).

| Cell | StatsPAI | R `did` | Stata `csdid` |
| --- | --- | --- | --- |
| treated units separated from every comparison unit | left out, with a warning; `model_info['separated_cells']` | `NA` | 0 with a zero standard error |
| not separated, but a treated unit's score reaches 0.999 | estimated, with a warning; `model_info['low_overlap_cells']` | `NA` | estimated (same number) |

Use fewer covariates, or `estimator='reg'`, which needs no propensity score
but extrapolates the outcome regression to the cohort.

### Covariates that change over time

A covariate that is constant within unit is read once per unit. One that
varies is read, for each ATT(g, t), in the earlier of the cell's two
periods: the base period for a post-treatment cell, the period itself for
a pre-treatment cell of a long-gap (`base_period='universal'`)
comparison. This is what `csdid` and R `did` do, and the cells agree with
both (`tests/reference_parity/test_stata_did_commands_parity.py`).

Up to 1.38.0 the value in the unit's first row of the data was used for
every cell, so a time-varying covariate gave estimates that matched
neither package and depended on how the rows were sorted. On the Brazilian
mental-health panel of Cunningham's Remix labs (14 time-varying controls)
the simple ATT moved from 0.3985 (0.0613) to 0.4028 (0.0598), which is
`csdid`'s number.

Conditioning on a covariate measured before treatment is the assumption
the estimator is built on. If the covariate itself responds to treatment,
its later values are bad controls and none of this helps;
`sp.did_timevarying_covariates` is the estimator for that case.

### ⚠️ `ipw` means different things in the two ecosystems

StatsPAI follows **R `did`**, where `est_method='ipw'` dispatches to
`DRDID::std_ipw_did_panel` — the Hájek-*stabilized* estimator. Stata's
`method(ipw)` is Abadie (2005), which normalizes both arms by the same
`E[D]` and is a genuinely different estimator.

```python
# porting `csdid ..., method(ipw)`     -> estimator='ipw_abadie'
# porting `csdid ..., method(stdipw)`  -> estimator='ipw'  (or 'stdipw')
```

On `mpdta` the two differ by up to 2.4e-4 — small enough to look like
noise, large enough to change a marginal t-statistic. Both spellings are
pinned against Stata in
`tests/reference_parity/test_csdid_conventions_stata_parity.py`.

### ⚠️ `asinr` is a control-set convention, not a test

Despite the name, `asinr` does not test anything. It selects which date a
control must still be untreated at, for **pre-treatment** ATT(g,t) only:

- `notyet_cutoff='period'` (default) — untreated through both periods of the
  comparison, `G > max(t, base) + anticipation` (R `did`)
- `notyet_cutoff='asinr'` — untreated as of `t` only, `G > t` (`csdid, asinr`)
- `notyet_cutoff='cohort'` — `G > max(t, g)` (`csdid`'s own default)

Post-treatment cells are identical without anticipation. Under
`base_period='universal'` a pre-treatment cell compares `Y_t` with
`Y_{g-1}`, so `'asinr'` keeps cohorts that are already treated at `g - 1` in
the control group. On `mpdta` ATT(2007, 2004) is 0.033813 under `'period'`
(R `did`) and `'cohort'`, and 0.032971 under `'asinr'`.

## Influence-function export (`saverif` workflow)

Stata's `csdid, saverif()` saves the per-observation influence
functions so any custom aggregation can be computed later without
refitting. The StatsPAI equivalent:

```python
# Stage 1 — fit once, export the influence functions
cs = sp.callaway_santanna(df, y='y', g='first_treat', t='year', i='id')
sp.influence_functions(cs, path='cs_rif.csv')     # or .parquet

# Stage 2 — later / elsewhere: aggregate without the original data
es = sp.aggte_from_influence(
    'cs_rif.csv', type='dynamic',
    min_e=-4, max_e=8, bstrap=True, cband=True, random_state=0,
)
```

The export is self-contained (unit, cohort, (g, t) cell, ATT, influence
value, and the cluster label if the fit used `clustervars`), and the
round-trip is exact: `aggte_from_influence(influence_functions(cs), ...)`
reproduces `aggte(cs, ...)` to machine precision at the same seed.

## Repeated cross-sections

Pass `panel=False` when observations are not matched across time
(e.g. CPS pooled cross-sections).  The estimator switches to the
unconditional 2×2 cell-mean DID with observation-level influence
functions; downstream `aggte`, `cs_report`, `ggdid`, and `honest_did`
all work unchanged.

```python
cs_rcs = sp.callaway_santanna(
    survey_df,
    y='wage', g='first_treat', t='year', i='respondent_id',
    estimator='reg',         # only 'reg' supported in RCS mode
    x=['age', 'education'],  # optional covariate residualisation
    panel=False,
)
```

## Sensitivity — Rambachan & Roth (2023)

Every event-study result (from CS, SA, BJS, or `aggte`) feeds into
the Rambachan–Roth sensitivity framework:

```python
sens = sp.honest_did(es, e=2)     # robust CI at e=2 across an M grid
m_star = sp.breakdown_m(es, e=2)  # largest M* under which effect is significant
```

## One-call report

For a ready-to-publish summary — raw estimation + four aggregations
with uniform bands + pre-trend Wald + R-R breakdown M\* per post
event time — call [`cs_report()`](cs_report.md).

<!-- AGENT-BLOCK-START: callaway_santanna -->

## For Agents

**Pre-conditions**
- panel data with unit × time × outcome
- g column: first-treated period; 0, NaN or inf for never-treated
- at least one never-treated or late-treated control group
- ≥ 2 pre-treatment periods per cohort
- data is panel or repeated cross-section with a time column
- treat column is binary (0/1) for 2x2, or first-treatment-period (int) for staggered
- at least one pre-treatment period (≥ 2 periods for 2x2; ≥ 3 recommended for event study)
- for staggered designs: id column identifying units across time

**Identifying assumptions**
- Parallel trends conditional on X (if covariates supplied)
- No anticipation (or adjust via anticipation= parameter)
- Overlap: positive propensity for each cohort
- Parallel trends: treated and control groups would have followed the same trajectory absent treatment
- SUTVA: no spillovers between units

**Failure modes → recovery**

| Symptom | Exception | Remedy | Try next |
| --- | --- | --- | --- |
| Pre-trend test on aggregated ATT(g,t) rejects | `AssumptionViolation` | Use sp.sensitivity_rr for honest CI, or add covariates for conditional parallel trends. | `sp.sensitivity_rr` |
| Cohort with only one unit — insufficient variation | `DataInsufficient` | Aggregate small cohorts or drop; check sp.diagnose_result. |  |
| All units treated at the same time (no staggering) | `MethodIncompatibility` | Fall back to 2x2 DID via sp.did(method='2x2'). | `sp.did` |
| Pre-trend joint test p < 0.05 (or underpowered at 0.10) | `AssumptionViolation` | Use sp.sensitivity_rr (Rambachan & Roth honest CI) or switch to sp.callaway_santanna. | `sp.sensitivity_rr` |
| Pre-trend test underpowered (Roth 2022) | `AssumptionWarning` | Check sp.pretrends_power — if low, report honest CI via sp.sensitivity_rr. | `sp.sensitivity_rr` |
| Few clusters at unit level | `AssumptionWarning` | Use wild cluster bootstrap (sp.wild_cluster_bootstrap). | `sp.wild_cluster_bootstrap` |
| Few *treated* clusters (one or a handful) | `AssumptionWarning` | Cluster-robust SEs over-reject whatever the total cluster count; use sp.did_few_treated (Conley-Taber / Ferman-Pinto) or sp.cs_jackknife (CV3). | `sp.did_few_treated` |

**Alternatives (ranked)**
- `sp.sun_abraham`
- `sp.did_imputation`
- `sp.sdid`
- `sp.did`
- `sp.synth`

**Typical minimum N**: 50

<!-- AGENT-BLOCK-END -->
