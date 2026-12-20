# Conformal causal inference — the full family

> **"Your CATE point estimate is a number. Your CATE prediction
> interval is a promise."** Conformal inference is the only framework
> that gives you **finite-sample** coverage guarantees on the individual
> treatment effect interval, with **no** distributional assumptions on
> the outcome. StatsPAI ships the 2021 Lei-Candès foundation, covariate
> shift, several decision points, calibration by group and by cluster, and
> two descriptive bands without a guarantee (sections 5 and 7).

If the phrase "95% prediction interval" in your CATE output comes from
a bootstrap or a Normal approximation, you don't have a coverage
guarantee — you have a **conjecture about coverage**. Conformal
inference replaces the conjecture with a theorem: if calibration and
test data are exchangeable, empirical coverage hits the nominal level
in finite samples. Not every function below comes with that theorem for
the quantity you care about, so read the notes of the one you use.

Every function is at top level: `sp.conformal_cate`,
`sp.weighted_conformal_prediction`, `sp.conformal_counterfactual`,
`sp.conformal_ite_interval`, `sp.conformal_density_ite`,
`sp.conformal_ite_multidp`, `sp.conformal_debiased_ml`,
`sp.conformal_fair_ite`, `sp.conformal_continuous`,
`sp.conformal_interference`.

---

## The two things conformal inference promises

For a test point `x` and a target coverage `1 - α`:

1. **Marginal coverage** `P(τ(x) ∈ [L(x), U(x)]) ≥ 1 − α` — averaged
   over the random test point and calibration set, the interval
   contains the truth at least `1 − α` of the time.
2. **Finite-sample validity** — the guarantee holds for *any* sample
   size `n`, not asymptotically.

Conditional coverage (`P(τ(x) ∈ [L(x), U(x)] | X=x) ≥ 1 − α`) is
**not** promised and is impossible without further assumptions. When
someone says "CQR gives conditional coverage", they mean *better
conditional coverage than vanilla split conformal*, not literal
conditional validity.

---

## 1. Baseline — `sp.conformal_cate` (Lei-Candès 2021)

Split-conformal prediction intervals for the CATE, using separate
outcome models `μ_1(x)`, `μ_0(x)` and the combined calibration
quantile `q_1 + q_0`. Default outcome model is gradient boosting.

```python
r = sp.conformal_cate(
    data=df, y="y", treat="d",
    covariates=["x1", "x2", "x3"],
    alpha=0.05,
    calib_fraction=0.25,
    random_state=42,
)
cate        = r.model_info["cate"]         # point estimate per row
cate_lower  = r.model_info["cate_lower"]   # lower bound of PI
cate_upper  = r.model_info["cate_upper"]   # upper bound
width       = r.model_info["interval_width"]  # mean width
```

**When to use it**: observational or experimental data, binary
treatment, random calibration-test split is plausibly exchangeable,
you want one number of coverage per observation. Default.

Reference: Lei & Candès (2021), *JRSS-B* 83(5).

---

## 2. Covariate-shift-corrected counterfactuals — `sp.conformal_counterfactual`

The refinement that makes per-arm conformal work under **treatment
selection on observables**. The treated and control calibration sets
have different covariate distributions; `conformal_counterfactual`
re-weights each calibration set to the marginal-X distribution using
the propensity score as the Tibshirani-Barber-Candès-Ramdas (2019)
weight:

```python
r = sp.conformal_counterfactual(
    data=df, y="y", treat="d", covariates=["x1", "x2"],
    X_test=df[["x1", "x2"]].values,
    alpha=0.1,
    calib_frac=0.3,
)
r.summary()       # per-arm coverage target + mean band widths
r.to_frame()      # columns: Y1_lower, Y1_upper, Y0_lower, Y0_upper
```

**When to use it**: observational data with non-random treatment
assignment, and you want prediction intervals for the **counterfactual
potential outcomes** `Y(1) | X` and `Y(0) | X` (not just their
difference).

References: Lei & Candès (2021) Theorem 1; Tibshirani et al. (2019),
*NeurIPS*.

---

## 3. ITE intervals (nested bound) — `sp.conformal_ite_interval`

The Lei-Candès Eq. 3.4 nested bound for the individual treatment
effect `τ(x) = Y(1) − Y(0)`. Built from two per-arm conformal bands,
each at level `α/2`, so the combined band has finite-sample coverage
`≥ 1 − α` by a simple union bound:

```python
r = sp.conformal_ite_interval(
    data=df, y="y", treat="d", covariates=["x1", "x2"],
    alpha=0.1, calib_frac=0.3,
)
r.summary()
r.to_frame()      # columns: tau, tau_lower, tau_upper
```

**When to use it**: you want a **conservative** but finite-sample
valid ITE interval. "Conservative" here means "wider than necessary";
that's the price of not needing distributional assumptions. The bands of
sections 5 and 7 are often narrower, and they are so because they give up
the guarantee.

Reference: Lei & Candès (2021), Eq. 3.4.

---

## 4. Generic covariate-shift conformal — `sp.weighted_conformal_prediction`

Low-level primitive: split-conformal with arbitrary per-calibration
weights. Useful when you know the density ratio
`w(x) = f_test(x) / f_train(x)` from some external source:

```python
lower, upper, point = sp.weighted_conformal_prediction(
    X_train, y_train,
    X_calib, y_calib, X_test,
    weights_calib=w,             # likelihood-ratio weights
    model=my_sklearn_model,
    alpha=0.1,
)
```

**When to use it**: you're layering conformal on top of a custom
pipeline and need to inject weights. Most users don't need this
directly — `conformal_counterfactual` calls it internally.

Reference: Tibshirani, Barber, Candès, Ramdas (2019), *NeurIPS*.

---

## 5. Shortest window of residual differences — `sp.conformal_density_ite`

Fits one linear regression per arm on half of the data. On the other half it
takes the residuals of each arm, forms differences of a treated and a control
residual drawn at random, adds a little Gaussian noise (the kernel), and
returns the shortest window that holds `1 - alpha` of them, centred on
`mu_1(x) - mu_0(x)`:

```python
r = sp.conformal_density_ite(
    data=df, y="y", treat="d",
    covariates=["x1", "x2"],
    alpha=0.1,
    bandwidth=None,        # Silverman's rule; override with a float
    seed=0,
)
print(r.intervals)         # (n_test, 2)
print(r.point_estimate)    # mu_1(x) - mu_0(x) per row
```

**What the coverage means.** There is no finite-sample guarantee. A pair of
residuals comes from two different people, so the window describes
`Y(1) - Y(0)` only if one person's two errors are independent. No data can
check that, because both outcomes are never seen. The errors must also be
independent of the covariates when the treatment depends on them. In
simulations with 2,000 rows or fewer at a nominal 90%:

| Design | Coverage |
|---|---|
| errors independent across arms, treatment at random | 91% |
| the two errors of a person are opposite | 77% |
| the same, and the treated are those whose treated outcome varies little | 71% |
| curved effect fitted by a line, treatment depends on `x` | 84% |

**When to use it**: as a description of the spread under independent errors,
which is narrower than the sum of two per-arm half-widths. The offsets are the
same for every row, and the result is one interval even if the differences
have several modes. For a guarantee use `conformal_ite_interval`.

Wang and Qiao (2025) [@wang2025conformal] score with an estimate of the
conditional density of the outcome inside a two-stage conformal procedure
that is marginally valid. That method is not implemented here.

---

## 6. Several decision points — `sp.conformal_ite_multidp`

At stage `k` the function fits one linear regression per arm of that stage's
outcome on the history you list, and calibrates one residual quantile per
arm. Each arm gets level `alpha / (2K)`, so the union bound covers both
potential outcomes at all `K` stages:

```python
r = sp.conformal_ite_multidp(
    data=df,
    y_per_stage=["y1", "y2", "y3"],
    treat_per_stage=["d1", "d2", "d3"],
    history_per_stage=[
        ["x_base"],                       # stage 1 features
        ["x_base", "y1", "d1"],           # stage 2 features
        ["x_base", "y1", "d1", "y2", "d2"],
    ],
    alpha=0.1,
)
print(r.intervals_per_stage)     # K arrays of (n_test, 2)
print(r.cumulative_interval)     # sum across stages
```

**What the coverage means.** If the treatment at every stage is randomised
with a probability that does not depend on the history, and the rows of
`test_data` are drawn like the training rows, all `K` stage effects lie in
their intervals at once with probability at least `1 - alpha`, whatever the
outcome model and the dependence between potential outcomes. The bound is
loose: in a two-stage simulation with independent errors the joint coverage
was above 99%, and 95% with opposite errors.

**What it does not cover.**

- A treatment that depends on the history, as in an adaptive trial or in
  observational data. The calibration is not weighted for it. With one stage
  and treatment rare where the treated outcome varies most, coverage was 84%
  instead of 90%, where `conformal_ite_interval`, which weights by the
  propensity, reached 97%.
- The effect of a treatment regime. A stage effect is the difference between
  treating and not treating at that stage, given the history as it happened.
  `cumulative_interval` adds these up. It is not the effect of following one
  sequence of treatments instead of another, which would change the later
  histories.

Bose and Dempsey (2025) [@bose2025prediction] bound the coverage under
non-exchangeable data in a micro-randomised trial. That method is not
implemented here.

---

## 7. Band around a doubly robust score — `sp.conformal_debiased_ml`

Computes cross-fitted AIPW scores with linear outcome regressions and a
logistic propensity fitted by maximum likelihood. The half-width is the
calibration quantile of the distance between a score and the mean score:

```python
r = sp.conformal_debiased_ml(
    data=df, y="y", treat="d",
    covariates=["x1", "x2"],
    test_data=new_rows,    # centre: mu_1(x) - mu_0(x)
    alpha=0.1,
    n_folds=5,
    seed=0,
)
print(r.intervals)
print(r.point_estimate)
```

Without `test_data` the centre of a row's interval is the row's own score.

**What the coverage means.** The band has no guarantee for the individual
effect, and double robustness does not give it one. Double robustness is a
property of the mean of the scores, the average effect. The half-width
measures how far scores are from their mean, which contains the spread of the
effect over `x` and the noise of inverse weighting, and is not the error of
the centre. It is too wide or too narrow depending on the propensity. With
correct linear models, independent unit errors and a randomised treatment,
the nominal 90% band covers:

| Share treated | Coverage for new rows |
|---|---|
| 0.5 | 98% |
| 0.8 | 99% |
| 0.95 | 84% |

In the design of section 5 where the treated are those whose treated outcome
varies little, it covered 79%.

**When to use it**: to show the spread of the scores. For an interval with a
guarantee use `conformal_ite_interval`. For the average effect with double
robustness use `sp.aipw` or `sp.dml`.

Barnatchez, Josey, Nethery and Parmigiani (2026)
[@barnatchez2026debiased] build intervals for a counterfactual outcome when
some confounders are missing in the target population. That method is not
implemented here.

---

## 8. Calibration by protected group — `sp.conformal_fair_ite`

Computes the calibration quantiles **per group and per arm** (each at
`1 - alpha/2`). The half-width is their sum, so the interval covers the
effect `Y(1) - Y(0)`. The aim is the same coverage in every protected group
(race, sex, SES), not only on average:

```python
r = sp.conformal_fair_ite(
    data=df, y="y", treat="d",
    covariates=["x1", "x2"],    # protected is auto-excluded from regression
    protected="race",
    alpha=0.1,
)
print(r.group_widths)               # dict: group → interval width
print(r.group_coverage_targets)     # dict: group → nominal coverage
```

**What it is not.** The intervals are not counterfactually fair. Two people
with the same covariates and different groups get intervals of different
width, because the width comes from their own group's residuals. Guldogan,
Sarna, Li and Berger (2025) [@guldogan2025counterfactually] build prediction
sets that do not change when the protected attribute is changed. That method
is not implemented here.

**Small groups.** A group with fewer than 5 calibration rows in an arm gets
the largest half-width among the other groups. This is a fallback with no
coverage guarantee for that group. If every group is that small, the pooled
quantile is used and a warning says so.

---

## 9. Continuous dose as a regressor — `sp.conformal_continuous`

Plain split conformal prediction of `Y` from the dose and the covariates. The
band is the prediction plus or minus one calibration quantile of the absolute
residual:

```python
r = sp.conformal_continuous(
    data=train_df, y="y", treatment="dose",
    covariates=["x1", "x2"],
    test_data=test_df,
    dose_grid=np.linspace(0, 1, 21),
    alpha=0.1,
)
print(r.predictions)       # point + band at each test row's observed dose
print(r.dose_curves)       # full curve per test row across the grid
```

**What the coverage means.** The band covers a new outcome with probability
at least `1 - alpha` when the new row, dose included, is drawn like the
training rows. The target is an outcome, not the mean `E[Y | T=t, X]`. There
is no guarantee at a dose you set yourself, and the grid curves carry the
same half-width everywhere, including where the data are thin.

Schröder et al. (2024) [@schroder2024conformal] calibrate for the change in
the dose distribution that an intervention causes, which is what coverage at
a chosen dose needs. That method is not implemented here.

---

## 10. Cluster-exchangeable conformal — `sp.conformal_interference` (2021/2025)

When units within a cluster **interfere** (spillover, networks),
unit-level exchangeability fails but **cluster-level** exchangeability
can still hold. Computes a cluster-averaged residual score and does
split-conformal at the cluster level:

```python
r = sp.conformal_interference(
    data=df, y="y", treatment="d", cluster="village",
    covariates=["x1", "x2"],
    test_clusters=["v101", "v102", "v103"],
    alpha=0.1,
)
print(r.predictions)        # cluster, prediction, lo, hi
print(r.cluster_scores)     # per-calibration-cluster mean |residual|
```

**When to use it**: SUTVA is violated within clusters but clusters
themselves are independent (villages, schools, firms). Requires `≥ 4`
non-test clusters — anything less and the calibration quantile is
meaningless.

References: Lei, Sesia & Candès (2021); systematic review at
arXiv:2509.21660 (2025) uses this as the recommended default under
interference.

---

## Decision guide

```
Point + interval for each unit's CATE, binary treatment
  → sp.conformal_cate

I want Y(1) | X and Y(0) | X bands separately
  → sp.conformal_counterfactual

I want τ(x) = Y(1) - Y(0) ITE interval
  → sp.conformal_ite_interval

---

My trial randomises at K stages and I want all stage effects covered
  → sp.conformal_ite_multidp  (unweighted: not for history-dependent treatment)

I accept independent errors across arms and want a narrower band
  → sp.conformal_density_ite  (no guarantee)

My outcome model might be misspecified
  → sp.conformal_ite_interval  (its coverage does not need the model)

I need equal coverage across protected subgroups
  → sp.conformal_fair_ite  (coverage by group, not equal intervals)

---

Treatment is continuous — I want to predict outcomes at logged doses
  → sp.conformal_continuous  (no guarantee at a dose you set)

Units interfere within clusters (SUTVA violated inside clusters)
  → sp.conformal_interference

---

I have a custom pipeline and need weighted split-conformal
  → sp.weighted_conformal_prediction  (low-level primitive)
```

---

## Diagnostics every conformal analysis should report

1. **Empirical coverage on a held-out fold.** The theoretical
   guarantee is marginal, not conditional; always check empirically
   that coverage matches the nominal level on a fresh test split, not
   just on the calibration fold.
2. **Mean and median interval width.** The guarantee is on coverage;
   width is the cost you paid. If median width ≈ the full range of `Y`
   you are reporting `"anything is possible"`, which is correct but
   useless.
3. **Per-group coverage** (even without `conformal_fair_ite`). Even
   with marginal coverage nominally valid, subgroup coverage can drift
   badly. Report coverage conditional on key covariates.
4. **Calibration set size.** Marginal coverage requires
   `n_calib ≥ 1/α ≈ 10` for `α = 0.1`. If your calibration set is
   smaller (common when `conformal_fair_ite` strata thin out), the
   quantile `ceil((1-α)(n+1)) / n` clips to 1 and you get `[-∞, +∞]`
   intervals. Check `r.model_info['n_calib']` or the equivalent field.
5. **Propensity overlap.** For `conformal_counterfactual` and
   `conformal_ite_interval`, verify `ps ∈ [0.02, 0.98]`. The TBCR
   weight `1/g(X)` explodes near the boundaries, making the band
   arbitrarily wide.

---

## How to read disagreement

If `conformal_cate` and `conformal_ite_interval` disagree on coverage
or width, the usual culprit is that `conformal_cate` uses `q_1 + q_0`
(sum of per-arm quantiles) while `ite_interval` uses `Δ_1(x) + Δ_0(x)`
(sum of per-arm half-widths, each weighted by the propensity). Both split
`α/2` between the arms, and either can be the wider one. Only the second
accounts for a treatment that depends on the covariates, so use it unless the
treatment was randomised with one probability.

Do not read a difference between these two and `conformal_density_ite` or
`conformal_debiased_ml` as a sign about your models. The last two calibrate
something else than the error of the individual effect, and a narrower band
from them is not evidence of a better one.

---

*Current for StatsPAI ≥ 1.5.0. All functions are registered;
`sp.describe_function("conformal_ite_interval")` returns the hand-
written schema. For dispatcher-style access see `sp.conformal(kind=...)`.*

<!-- AGENT-BLOCK-START: conformal -->

## For Agents

**Pre-conditions**
- calibration sample disjoint from training sample (auto-split or user-supplied)
- exchangeability between calibration and test distributions (weighted variants for covariate shift)
- for CATE / ITE variants: unconfoundedness + overlap on covariates
- ≥ 500 calibration observations for reliable finite-sample coverage at alpha ≤ 0.1

**Identifying assumptions**
- Exchangeability of calibration and test points (base case)
- For kind='weighted': known or estimable density ratio between calibration and test
- For kind='cate' / 'ite': selection-on-observables with correct propensity / outcome model
- For kind='interference': cluster-exchangeable exchangeability

**Failure modes → recovery**

| Symptom | Exception | Remedy | Try next |
| --- | --- | --- | --- |
| Calibration and test distributions differ (covariate shift) | `statspai.AssumptionViolation` | Use kind='weighted' with estimated density ratios. |  |
| Calibration set too small — intervals wide | `statspai.DataInsufficient` | Increase calibration sample or raise alpha; coverage gets loose below ~100. |  |
| Miscalibrated nuisance (propensity / outcome) for CATE/ITE | `statspai.AssumptionWarning` | Use kind='ite', whose coverage does not need the outcome model, and check the propensity with overlap diagnostics. |  |

**Alternatives (ranked)**
- `sp.conformal_cate`
- `sp.weighted_conformal_prediction`
- `sp.conformal_counterfactual`

**Typical minimum N**: 500

<!-- AGENT-BLOCK-END -->
