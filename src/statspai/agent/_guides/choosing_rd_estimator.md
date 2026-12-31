# Choosing an RD estimator

**Learn the method.** [Chapter 21](https://brycewang-stanford.github.io/statspai-book/chapters/21-regression-discontinuity.html) of the free book
*Causal Inference with AI Agents*, with code in Python, Stata and R.

## 0. TL;DR flowchart

```
Is the treatment deterministic at the cutoff (P(D=1|X>=c)=1)?
  YES -> SHARP RD
  NO  -> Does the cutoff shift treatment PROBABILITY?
          YES -> FUZZY RD (Wald ratio)
          NO  -> RD is not identified; consider bunching/DiD

What is the running variable behaviour at the cutoff?
  Continuous density          -> Standard local polynomial (sp.rdrobust)
  Discrete (time-based)        -> RDiT (sp.rdit)
  Kink (derivative jump)       -> RKD (sp.rkd)
  Two running variables        -> sp.rd2d
  Multiple cutoffs             -> sp.rdmc
  Randomisation (near cutoff)  -> Local randomization (sp.rdrandinf)
```

## 1. The default: sharp RD with CCT-robust CI

```python
r = sp.rdrobust(df, y='y', x='running_var', c=0.0,
                kernel='triangular', bwselect='mserd')
r.summary()
```

This is the Calonico-Cattaneo-Titiunik (2014) procedure:
- Triangular kernel + MSE-optimal bandwidth
- Bias-corrected point estimate
- Robust standard errors accounting for bias correction

**Do not use naive local-linear regression** — it underestimates
standard errors by ignoring bias.

## 2. Fuzzy RD

```python
r = sp.rdrobust(df, y='y', x='running_var', c=0.0, fuzzy='treatment_var')
```

Fuzzy RD identifies a LATE for compliers. Also report:
- First-stage jump in treatment probability (`r.model_info['first_stage']`)
- Kitagawa test for instrument validity (`sp.kitagawa_test`)

## 3. Decision tree for method variants

| Situation                                   | Method                          |
|---------------------------------------------|---------------------------------|
| Standard continuous-x sharp RD              | `sp.rdrobust`                   |
| Standard fuzzy RD                           | `sp.rdrobust(..., fuzzy='d')`   |
| Discrete running variable (e.g., date)      | `sp.rdit`                       |
| Kink design (slope jump, not level)         | `sp.rkd`                        |
| Two-dimensional cutoff                      | `sp.rd2d`                       |
| Multiple cutoffs (school-district boundaries)| `sp.rdmc`                       |
| Effects between two cutoffs faced by different units | `sp.rd_multi_extrapolate(..., cutoff_var='c')` |
| Near-cutoff local randomization             | `sp.rdrandinf`                  |
| Heterogeneous effects                       | `sp.rdhte`, `sp.rd_forest`      |
| Effects away from the cutoff, given covariates that explain the score | `sp.rd_extrapolate` |
| Honest inference (Armstrong-Kolesar)        | `sp.rd_honest`                  |
| Optimized weights under a curvature bound (Imbens-Wager); discrete running variable | `sp.rd_optimized` |
| Manipulation / bunching at cutoff           | `sp.bunching` + `sp.rddensity`  |

### Away from the cutoff

Both extrapolators buy the effect away from the cutoff with an assumption
that the data can contradict but not confirm.

- `sp.rd_multi_extrapolate(df, y, x, cutoff_var='c')` needs two groups of
  units with different cutoffs. Between the cutoffs, one group is treated and
  the other is not; their control curves are assumed to differ by a constant.
  Read `model_info['parallel_test']` (control curves below the lower cutoff)
  before the estimate.
- `sp.rd_extrapolate(df, y, x, c, covs=[...])` assumes that the outcome does
  not depend on the score once the covariates are held fixed. Read
  `model_info['conditional_independence_test']` first. The effect at `x` is
  evaluated at the average covariates of the units found there.

### Time as the running variable

The Newey-West intervals of `sp.rdit` are too short in most windows. With 100
observations and errors that follow an AR(1) with coefficient 0.5, the nominal
95% interval covers the effect in 78% of samples; `inference='ar1'` covers in
97%. The default warns when the window at hand is expected to fall more than
five points short:

```python
r = sp.rdit(df, y='y', time='date', cutoff='2020-03-01', inference='ar1')
```

## 4. Mandatory diagnostics

Every RD paper must report these. StatsPAI packages them all:

```python
# 1. Density continuity (no manipulation)
sp.rddensity(df, x='running_var', c=0.0)
sp.mccrary_test(df, x='running_var', c=0.0)

# 2. Covariate balance across the cutoff
sp.rdbalance(df, x='running_var', c=0.0, covs=['X1', 'X2'])

# 3. Placebo cutoffs
sp.rdplacebo(df, y='y', x='running_var',
             c=0.0, placebo_cutoffs=[-0.5, 0.5])

# 4. Bandwidth sensitivity
sp.rdbwsensitivity(df, y='y', x='running_var', c=0.0)

# 5. Power
sp.rdpower(tau=0.5, data=df, y='y', x='running_var', c=0.0)
```

Without data (rdpower's no-data mode), `sp.power_rd` takes the robust
variances, bandwidths and sample sizes of a pilot `rdrobust` fit and
returns the power of the robust bias-corrected test, as Stata `rdpow`
and R `rdpower` compute it:

```python
sp.power_rd(None, 0.25, bandwidth=(0.5, 0.4), variance=(4.8, 3.0),
            nsamples=(1000, 400, 1000, 300), sampsi=(500, 600)).power
```

Or in one call:
```python
r = sp.rdrobust(df, y='y', x='running_var', c=0.0)
r.next_steps(print_result=True)  # prints the priority-ordered checklist
```

## 5. Bandwidth selection

`bwselect='mserd'` (default) is MSE-optimal and RD-specific. StatsPAI
implements the full Calonico–Cattaneo–Titiunik three-stage cascade
natively, and all ten of R's selector names are accepted:

| `bwselect`                | When to use                                     |
|---------------------------|-------------------------------------------------|
| `'mserd'`                 | Default — MSE-optimal, common bandwidth         |
| `'msetwo'`                | MSE-optimal, separate left/right                |
| `'msesum'`                | MSE-optimal for the sum of the two one-sided estimands |
| `'msecomb1'`/`'msecomb2'` | min / median of the MSE variants                |
| `'cerrd'`                 | Coverage-error-rate optimal (better CI coverage)|
| `'certwo'`, `'cersum'`    | CER-optimal, separate / sum                     |
| `'cercomb1'`/`'cercomb2'` | min / median of the CER variants                |
| Fixed `h=`                | Specified by you (for robustness checks)        |

Rule of thumb: use `mserd` for point estimates, run `cerrd` as a
robustness check for CI coverage.

The default path matches R `rdrobust` 4.1.4 to about 1e-10 on `h`, `b`, both
coefficients and both standard errors, so `bwselect='cct'` (which delegates
to the official Python port and needs the `statspai[rd-cct]` extra) is no
longer needed for parity. It remains available as an independent check.

**`cluster=` changes the bandwidth, not just the standard error.** The
cascade's variance term is a sandwich, so clustering propagates into `h`
and `b`. This surprises people who expect clustering to be an
inference-only switch, but it matches R — and R makes one further
substitution silently, which StatsPAI reproduces: passing `cluster=` with
the default `vce='nn'` promotes the variance to `cr1`, whose residuals are
`hc1`'s rather than nearest-neighbour ones. Nearest-neighbour differencing
removes exactly the within-cluster correlation a clustered variance exists
to capture, so the two must not be combined; pairing them understates the
SE by roughly 10x.

## 5b. Variance estimator

`vce=` mirrors R's argument of the same name:

| `vce`            | Meaning                                             |
|------------------|-----------------------------------------------------|
| `'nn'` (default) | Nearest-neighbour residuals, `nnmatch=3`            |
| `'hc0'`–`'hc3'`  | Regression residuals with the usual HC corrections  |

R's `cr1`/`cr2`/`cr3` are requested by passing `cluster=` rather than by
name.

## 6. Polynomial order

Default `p=1` (local linear). Gelman & Imbens (2019) argue strongly
against high-order polynomials. Report `p=2` (local quadratic) as a
sensitivity check, not as the preferred specification. `p>=3` is
almost never justified.

## 7. Reading the output

```python
r = sp.rdrobust(df, y='y', x='x', c=0.0)
r.estimate         # Point estimate (bias-corrected)
r.se               # Robust SE
r.ci               # Robust CI
r.model_info['bandwidth_h']    # Chosen bandwidth h
r.model_info['bandwidth_b']    # Bias-correction bandwidth b
r.model_info['n_effective_left'], ['n_effective_right']  # Obs used
r.tidy()           # Includes conventional, bias-corrected, robust rows
r.glance()         # Nobs, bandwidth, kernel, estimator
r.plot()           # Falls back to coefplot; use sp.rdplot for binscatter
```

### Kink designs: the polynomial order

`sp.rkd(df, y, x, c)` estimates a change in slope, sharp or fuzzy
(`treatment=`). It fits a local quadratic (`p=2`), one order above the
derivative, as R and Stata `rdrobust(deriv = 1)` do when no order is given, and
corrects the bias with a cubic. `p=1` fits a line, the default before 1.68. In a
simulation with a quadratic outcome, a true kink of 1 and 4,000 rows, the 95%
interval covered the kink in 96% of 600 samples with either order. The line had
the smaller spread (0.68 against 1.09), and a standard error that was 19% below
that spread (3% below for the quadratic).

`sp.rkd` uses nearest-neighbour residuals, as R and Stata do when no variance is
named. Until 2.0 it used HC1 residuals; `vce="hc1"` gives those numbers.

The numbers follow R `rdrobust` 4.1.4 (Stata 11.1.3), the current release; until
2.0 they followed 4.0.0. Release 4.1.1 changed a pilot bandwidth in the eighth
digit, and in a small sample the selected bandwidth can be
sensitive to that: in 150 samples of 400 rows, R's own releases 4.0.0 and 4.1.1
differed by more than one part in a million in a third of the estimates, and by
0.2% in the worst. To compare with an older
release, pass `rdrobust_version="4.1.1"` (Stata 11.1.1) or `"4.0.0"`.

## 8. When NOT to use RD

- **No clear discontinuity**: check `sp.rdplot` first; if the plot
  doesn't show a jump, there's nothing to estimate.
- **Bunching at cutoff**: McCrary/RD density tests will flag this.
  Use `sp.bunching` instead.
- **Running variable is choice variable**: identification fails.
  Use IV or DiD.

<!-- AGENT-BLOCK-START: rdrobust -->

## For Agents

**Pre-conditions**
- running variable x is continuous with support on both sides of c
- treatment assignment is determined by the cutoff c (sharp) or probabilistically at c (fuzzy)
- sufficient mass of observations within the optimal bandwidth

**Identifying assumptions**
- Continuity of potential outcomes in x at c (Hahn, Todd, van der Klaauw 2001)
- No manipulation of x at c (density test, `sp.rddensity`)
- Covariate balance at c (optional but recommended)
- The estimand is local to c: the effect at the cutoff, not an average over the support of x; extrapolation away from c is not identified
- fuzzy=: the probability of treatment jumps at c (first stage) and no unit is pushed out of treatment by crossing it (monotonicity); the estimand is the effect on compliers at c
- deriv=1 (kink): the first derivative of the potential-outcome regression is continuous at c, and the policy rule has a kink there
- cluster=: observations are independent across clusters; bandwidths and the variance then follow the clustered formulas

**Failure modes → recovery**

| Symptom | Exception | Remedy | Try next |
| --- | --- | --- | --- |
| Density test (`sp.rddensity`) p < 0.05 | `AssumptionViolation` | Use donut-hole RD (donut=<δ>) or partial-identification bounds. | `sp.rdrobust` |
| Covariate imbalance at cutoff (sp.rdbalance rejects) | `AssumptionViolation` | Include covariates as controls, narrow bandwidth, or report as caveat. |  |
| Effect unstable across bandwidth halvings | `AssumptionWarning` | Report sp.rdbwsensitivity and sp.rd_honest (Armstrong-Kolesár honest CI). | `sp.rd_honest` |
| Placebo cutoffs show significant 'effects' | `AssumptionViolation` | The RD signal is noise; seek an alternative identification strategy. | `sp.manski_bounds` |

**Alternatives (ranked)**
- `sp.rd_honest`
- `sp.rdrbounds`
- `sp.bounds`

**Typical minimum N**: 500

<!-- AGENT-BLOCK-END -->
