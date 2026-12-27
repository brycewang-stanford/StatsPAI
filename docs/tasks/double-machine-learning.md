---
description: Run double/debiased machine learning in Python with cross-fitting, random-forest or lasso nuisance models, DML-IV and omitted-variable sensitivity, with numbers that match R DoubleML.
---

# Double machine learning in Python

**Short answer.** `sp.dml(data=df, y="y", treat="d", covariates=X,
model="plr")` estimates the effect of `d` on `y` while machine-learning
models absorb the controls. It cross-fits the nuisance models and reports a
standard error from the orthogonal score, as in Chernozhukov et al. (2018).
`model=` selects the partially linear model (`"plr"`), the interactive model
for a binary treatment (`"irm"`), and their IV versions (`"pliv"`,
`"iivm"`), the same four classes as DoubleML. With the same folds and
learners, `sp.dml` gives the same estimate and standard error as R
`DoubleML` on the Card schooling data below. `sp.dml_sensitivity` then asks
how strong an omitted confounder would have to be.

## When this applies

- **Estimand**: a single coefficient in a partially linear model, an average
  effect of a binary treatment, or a LATE with an instrument.
- **Assumption**: given the controls, the treatment is as good as random (or
  the instrument is). Machine learning helps with the functional form of the
  controls. It does not fix a missing confounder.
- **Data**: a cross-section (or a panel with clustered folds) with an outcome,
  a treatment and controls. DML pays off when controls are many or enter
  non-linearly.
- **Not the right tool** for heterogeneous effects by subgroup on its own;
  see `sp.causal_forest` and `sp.metalearner`.

## Install

```bash
pip install statspai
```

## 1. Partially linear model with fixed folds

The data are the 3,010 men from the NLS Young Men sample used by Card (1995):
log wage, years of schooling and five controls. Fixed folds and linear nuisance
models make the result exactly reproducible, which is how it is compared
with R.

```python
import numpy as np
import statspai as sp
from sklearn.linear_model import LinearRegression

df = sp.datasets.card_1995()
X = ["exper", "expersq", "black", "south", "smsa"]
folds = np.arange(len(df)) % 5

plr = sp.dml(data=df, y="lwage", treat="educ", covariates=X, model="plr",
             ml_g=LinearRegression(), ml_m=LinearRegression(), fold_indices=folds)
print(f"theta {plr.estimate:.6f}  se {plr.se:.6f}")
```

```text
theta 0.073699  se 0.003654
```

R `DoubleML::DoubleMLPLR` (1.0.2, `regr.lm` learners, the same folds through
`set_sample_splitting()`) returns 0.0736993 and 0.0036535 on these data.
Each extra year of schooling goes with about 7.4% higher wages, close to the
OLS coefficient (0.074), as it should be with linear nuisance models.

## 2. Machine-learning nuisance models

The point of DML is to swap in flexible learners. String shortcuts select
common scikit-learn models; any scikit-learn estimator also works.
`n_rep` repeats the cross-fitting with new splits and reports the median.

```python
rf = sp.dml(data=df, y="lwage", treat="educ", covariates=X, model="plr",
            ml_g="rf", ml_m="rf", n_folds=5, n_rep=5, seed=0)
print(f"random forest: theta {rf.estimate:.3f}  se {rf.se:.3f}")
```

```text
random forest: theta 0.076 se 0.004
```

Random forests move the estimate little here because five controls leave
little non-linearity to find. The number depends on the learner and the
splits, so report both.

## 3. DML with an instrument

Schooling is likely correlated with unobserved ability. Card instruments it
with growing up near a four-year college (`nearc4`).

```python
pliv = sp.dml(data=df, y="lwage", treat="educ", covariates=X, model="pliv",
              instrument="nearc4", ml_g=LinearRegression(), ml_m=LinearRegression(),
              ml_r=LinearRegression(), fold_indices=folds)
print(f"DML-IV: theta {pliv.estimate:.4f}  se {pliv.se:.4f}")
```

```text
DML-IV: theta 0.1311 se 0.0484
```

R `DoubleML::DoubleMLPLIV` gives 0.131067 (0.048389) with the same folds.
The estimate is close to the 2SLS coefficient of 0.132 in Card (1995),
Table 2, which `sp.ivreg` reproduces on these data.

## 4. How strong would a confounder have to be?

```python
sens = sp.dml_sensitivity(plr, cf_y=0.03, cf_d=0.03)
print(f"robustness value {sens.rv_q:.1%}")
print(f"bounds if the confounder explains 3%: "
      f"[{sens.adjusted_estimate_low:.3f}, {sens.adjusted_estimate_high:.3f}]")
```

```text
robustness value 31.7%
bounds if the confounder explains 3%: [0.068, 0.080]
```

A confounder would have to explain about 32% of the residual variation in
both wages and schooling to push the estimate to zero. These are the
omitted-variable bounds of Chernozhukov, Cinelli, Newey, Sharma and
Syrgkanis, and they match `sensitivity_analysis` in the Python DoubleML
package.

## What these numbers have been checked against

- `sp.parity_status("dml")`: the partially linear model with linear learners
  and shared folds matches R `DoubleML::DoubleMLPLR` 1.0.2 exactly
  (relative difference 0 for the estimate and the SE) in the cross-language
  module `tests/r_parity/08_dml.py`. That module runs on a replica of the
  Card data with the same columns, not on the real extract.
- Module `71_dml_family` does the same for `"irm"`, `"pliv"` and `"iivm"`
  against `DoubleMLIRM`, `DoubleMLPLIV` and `DoubleMLIIVM` on simulated
  data (1e-6 for PLIV, 1e-4 for the two with a logistic propensity).
- The R numbers quoted in sections 1 and 3 for the real Card extract were
  run by hand on 2026-12-18 (R 4.5.2, DoubleML 1.0.2). They agree with
  `sp.dml` to about 1e-15 but are not part of the automated suite.
- Against the Python `doubleml` package, PLR and PLIV agree to machine
  precision with the same scikit-learn learners and seed
  (`tests/external_parity/test_dml_python_parity.py`, see
  [sp.dml and DoubleML](../guides/sp_dml_vs_doubleml.md)). IRM and IIVM agree
  to machine precision too when both get the same folds. With the same seed they
  do not, because StatsPAI stratifies the folds of these two models, and the
  estimates then differ by about a tenth of a standard error.

## Check before you report

- **Learners.** Report which learners you used and compare at least two
  (lasso and random forest, say). Large differences mean the nuisance fits
  are doing real work and deserve scrutiny.
- **Splits.** Use `n_rep` of 5 or more with flexible learners. A single
  split can move the estimate by a noticeable fraction of its SE.
- **Overlap.** With `model="irm"`, check the propensity scores; StatsPAI
  trims at 0.01 by default (`trimming_threshold=`), as the Python DoubleML
  does. The R version uses 1e-12.
- **Clustering.** With repeated observations per unit, pass `cluster=` so
  folds and standard errors respect the clusters.
- **Confounding.** Report `sp.dml_sensitivity`. Cross-fitting does not
  protect against a variable you did not measure.

## Stata and R equivalents

| Model | Stata | R | StatsPAI |
| --- | --- | --- | --- |
| Partially linear | `ddml` with `partial` (SSC); `xporegress` (official, lasso) | `DoubleML::DoubleMLPLR` | `sp.dml(model="plr")` |
| Interactive (binary treatment) | `ddml` with `interactive` | `DoubleML::DoubleMLIRM` | `sp.dml(model="irm")` |
| Partially linear IV | `ddml` with `iv` | `DoubleML::DoubleMLPLIV` | `sp.dml(model="pliv")` |
| Interactive IV (LATE) | `ddml` with `interactiveiv` | `DoubleML::DoubleMLIIVM` | `sp.dml(model="iivm")` |
| Sensitivity | | | `sp.dml_sensitivity()` |

## Other Python options

Checked on 2026-12-18 against each package's PyPI page and documentation.

| Package | Version (date) | Licence | What its documentation lists |
| --- | --- | --- | --- |
| [DoubleML](https://docs.doubleml.org/stable/) | 0.11.5 (2026-12-01) | BSD-3-Clause | The reference implementation, with an R twin built on mlr3. PLR, logistic PLR, panel PLR, PLIV, IRM, average potential outcomes, IIVM, DiD with multiple periods, sample selection models, `RDFlex` for RD, and sensitivity analysis. |
| [EconML](https://www.pywhy.org/EconML/) | 0.17.1 (2026-11-18) | MIT | Heterogeneous effects: `LinearDML`, `SparseLinearDML`, `CausalForestDML`, `NonParamDML`, `KernelDML`, doubly robust learners, meta-learners, DML and DR IV, `DynamicDML`, policy trees, and a DoWhy integration. |
| [CausalML](https://github.com/uber/causalml) | 0.18.0 (2026-10-12) | Apache-2.0 | Uplift modelling and meta-learners, including the R-learner. |

DoubleML is the implementation StatsPAI's `sp.dml` is checked against, and
it covers more DML models than `sp.dml` does. EconML is the stronger choice
when the goal is effects that vary with covariates. StatsPAI's case is that
DML sits next to the rest of the workflow (regression, IV, DiD, tables) in
one API, with the checks above. We ran five
packages on the same data in
[double machine learning: which package?](dml-python-packages.md). See also the
[library comparison](python-econometrics-libraries.md).

**Learn the method.** [Chapter 17](https://brycewang-stanford.github.io/statspai-book/chapters/17-double-ml.html) of the free book
*Causal Inference with AI Agents*, with code in Python, Stata and R.

---

*Tested with StatsPAI 1.56.1 on 2026-12-18. The code and numbers on this page
are run by `tests/test_docs_task_pages.py`.
[Report a problem](https://github.com/brycewang-stanford/StatsPAI/issues).*
