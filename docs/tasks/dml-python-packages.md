---
description: Which Python package for double machine learning? We ran DoubleML, EconML, CausalML, Causalis and StatsPAI on the same data with the same folds and learners, checked them against R and Stata, and then measured how far each default moves with the random split.
---

# Double machine learning in Python: which package?

**Short answer.** With the same folds and the same learners, the packages below
return the same estimate of an average effect. Your choice of learner moves the
number far more than your choice of package. **DoubleML** is the reference
implementation and covers the most DML models, so it is the safe first choice.
**EconML** is the one for effects that vary with covariates. Pass it your own
learners, because its automatic choice can change with the random seed.
**StatsPAI** has the common DML models in one API with regression, IV and DiD.
It returns the same numbers as Python DoubleML, and it covers fewer DML models.
**Causalis** is a newer package for average effects of a binary treatment.
**CausalML** is built for uplift modelling. Do not use the interval from its
R-learner in 0.18.0, which is far too narrow.

## How this comparison was made

- **Data.** The 401(k) file from the 1991 SIPP (9,915 households, effect of
  eligibility on net financial assets, nine controls), the Pennsylvania
  reemployment bonus experiment (5,099 claims), and simulated files with a known
  effect.
- **Two comparisons.** First, the same folds and the same scikit-learn learners
  in every package. Then each package's own defaults, ten seeds each.
- **Versions.** DoubleML 0.11.5, EconML 0.17.1, CausalML 0.18.0, Causalis
  1.2.0, StatsPAI 1.67.0, on Python 3.11 and 3.12. The references are R
  DoubleML 1.0.3, R ddml 1.0.0 and Stata ddml 1.4.4. Everything was run on
  2026-12-27, and StatsPAI again on 2026-12-28 with 1.67.0. No number changed.
- **Reproduce.** The scripts, raw logs and the full report are in
  [`benchmarks/dml_packages/`](https://github.com/brycewang-stanford/StatsPAI/tree/main/benchmarks/dml_packages).

We maintain StatsPAI. If a cell below is wrong or out of date, please
[open an issue](https://github.com/brycewang-stanford/StatsPAI/issues).

## Result 1: same folds and learners, same estimate

Effect of 401(k) eligibility on net financial assets, in dollars, with standard
errors in brackets. The first three columns use linear and logistic regression
as learners. The last one uses random forests.

| | Partially linear | Interactive, ATE | Interactive, ATT | Partially linear, forest |
| --- | --- | --- | --- | --- |
| R DoubleML | 5,905.19 (1,533.20) | 1,874.45 (3,593.31) | −955.61 (8,936.97) | not comparable |
| Stata ddml | 5,905.18 (1,533.30) | 1,874.45 (3,593.31) | −955.61 (8,936.97) | not comparable |
| R ddml | 5,905.18 (1,533.30) | 1,874.45 (3,593.49) | −949.24 (8,931.81) | not comparable |
| DoubleML | 5,905.19 (1,533.20) | 1,874.45 (3,593.31) | −950.51 (8,932.48) | 8,889.73 (1,337.89) |
| StatsPAI | 5,905.19 (1,533.20) | 1,874.45 (3,593.31) | −950.51 (8,932.48) | 8,889.73 (1,337.89) |
| EconML | 5,905.19 (1,533.28) | 1,874.45 (3,593.49) | — | 8,889.73 (1,337.96) |
| Causalis | — | 1,874.45 (3,593.49) | −950.51 (8,932.93) | — |
| CausalML | error | — | — | 8,889.73 (**12.31**) |

A random forest in R is a different program, so its folds could be shared but
its predictions could not.

DoubleML and StatsPAI agree to all 12 printed digits in the 34 cases we ran. The
cases also cover IV models, clustered errors, two treatments and two-period DiD.
The small gaps in the table come from conventions, and we reproduced each of them
by hand.

- **Divisor.** EconML and Causalis divide the variance by n − 1, DoubleML and
  StatsPAI by n. `cov_type="HC0"` removes the gap in EconML.
- **Intercept.** The two ddml packages put an intercept in the last regression of
  the partially linear model.
- **ATT.** The score needs the share of treated units. DoubleML in Python,
  StatsPAI and Causalis take it from the full sample, R DoubleML and Stata ddml
  from each test fold, R ddml from the training folds.
- **DML1 or DML2.** All of them pool the folds before solving for the effect
  (DML2). R DoubleML can also average over folds (DML1), which gives 5,905.37.
- **Trimming.** No logistic propensity score reached a trimming bound, so the
  different bounds played no role in these columns.

One gap is not a convention. CausalML's estimate is right, but its reported
interval was 70 to 120 times narrower than the others on the two public files. In
200 simulated samples, its 95% interval contained the true effect in 5.5% of
cases. The [report](https://github.com/uber/causalml/issues/1071) was closed on
2026-11-25, after the 0.18.0 release. The error in the first column is a refusal,
because CausalML does not accept fitted propensities outside 0 and 1.

StatsPAI on simulated data with a true effect of 1, run here:

```python
import numpy as np
import pandas as pd
import statspai as sp
from sklearn.linear_model import LinearRegression, LogisticRegression

rng = np.random.default_rng(2027)
n = 2000
X = rng.normal(size=(n, 5))
p = 1 / (1 + np.exp(-(0.8 * X[:, 0] - 0.5 * X[:, 1])))
d = (rng.uniform(size=n) < p).astype(int)
y = 1.0 * d + X[:, 0] + 0.5 * X[:, 1] ** 2 + rng.normal(size=n)
names = [f"x{i}" for i in range(1, 6)]
df = pd.DataFrame(X, columns=names).assign(d=d, y=y)

ols = LinearRegression()
logit = LogisticRegression(C=1e10, tol=1e-10, max_iter=5000)
spec = dict(data=df, y="y", treat="d", covariates=names, ml_g=ols)
folds = np.arange(n) % 5
plr = sp.dml(**spec, model="plr", ml_m=ols, fold_indices=folds)
ate = sp.dml(**spec, model="irm", ml_m=logit, fold_indices=folds)
print(f"Partially linear {plr.estimate:.4f} (SE {plr.se:.4f})")
print(f"Interactive, ATE {ate.estimate:.4f} (SE {ate.se:.4f})")
```

```text
Partially linear 0.9901 (SE 0.0592)
Interactive, ATE 0.9739 (SE 0.0709)
```

DoubleML and R DoubleML return the same four numbers. In DoubleML the folds go in
through `set_sample_splitting`:

```py
import doubleml as dml

splits = [(np.flatnonzero(folds != k), np.flatnonzero(folds == k)) for k in range(5)]
m = dml.DoubleMLPLR(dml.DoubleMLData(df, "y", "d", names), ols, ols)
m.set_sample_splitting([splits])
m.fit()
```

## Result 2: the split and the learner move the answer

Look at the 401(k) table again. The partially linear model gives 5,905 with
linear learners and 8,890 with forests. The interactive model gives 1,874 and
7,964. No package choice comes close to that. When treatment was randomised, as in
the bonus experiment, the learner mattered much less. The partially linear model
gave −0.072 with linear learners and −0.078 with forests, with a standard error of
0.035 both times.

The next table leaves every setting at its default and changes only the seed, ten
times. The last column is the distance between the lowest and the highest
estimate, divided by the average standard error.

| 401(k), ten seeds | Mean | Lowest to highest | Average SE | Spread / SE |
| --- | --- | --- | --- | --- |
| DoubleML, partially linear, lasso (our choice) | 5,878 | 5,737 to 5,979 | 1,532 | 0.16 |
| DoubleML, partially linear, forest (our choice) | 8,780 | 8,567 to 8,999 | 1,346 | 0.32 |
| the same with ten repeats | 8,767 | 8,607 to 8,844 | 1,345 | 0.18 |
| StatsPAI, partially linear | 8,579 | 8,362 to 8,952 | 1,418 | 0.42 |
| StatsPAI, interactive | 8,415 | 7,456 to 9,656 | 1,389 | 1.58 |
| Causalis, interactive | 9,236 | 8,323 to 10,596 | 1,550 | 1.47 |
| EconML `LinearDML` | 7,340 | 5,371 to 8,600 | 1,465 | 2.20 |
| EconML `LinearDRLearner` | 2,169 | −7,725 to 8,161 | 5,912 | 2.69 |
| CausalML `XGBRRegressor` | 7,015 | 5,537 to 8,841 | 14 | see above |

DoubleML has no default learner and asks you to name one. We gave it a lasso and
a random forest. With the same forest and the same seeds, StatsPAI drew the same
folds as DoubleML and returned the same ten estimates.

- **EconML** uses two folds and picks a learner by cross-validation. For
  `LinearDML` the pick changed with the seed. The four seeds that chose a lasso
  for the outcome gave 5,371 to 7,020, and the six that chose a forest gave 7,316
  to 8,600. Five folds with five repeats did not settle it. Five seeds still
  ranged from 6,692 to 9,108. Naming the learner does.
- **StatsPAI** stacks a lasso, a ridge, a forest and boosted trees for the
  partially linear model. That is steady, and it was the slowest default in this
  table. The interactive model defaults to boosted trees alone and moves much
  more.

Repeating the cross-fitting reduces the part that comes from the split. On the
simulated data above, twenty seeds with one split each, then with ten splits each:

```python
fit = dict(**spec, model="irm", ml_m=logit, n_folds=5)
one = [sp.dml(**fit, random_state=s).estimate for s in range(20)]
ten = [sp.dml(**fit, n_rep=10, random_state=s).estimate for s in range(20)]
print(f"one split   {min(one):.3f} to {max(one):.3f}")
print(f"ten splits  {min(ten):.3f} to {max(ten):.3f}")
```

```text
one split 0.947 to 0.973
ten splits 0.961 to 0.969
```

## Which features each package offers

"—" means we did not find it in the tested version.

| Feature | StatsPAI | DoubleML | EconML | CausalML | Causalis |
| --- | --- | --- | --- | --- | --- |
| Partially linear model | yes | yes | yes | R-learner, estimate only | — |
| Interactive model, ATE | yes | yes | yes | DR-learner, TMLE | yes |
| Interactive model, ATT | yes | yes | causal forest only | — | yes |
| Partially linear IV | one instrument | several instruments | several instruments | — | — |
| Interactive IV (LATE) | yes | yes | other estimators, `LinearDRIV` | DR-IV learner | yes |
| Several treatments at once | partially linear model | yes, with joint bands | yes | — | — |
| Treatment with several arms | outside `sp.dml`, without cross-fitting | yes | yes | yes | yes |
| Clustered standard errors | one- and two-way | one- and two-way | — | — | one-way |
| Two-period DiD with DML | yes | yes | — | — | — |
| Staggered DiD with DML | — | yes | — | — | — |
| Panel fixed effects with DML | yes | yes | — | — | — |
| Treatment sequences | yes | — | yes | — | — |
| Quantile effects with DML | — | yes | — | — | — |
| Choose the folds yourself | yes | yes | yes | — | — |
| Repeated cross-fitting | yes | yes | yes | — | — |
| Learner tuning or selection | stacking, partially linear model | tuning | automatic selection | — | — |
| Omitted-variable bounds | yes, not for IV | yes | yes | other checks | yes |
| Effect as a function of covariates | linear projection, groups | linear projection, groups | main focus | main focus | groups |
| Causal forest | yes | — | yes | yes | — |

In EconML the `groups` argument keeps clusters inside one fold. It does not
change the standard error. In our clustered simulation that error stayed at
0.0224, and the clustered one is 0.0303.

**Sensitivity analysis.** For a confounder that explains 3% of the residual
variation on each side, the three packages we ran report bounds of 2,112 to 9,699
for the partially linear model. The confidence limits around the bounds differ. StatsPAI gives −546 to 12,166, EconML −548 to 12,164, and DoubleML
0.11.5 gives −356 to 12,357. DoubleML had the two standard errors swapped. The
[fix](https://github.com/DoubleML/doubleml-for-py/pull/493) was merged on
2026-12-18 and was not in a release on the day of our run.

**Heterogeneous effects.** We projected the effect on income with the same folds
and learners. StatsPAI, DoubleML and EconML gave the same slope. For causal
forests we compared the average effect with R `grf`, which gave 7,896 to 7,898
over three seeds. StatsPAI gave 7,854 to 8,014. EconML's `CausalForestDML`, with
its automatic nuisance learners, gave 2,595 to 5,381 with standard errors of
3,451 to 4,289.

## Evidence, maintenance and agent support

| | StatsPAI | DoubleML | EconML | CausalML | Causalis |
| --- | --- | --- | --- | --- | --- |
| How the numbers are checked | stored R and Python results | own re-implementations, R twin, published coverage simulations | tests on simulated data, Monte Carlo scripts | tests on simulated data | tests against DoubleML |
| First release | 2025-07-26 | 2020-12-04 | 2019-03-06 | 2019-08-12 | 2025-10-14 |
| Latest release | 2026-12-28 | 2026-12-01 | 2026-11-18 | 2026-10-12 | 2026-12-05 |
| Python | 3.10 or later | 3.10 or later | 3.9 or later | 3.11 or later | 3.10 to 3.14 |
| Agent support | MCP server, function schemas, `llms.txt` | — | — | — | `llms.txt` |
| Licence | MIT | BSD-3 | MIT | Apache-2.0 | MIT |

DoWhy runs its DML estimates through EconML and returned the same 5,905.19. The
PyPI package called `ddml` is a Datadog library and has nothing to do with Stata's
ddml. We found no Python port of that one. Newer and smaller packages are listed
in the full report.

## Defaults to set

- **Learner.** Name it, and report a second one next to it.
- **Seed and repeats.** Set the seed. Use repeated cross-fitting, `n_rep` in
  StatsPAI and DoubleML, `mc_iters` in EconML.
- **EconML folds.** The default is `cv=2`. DoubleML and StatsPAI use five, so
  pass `cv=5` to match them.
- **EconML and Causalis outcome models.** EconML's `LinearDRLearner` and the IV
  model in Causalis fit one outcome model with the treatment or the instrument as
  an extra column. DoubleML and StatsPAI fit one model per arm. With linear
  learners the ATE was 2,981 instead of 1,874. A learner that splits the arms
  itself closes the gap, and the tables above use one.
- **EconML trimming.** `LinearDRLearner` clips propensities at 1e-6 by default.
  DoubleML, StatsPAI and Causalis clip at 0.01.
- **DoubleML and one-sided take-up.** If nobody can take the treatment without
  the instrument, pass `subgroups={"always_takers": False, "never_takers": True}`
  to the interactive IV model. With logistic learners the default stopped with an
  error. StatsPAI detects this case itself.
- **CausalML propensities.** Pass your own `p`. In a simulation with three random
  arms and no effect at all, the DR-learner with its default propensities gave
  estimates from −2.03 to 4.82 over ten seeds. With `p` given they stayed between
  −0.03 and 0.06. There is an
  [open report](https://github.com/uber/causalml/issues/1115).
- **CausalML and scikit-learn.** A fresh install picked scikit-learn 1.10.0, and
  importing CausalML 0.18.0 then failed. Pin scikit-learn to 1.9.1.
- **StatsPAI speed.** Name a learner, such as `ml_g="lasso", ml_m="lasso"`, if
  the default is too slow. For the interactive model, set `n_rep` as well.

## How to choose

- **DML is the main method of the paper, or you need staggered DiD, quantile
  effects, sample selection, several instruments or tuning**: DoubleML.
- **The question is who gains most, or which policy to assign**: EconML, with
  learners you name.
- **Uplift scores for marketing-style experiments**: CausalML, for its scores.
  Take the standard error of an average effect from another package.
- **One binary treatment, clustered errors, sensitivity bounds**: Causalis also
  covers this case. It does not repeat the cross-fitting, so check a few seeds.
- **DML next to OLS, IV and DiD in one workflow, Stata or R habits, or an AI agent
  doing the work**: StatsPAI. Check the evidence behind the function with
  `sp.parity_status("dml")`.

The [DML task page](double-machine-learning.md) walks through one analysis in
StatsPAI. The guide on
[sp.dml and DoubleML](../guides/sp_dml_vs_doubleml.md) lists the options side by
side, and the [library comparison](python-econometrics-libraries.md) covers Python
econometrics beyond DML. There is a similar comparison for
[IV](iv-python-packages.md).

**Learn the method.** [Chapter 17](https://brycewang-stanford.github.io/statspai-book/chapters/17-double-ml.html) of the free book
*Causal Inference with AI Agents*, with code in Python, Stata and R.

---

*Run on 2026-12-27, StatsPAI on 2026-12-28, with the versions above. Package facts come from each
package's own documentation, linked in the
[full report](https://github.com/brycewang-stanford/StatsPAI/blob/main/benchmarks/dml_packages/RESULTS.md).
The StatsPAI code on this page is run by `tests/test_docs_task_pages.py`.
[Report a correction](https://github.com/brycewang-stanford/StatsPAI/issues).*
