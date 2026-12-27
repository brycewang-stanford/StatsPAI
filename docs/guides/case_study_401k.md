# Case study: reproducing the DoubleML / hdm 401(k) result with `sp.dml`

The effect of **401(k) eligibility on net financial assets** is the
canonical applied example for double machine learning. It appears in the
[DoubleML][doubleml] "Getting Started" vignette and traces back to
Chernozhukov & Hansen (2004) and the `hdm` package (Chernozhukov, Hansen
& Spindler, *The R Journal* 8(2), 2016). This page shows that `sp.dml`
reproduces that result, side by side with `doubleml-for-py` on the *same
data*.

[doubleml]: https://github.com/DoubleML/doubleml-for-py

## Getting the data (no bundling)

StatsPAI ships **no copy** of the 401(k) data. The dataset is pulled
from DoubleML's own public distribution, so there is a single,
canonical, license-clear source and nothing to keep in sync:

```python
from doubleml.datasets import fetch_401K
df = fetch_401K(return_type="DataFrame")     # 9,915 households, 14 columns
# outcome: net_tfa (net financial assets)
# treatment: e401  (eligible for a 401(k))
# controls: age, inc, educ, fsize, marr, twoearn, db, pira, hown
df = df.astype(float)                        # the file stores single precision
```

The file also has `nifa` (non-401(k) financial assets) and `tw` (total wealth).
They are not controls. Both contain part of the outcome, and `nifa` has a
correlation of 0.94 with it. Until December 2026 this page included them, which
gave an estimate near 8,300 with a standard error near 520 that was far too
precise.

`fetch_401K` requires `doubleml` (`pip install doubleml`); it is **not**
a runtime dependency of StatsPAI. The extract originates from the 1991
SIPP (a U.S. Census survey) via Chernozhukov & Hansen's replication data.

## Estimating the effect with `sp.dml`

```python
import statspai as sp

y, d = "net_tfa", "e401"
covs = ["age", "inc", "educ", "fsize", "marr", "twoearn",
        "db", "pira", "hown"]

# Partially linear model (lasso nuisances)
plr = sp.dml(data=df, y=y, treat=d, covariates=covs,
             model="plr", ml_g="lasso", ml_m="lasso",
             n_folds=5, random_state=42)
print(plr.summary())          # estimate 5,887, se 1,528

# Interactive (AIPW) model — ATE
irm = sp.dml(data=df, y=y, treat=d, covariates=covs,
             model="irm", ml_g="lasso", ml_m="logistic",
             n_folds=5, random_state=42)

# Rigorous-Lasso (hdm) nuisances — the theory-correct plug-in penalty
plr_hdm = sp.dml(data=df, y=y, treat=d, covariates=covs,
                 model="plr", ml_g="rlasso", ml_m="rlasso",
                 n_folds=5, random_state=42)
```

## Results

StatsPAI 1.65.1, `n_folds=5`, seed 42, run on 2026-12-27:

| Model | Estimate (se), dollars |
| --- | --- |
| **PLR** (lasso) | 5,887 (1,528) |
| **IRM** ATE (lasso + logistic) | 2,274 (3,297) |
| **PLR**, rigorous-Lasso (`hdm`) nuisances | 5,934 (1,540) |

The next table gives `sp.dml` and `doubleml-for-py` 0.11.5 the same folds and the
same scikit-learn learners (`LassoCV`, and `LogisticRegressionCV` for the
propensity score, both on standardised controls):

```python
import numpy as np
import doubleml as dml
from sklearn.linear_model import LassoCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

folds = np.arange(len(df)) % 5
splits = [(np.flatnonzero(folds != k), np.flatnonzero(folds == k)) for k in range(5)]
lasso = make_pipeline(StandardScaler(), LassoCV())

theirs = dml.DoubleMLPLR(dml.DoubleMLData(df, y, d, covs), lasso, lasso)
theirs.set_sample_splitting([splits])
theirs.fit()
ours = sp.dml(data=df, y=y, treat=d, covariates=covs, model="plr",
              ml_g=lasso, ml_m=lasso, fold_indices=folds)
```

| Model, shared folds | `sp.dml` | `doubleml-for-py` |
| --- | --- | --- |
| PLR | 5,921.02 (1,532.31) | 5,921.02 (1,532.31) |
| IRM, ATE | 1,949.75 (3,610.11) | 1,949.75 (3,610.11) |

**Reading the tables.** The two packages agree to rounding. The partially linear
model finds a positive effect of about 5,900 dollars. The interactive model
with a linear outcome learner says little: its standard error is above 3,000,
and the estimate moves by hundreds of dollars with the split. The learner matters
a great deal on these data. With random forests the same two models give 8,890 and 7,964 dollars, with standard errors of 1,338 and
1,160 ([package comparison](../tasks/dml-python-packages.md)). Report more
than one learner.

For the rigorous-Lasso (`hdm`) side of the same workflow — `sp.rlasso`,
`rlasso_effect`, `rlasso_iv`, `rlassologit`, all pinned to `hdm` to
machine precision — see
[Rigorous (data-driven) Lasso — `sp.rlasso` and the `hdm` port](rigorous_lasso_hdm.md).

## References

- Chernozhukov, V. & Hansen, C. (2004). The Effects of 401(k)
  Participation on the Wealth Distribution: An Instrumental Quantile
  Regression Analysis. *Review of Economics and Statistics*, 86(3),
  735–751. doi
  [`10.1162/0034653041811734`](https://doi.org/10.1162/0034653041811734).
- Chernozhukov, V., Hansen, C. & Spindler, M. (2016). hdm:
  High-Dimensional Metrics. *The R Journal*, 8(2), 185–199.
  doi [`10.32614/RJ-2016-040`](https://doi.org/10.32614/RJ-2016-040).
- Bach, P., Chernozhukov, V., Kurz, M.S. & Spindler, M. (2022).
  DoubleML — An Object-Oriented Implementation of Double Machine
  Learning in Python. *Journal of Machine Learning Research*, 23(53),
  1–6.
- Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C.,
  Newey, W. & Robins, J. (2018). Double/debiased machine learning for
  treatment and structural parameters. *The Econometrics Journal*,
  21(1), C1–C68. doi
  [`10.1111/ectj.12097`](https://doi.org/10.1111/ectj.12097).
