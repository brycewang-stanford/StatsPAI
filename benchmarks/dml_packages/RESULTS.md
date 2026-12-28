# Python packages for double machine learning: an executed comparison

Run on 2026-12-27. The StatsPAI scripts ran again on 2026-12-28 with 1.67.0, and no
number in this report changed. Every number below comes from the scripts in this folder
(`setup.sh`, `run_all.sh`, `scripts/`). Raw outputs are in `out/`, and
`out/summary.md` holds the full side-by-side tables.
We maintain StatsPAI, one of the packages compared.

## 1. Environment

| Item | Value |
|---|---|
| Machine | Apple silicon Mac, limited to 2 threads |
| DoubleML, EconML, DoWhy | Python 3.12.11, NumPy 2.4.6, scikit-learn 1.9.1 |
| CausalML | Python 3.12.11, NumPy 2.5.5, scikit-learn 1.9.1 |
| Causalis, paneldml | Python 3.12.11, NumPy 2.5.5, scikit-learn 1.10.0 |
| StatsPAI | Python 3.11.15, NumPy 2.4.6, scikit-learn 1.9.1. Run from the source of the 1.67.0 release |
| R references | R 4.5.2, DoubleML 1.0.3, ddml 1.0.0, mlr3 1.6.0, mlr3learners 0.14.0, grf 2.6.1 |
| Stata reference | Stata 18 with ddml 1.4.4 |

`out/versions.txt` lists every Python dependency. `setup.sh` rebuilds these environments, with one
difference. It puts StatsPAI 1.67.0 from PyPI in Python 3.12. Set `STATSPAI_PYTHON` to use another install.

### Releases and licences (`out/pypi.txt`, `out/github.txt`, fetched 2026-12-27)

| Package | Version | First release | Latest release | Licence | Python | GitHub stars |
|---|---|---|---|---|---|---|
| [DoubleML](https://docs.doubleml.org/stable/) | 0.11.5 | 2020-12-04 | 2026-12-01 | BSD-3 | >=3.10 | 814 |
| [EconML](https://www.pywhy.org/EconML/) | 0.17.1 | 2019-03-06 | 2026-11-18 | MIT | >=3.9 | 4,891 |
| [CausalML](https://causalml.readthedocs.io/en/latest/) | 0.18.0 | 2019-08-12 | 2026-10-12 | Apache-2.0 | >=3.11 | 6,071 |
| [DoWhy](https://www.pywhy.org/dowhy/) | 0.14 | 2019-07-15 | 2025-11-08 | MIT | >=3.9, <3.14 | 8,461 |
| [Causalis](https://causalis.causalcraft.com/) | 1.2.0 | 2025-10-14 | 2026-12-05 | MIT | >=3.10, <3.15 | not logged |
| [paneldml](https://pypi.org/project/paneldml/) | 0.1.2 | 2026-12-20 | 2026-12-25 | Apache-2.0 | >=3.9 | not logged |
| [StatsPAI](https://github.com/brycewang-stanford/StatsPAI) | 1.67.0 | 2025-07-26 | 2026-12-28 | MIT | >=3.10 | 400 |

### Looked at and not compared

- [moderndid](https://pypi.org/project/moderndid/) 0.4.1. Its `didml` estimates staggered DiD with a different method, so
  there is no shared-fold match. Importing it took minutes on this machine and we stopped there.
- [doubleml-pipeline](https://pypi.org/project/doubleml-pipeline/) 0.2.7 wraps DoubleML and FLAML.
  [xcausal](https://pypi.org/project/xcausal/) 0.9.0 combines other causal ML packages.
  Neither adds a DML estimator of its own.
- calibrated-dml 0.1.0, insurance-causal 0.6.3, dynamicDML 0.2.0, logistic-dml 1.1.0 and double-debias 0.0.5
  are on PyPI. We listed them and did not run them.
- pyfixest 0.70.1 does not mention DML on its PyPI page.
- `ddml` on PyPI is a Datadog library. It is not the Stata or R package of that name. We found no Python port of those.

R ddml and Stata ddml are under the GPL. We used their output and documentation only and did not read their source.

## 2. Data, folds and learners

| Case | Data | Model |
|---|---|---|
| `pension` | 401(k), SIPP 1991, 9,915 households, from `doubleml.datasets.fetch_401K` | `net_tfa` on `e401`; IV models use `p401` with instrument `e401`; controls age, inc, educ, fsize, marr, twoearn, db, pira, hown |
| `bonus` | Pennsylvania reemployment bonus experiment, 5,099 claims, from `doubleml.datasets.fetch_bonus` | log weeks unemployed on treatment, 15 controls |
| `sim` | simulated, n = 2,000, effect 1 | the data set in the first code block of the docs page |
| `cluster` | simulated, 80 clusters of 25, effects 0.5 and -0.25 | one or two continuous treatments |
| `did` | simulated two-period panel, n = 2,000, ATT 2 | outcome change on treatment |

All packages read the same CSV files (`out/data.txt` has the SHA-256 sums). The folds are a column of the file.
CausalML and Causalis do not take folds, so for them `random_state=1` rebuilds the stored ones.
paneldml received the cross-fitted predictions through lookup learners.

Learners: `linear` is ordinary least squares for every regression and for the treatment model of the partially linear
model. `logit` uses an unpenalised logistic regression for the treatment. In the interactive models the propensity is
always logistic. `rf` is a scikit-learn random forest with 200 trees, at least 20 rows per leaf, 3 candidate features and
a fixed seed. Random forests in R and Stata are other programs, so they were not compared.

## 3. Shared folds and learners

Estimate, with the standard error in brackets. Full table with all 34 rows in `out/summary.md`.

| Case | DoubleML | StatsPAI | EconML | Causalis | R DoubleML | Stata ddml | R ddml |
|---|---|---|---|---|---|---|---|
| pension, PLR linear | 5905.186 (1533.202) | same | 5905.186 (1533.279) | not offered | same as DoubleML | 5905.177 (1533.297) | 5905.177 (1533.297) |
| pension, PLR forest | 8889.733 (1337.888) | same | 8889.733 (1337.956) | not offered | not run | not run | not run |
| pension, ATE linear | 1874.445 (3593.311) | same | 1874.445 (3593.492) | 1874.445 (3593.492) | same as DoubleML | same as DoubleML | 1874.445 (3593.492) |
| pension, ATE forest | 7963.911 (1160.269) | same | 7963.911 (1160.327) | 7963.911 (1160.327) | not run | not run | not run |
| pension, ATT linear | -950.514 (8932.484) | same | not offered | -950.514 (8932.934) | -955.610 (8936.969) | -955.610 (8936.969) | -949.240 (8931.812) |
| pension, ATT forest | 10557.967 (1650.827) | same | not offered | 10557.967 (1650.910) | not run | not run | not run |
| pension, PLIV linear | 8514.500 (2206.680) | same | same | not offered | same as DoubleML | 8514.487 (2206.817) | 8514.487 (2206.817) |
| pension, LATE linear | 2721.689 (5216.736) | same | not run | see below | same as DoubleML | not run | 2721.689 (5216.999) |
| bonus, PLR linear | -0.0723102 (0.0353473) | same | -0.0723102 (0.0353508) | not offered | same as DoubleML | not run | -0.0723098 (0.0353542) |
| sim, PLR linear | 0.990122 (0.059207) | same | 0.990122 (0.059222) | not offered | same as DoubleML | 0.990119 (0.059243) | 0.990119 (0.059243) |
| sim, ATE linear | 0.973858 (0.070911) | same | 0.973858 (0.070928) | not run | same as DoubleML | same as DoubleML | 0.973858 (0.070928) |
| cluster, PLR, clustered SE | 0.400914 (0.030289) | same | no clustered SE | not offered | not run | 0.400914 (0.030496) | not run |
| cluster, two treatments, first | 0.468926 (0.022752) | same | 0.468046 (0.022787) | not offered | same as DoubleML | not run | not run |
| did, ATT | 2.005460 (0.070721) | same | not offered | not offered | not run | not run | not run |

StatsPAI and Python DoubleML agree in all 12 printed digits in all 34 rows. DoWhy 0.14 through EconML returns 5905.186.

### Where the gaps come from

`scripts/run_by_hand.py` rebuilds each convention in NumPy from the same cross-fitted predictions, and `out/by_hand.txt`
reproduces the packages' numbers.

| Gap | Rule | Who |
|---|---|---|
| SE of the partially linear model | variance of the score over n | DoubleML, StatsPAI, R DoubleML |
| | the same times n / (n - 1) | EconML default. `cov_type="HC0"` gives the row above |
| | regression with an intercept, HC1 | Stata ddml, R ddml. The intercept also moves the estimate in the seventh digit |
| SE of the ATE | variance over n | DoubleML, StatsPAI, R DoubleML, Stata ddml |
| | variance over n - 1 | EconML, Causalis, R ddml, paneldml |
| Treated share in the ATT score | full sample | DoubleML, StatsPAI, Causalis, paneldml |
| | test fold | R DoubleML, Stata ddml |
| | training folds | R ddml |
| DML1 or DML2 | pooled score (DML2) | the default everywhere |
| | average over folds (DML1) | an option in R DoubleML, 5905.374 on `pension` |
| Normalised weights | same estimate, 1993.604 on `pension` | SE 3496.101 in DoubleML and StatsPAI, 3489.224 in Causalis, which also corrects for the estimated normalising constants |
| Two treatments | one after the other, each with the other among the controls | DoubleML, StatsPAI |
| | residualised together | EconML |

- **One outcome model or two.** EconML's `LinearDRLearner` fits one outcome model with the arm as a column. With linear
  learners that gives 2980.949 (3460.861) on `pension`. The table uses a small learner that fits each arm separately.
  Causalis does the same with the instrument in its IV model. On folds drawn over instrument and treatment jointly it
  returns 5286.720 (4447.835), and 3727.770 (4587.456) once each instrument arm has its own model. DoubleML and StatsPAI
  return 3727.770 (4587.456) on those folds.
- **Trimming.** The logistic propensities lie between 0.033 and 0.978 in all three files, so no bound was reached.
- **paneldml ATT.** Its standard error differs, 0.09197 against 0.08824 on `sim`. We did not trace the reason.
- **EconML clusters.** `groups=` keeps a cluster in one fold and leaves the standard error at 0.022352. The clustered one is
  0.030289. Asking for `cov_type="cluster"` is refused.
- **DoubleML and one-sided take-up.** With the default `subgroups`, `DoubleMLIIVM` and logistic learners stop with an error on
  `pension`, because nobody without eligibility participates. The table sets `always_takers` to False.

### CausalML

The R-learner with a constant effect solves the partially linear score. Its estimate agrees with the others
(6103.364 and 8889.733 on `pension`, -0.0723102 on `bonus`). The interval of `estimate_ate()` does not. It implies a standard error
of 12.50 where the others give 1472.42, and 0.000496 where they give 0.0353473. In 200 simulated samples with a true effect of 1, the
95% interval covered it in 5.5% of cases. The estimates had a standard deviation of 0.0656 and the average reported
standard error was 0.0020. See [issue 1071](https://github.com/uber/causalml/issues/1071), closed 2026-11-25, after the 0.18.0 release.
[Issue 1109](https://github.com/uber/causalml/issues/1109) reports a too small standard error in the DR-learner, closed 2026-12-14.
[Issue 1115](https://github.com/uber/causalml/issues/1115) on unstable estimates with the default propensities is open. With three random
arms and no effect, ten seeds gave estimates from -2.03 to 4.82 with the default propensities and from -0.03 to 0.06 with `p` given
(end of `out/causalml.txt`).

A linear probability model for the treatment is refused when a fitted value leaves (0, 1), and so is a continuous treatment.

## 4. Defaults, ten seeds

`scripts/run_defaults.py`. The seed changes the split and any randomness inside the learner. DoubleML has no default learner, so we
chose a lasso and the forest of section 2.

| Setting, `pension` | Mean | Lowest | Highest | Mean SE | Spread / SE |
|---|---|---|---|---|---|
| DoubleML PLR, lasso | 5878 | 5737 | 5979 | 1532 | 0.16 |
| DoubleML PLR, forest | 8780 | 8567 | 8999 | 1346 | 0.32 |
| DoubleML PLR, forest, 10 repeats | 8767 | 8607 | 8844 | 1345 | 0.18 |
| DoubleML IRM, forest | 7833 | 7765 | 8062 | 1167 | 0.25 |
| StatsPAI PLR default (stacking) | 8579 | 8362 | 8952 | 1418 | 0.42 |
| StatsPAI PLR, forest | 8780 | 8567 | 8999 | 1346 | 0.32 |
| StatsPAI IRM default (boosted trees) | 8415 | 7456 | 9656 | 1389 | 1.58 |
| Causalis IRM default (CatBoost, 4 folds) | 9236 | 8323 | 10596 | 1550 | 1.47 |
| EconML LinearDML default (automatic, 2 folds) | 7340 | 5371 | 8600 | 1465 | 2.20 |
| EconML LinearDML, 5 folds, 5 repeats, five seeds | 8185 | 6692 | 9108 | 1448 | 1.67 |
| EconML LinearDRLearner default (automatic, 2 folds) | 2169 | -7725 | 8161 | 5912 | 2.69 |
| CausalML XGBRRegressor default | 7015 | 5537 | 8841 | 14 | SE not usable |

- With the same forest and seeds, DoubleML and StatsPAI return the same ten estimates and standard errors.
- `out/econml_auto.txt` lists what EconML's automatic selection chose. The treatment model was always the logistic one. The outcome
  model was a lasso in four of ten seeds (5371 to 7020) and a forest in six (7316 to 8600).
- On the simulated data every setting stays within about two standard errors of the truth, leaving out CausalML, whose
  standard error is not usable. See `out/summary.md`.

## 5. Sensitivity and heterogeneity

401(k), linear learners, confounder strength 3% and 3%, one-sided 95% limits:

| | DoubleML | StatsPAI | EconML |
|---|---|---|---|
| PLR bounds | 2111.515, 9698.857 | same | same |
| PLR limits | -355.6, 12356.6 | -546.2, 12166.0 | -548.4, 12164.5 |
| PLR robustness value | 4.63%, adjusted 2.72% | 4.63%, adjusted 2.59% | 4.63%, adjusted 2.59% |
| IRM bounds | -2020.161, 5769.051 | same | same |
| IRM limits | -7800.0, 11844.5 | -8095.6, 11548.8 | -8095.6, 11548.8 |

DoubleML 0.11.5 attaches the two standard errors to the wrong bounds. The fix is
[pull request 493](https://github.com/DoubleML/doubleml-for-py/pull/493), merged on 2026-12-18 and not yet released.
EconML has no separate one-sided option, so we passed `alpha=0.10`.

Effect projected on income in 10,000 dollars, interactive model, linear learners (`out/hte.txt`):

| | Slope | SE |
|---|---|---|
| DoubleML, default | -9890.456 | 10744.75 |
| StatsPAI, HC1 | -9890.456 | 10745.83 |
| EconML, HC1 | -9890.456 | 10745.83 |

Average effect from causal forests, 2,000 trees, three seeds. The packages fit their own nuisance models:

| | Estimates | Standard errors |
|---|---|---|
| R grf | 7897, 7896, 7898 | 1141, 1140, 1139 |
| StatsPAI | 7913, 7854, 8014 | 1128, 1132, 1127 |
| EconML CausalForestDML | 5381, 2595, 4903 | 4018, 3451, 4289 |

## 6. Installation notes

- `pip install causalml` picked scikit-learn 1.10.0, and `import causalml.inference.meta` then fails with a `TypeError`
  about `penalty`. See [issue 1107](https://github.com/uber/causalml/issues/1107), closed 2026-12-13, not in a release yet. We pinned scikit-learn 1.9.1.
- Causalis draws its IV folds itself, and neither of its two models offers repeated cross-fitting (`n_rep=1` only).

## 7. Features and evidence

`scripts/probe_features.py` calls the options, and `out/features.txt` has the replies. A `NO` line is a refusal or an error.
The rest of the table on the docs page comes from the class lists of the installed versions and these pages:

- DoubleML: [models](https://docs.doubleml.org/stable/guide/models.html), [user guide](https://docs.doubleml.org/stable/guide/guide.html), [coverage simulations](https://docs.doubleml.org/doubleml-coverage/)
- EconML: [orthogonal learning](https://www.pywhy.org/EconML/spec/estimation/dml.html), [doubly robust learning](https://www.pywhy.org/EconML/spec/estimation/dr.html)
- CausalML: [methodology](https://causalml.readthedocs.io/en/latest/methodology.html)
- Causalis: [documentation](https://causalis.causalcraft.com/)
- StatsPAI: [sp.dml and DoubleML](https://brycewang-stanford.github.io/StatsPAI/guides/sp_dml_vs_doubleml/), `sp.parity_status("dml")`

What StatsPAI does not offer here: several instruments in the partially linear IV model, treatment arms inside `sp.dml`, DML1,
staggered DiD with DML, quantile effects with DML, learner tuning, and stacking outside the partially linear model. DoubleML has most of these.

## 8. Limits

- One machine, one operating system, two public data sets.
- Not every option was compared. Section 3 lists what was.
- The random-forest results are for scikit-learn forests with one set of tuning values.
- Defaults were run with ten seeds, so the spreads are rough.
