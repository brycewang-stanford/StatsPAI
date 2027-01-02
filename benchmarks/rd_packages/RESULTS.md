# Python packages for regression discontinuity: an executed comparison

Run on 2026-12-27. The StatsPAI scripts ran again on 2027-01-02 with 2.0.1 from PyPI.
Its default now follows R 4.1.4 (4.0.0 before 2.0), so the two StatsPAI columns of section 3 are new. The other
numbers are the same to the digits shown. The timings are those of 2026-12-27. Every number below comes from the scripts in this folder
(`setup.sh`, `run_all.sh`, `scripts/`). Raw outputs are in `out/`. We maintain
one of the packages compared (StatsPAI). GPL packages were run as black boxes,
from their public documentation; their source code was not read.

## 1. Environment

| Item | Value |
|---|---|
| Machine | Apple M3, 8 cores, 24 GB, macOS 26.6.2. Not idle: other jobs were running |
| Python | 3.12.11, uv environments, every script run with `python -I`, two threads |
| Shared deps | numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, numba 0.68.1. Full list in `out/versions.txt` |
| Separate environments | rdrobust-rust; StataFlow, lddtest and insurance-rdd (lddtest pins pandas < 3); DoWhy; rdrobust without numba |
| R reference | R 4.5.2 with rdrobust 4.1.4, rddensity 3.0, rdlocrand 3.0, rdpower 3.0, RDHonest 1.0.3 (CRAN on the day), and rdrobust 4.0.0 from the CRAN archive. All in private libraries. The machine's own R library was not changed |

### Versions and licences (PyPI, 2026-12-27, `out/pypi.txt`)

| Package | Version | Uploaded | Licence | Source |
|---|---|---|---|---|
| rdrobust | 2.1.4 | 2026-12-23 | GPL-3.0-only | https://pypi.org/project/rdrobust/ |
| rddensity | 3.0.1 | 2026-12-26 | GPL-3.0-only | https://pypi.org/project/rddensity/ |
| rdlocrand | 3.0.1 | 2026-12-24 | GPL-3.0-only | https://pypi.org/project/rdlocrand/ |
| rdpower | 2.0.1 | 2026-12-25 | GPL-3.0-only | https://pypi.org/project/rdpower/ |
| rdmulti | 2.0.1 | 2026-12-26 | GPL-3.0-only | https://pypi.org/project/rdmulti/ |
| rd2d | 1.0.0 | 2026-05-27 | GPL-3.0-only | https://pypi.org/project/rd2d/ |
| rdhte | 0.1.0 | 2026-05-22 | GPL-3.0-only | https://pypi.org/project/rdhte/ |
| diff-diff | 4.3.0 | 2026-12-25 | MIT | https://pypi.org/project/diff-diff/ |
| rdrobust-rust | 0.1.1 | 2026-10-18 | GPL-3.0-only | https://pypi.org/project/rdrobust-rust/ |
| StataFlow | 1.4.0 | 2026-12-02 | MIT | https://pypi.org/project/stataflow/ |
| StatsPAI | 2.0.1 | 2027-01-02 | MIT | https://pypi.org/project/statspai/ |
| DoubleML | 0.11.5 | 2026-12-01 | BSD-3-Clause | https://pypi.org/project/doubleml/ |
| rdhonest | 0.0.1 | 2026-01-26 | GPL-3.0 | https://pypi.org/project/rdhonest/ |
| CausalPy | 0.9.0 (1.0.0rc2 is a pre-release) | 2026-07-28 | Apache-2.0 | https://pypi.org/project/causalpy/ |
| rdd | 0.0.3 | 2019-05-24 | MIT | https://pypi.org/project/rdd/ |
| DoWhy | 0.14 | 2025-11-08 | MIT | https://pypi.org/project/dowhy/ |
| lddtest | 0.1.2 | 2025-01-12 | MIT in the repository, no field on PyPI | https://pypi.org/project/lddtest/ |
| insurance-rdd | 0.1.1 | 2026-03-15 | MIT (repository archived) | https://pypi.org/project/insurance-rdd/ |

How the list was made: a search of the PyPI name index for `rdd`, `rdrobust`,
`discontinu`, `honest` and `mccrary`, a GitHub repository search, and the
descriptions of the general causal-inference packages. Names that match but are
something else: `rdtools` (photovoltaics), `rdplot` (rate-distortion curves),
`rdlib`, `rddac`, `rddl*`, `discontinuitypy`, `discontinuum`. The PyPI pages of
linearmodels, pyfixest, moderndid and EconML do not mention RD, and
crabbymetrics exports no RD class.

## 2. Data

| File | Source | Rows | Design |
|---|---|---|---|
| `senate.csv` | `sp.datasets.lee_2008_senate()` | 1,390 (93 without `y`) | sharp |
| `senate_covs.csv` | `rdrobust.rdrobust_RDsenate()`, with class, termshouse, termssenate and state | 1,390 (1,108 complete) | sharp, covariates or clusters |
| `rcp.csv` | `rdhonest.load_rcp()`: x is years since pension eligibility, y is log consumption, d is retired | 30,006 (88 distinct x) | fuzzy |
| `mortgages.csv` | `causaldata.mortgages`: x is quarter of birth minus the cutoff, y is home ownership, d is veteran | 214,144 (84 distinct x) | fuzzy |
| `sim100k.csv` | simulated, seed 20261227, timing only | 100,000 | sharp |

SHA-256 values are in `out/data.txt`. The files are built on your machine and
are not stored in the repository.

## 3. Main result

Local linear, quadratic bias correction, triangular kernel, `mserd`,
nearest-neighbour variance, mass-point adjustment, unless the row says
otherwise. Full tables are in `out/summary.md`.

| Specification | R 4.1.4: conventional (SE) | bias-corrected (robust SE) | robust 95% CI | h, b |
|---|---|---|---|---|
| Senate | 7.41413 (1.45872) | 7.50650 (1.74126) | [4.09370, 10.91931] | 17.7544, 28.0281 |
| Senate, three covariates | 6.84988 (1.40672) | 6.98843 (1.66357) | [3.72790, 10.24896] | 18.0334, 28.9882 |
| Senate, clustered by state | 7.39484 (1.53473) | 7.50496 (1.79594) | [3.98497, 11.02494] | 18.0843, 27.6507 |
| Senate, kink (`deriv=1, p=2`) | 0.70748 (0.53500) | 1.00373 (0.70906) | [-0.38599, 2.39346] | 19.8417, 33.2841 |
| Senate, `vce="hc1"` | 7.41620 (1.46116) | 7.50383 (1.74430) | [4.08507, 10.92259] | 17.7037, 28.1249 |
| Senate, uniform kernel, h = b = 17.75, HC1 | 7.08538 (1.34563) | 7.90204 (1.97255) | [4.03591, 11.76818] | given |
| Retirement, fuzzy | -0.22704 (0.13458) | -0.23907 (0.14162) | [-0.51664, 0.03850] | 4.7173, 14.2327 |
| Retirement, fuzzy, family size | -0.18684 (0.13427) | -0.20661 (0.14344) | [-0.48774, 0.07452] | 4.4907, 12.6767 |
| Mortgages, fuzzy | 1.22164 (1.59484) | 2.24729 (1.78419) | [-1.24965, 5.74423] | 3.5532, 7.3152 |
| Mortgages, fuzzy, h = b = 12 | 0.18631 (0.06997) | 0.30932 (0.10391) | [0.10567, 0.51298] | given |

The mortgages fit with a selected bandwidth is a stress test, not an estimate
to quote. The window holds only a few quarters on each side and the first stage
there is close to zero. StatsPAI and diff-diff warn about the weak first stage.

Largest relative gap over estimates, standard errors and robust interval:

| Specification | rdrobust vs R 4.1.4 | StatsPAI default vs R 4.1.4 | StatsPAI `rdrobust_version="4.0.0"` vs R 4.0.0 | diff-diff vs R 4.0.0 | rdrobust-rust vs R 4.0.0 | StataFlow vs R 4.0.0 |
|---|---|---|---|---|---|---|
| Senate | 2.4e-12 | 2.4e-12 | 1.7e-12 | 1.6e-12 | 1.6e-12 | 1.6e-12 |
| Senate, covariates | 2.4e-12 | 2.4e-12 | 3.1e-12 | 3.1e-12 | 3.2e-12 | 1.2e-05 |
| Senate, clustered | 1.7e-12 | 1.9e-12 | 1.2e-12 | not offered | 1.2e-12 | **1.1e-03** |
| Senate, kink | 4.2e-12 | 4.5e-12 | 1.4e-12 | not offered | 9.3e-12 | not offered |
| Senate, HC1 | 3.7e-12 | 3.7e-12 | 3.5e-12 | not offered | 3.6e-12 | not offered |
| Senate, uniform, given h | 2.5e-12 | 2.5e-12 | 2.5e-12 | not offered | 2.6e-12 | not offered |
| Retirement, fuzzy | 1.4e-10 | 8.0e-11 | 1.0e-10 | 1.3e-10 | 1.3e-09 | needs h |
| Retirement, fuzzy, covariate | 1.1e-11 | 1.1e-10 | 2.1e-10 | 2.2e-10 | 1.3e-09 | needs h |
| Mortgages, fuzzy | 4.8e-10 | 2.2e-10 | 3.8e-11 | 2.3e-11 | 6.9e-10 | needs h |
| Mortgages, fuzzy, given h | 2.4e-12 | 9.7e-12 | 9.7e-12 | 4.2e-12 | 1.1e-10 | 4.8e-12 |

R printed 12 digits, so gaps near 1e-12 are bounded by the printout.

### Where a gap comes from

- **R 4.0.0 against R 4.1.4, about 5e-8 to 1e-7 in h and b.** The rdrobust
  changelog (1 October 2026 entry) says the first pilot bandwidth and the
  `bwcheck` floor are now padded by `1 + sqrt(eps)`.
- **Clustered and HC1, conventional standard error.** The changelog entry of 21
  December 2026 (R 4.1.4, Python 2.1.3, Stata 11.1.3) says that the HC1 and CR1
  corrections now count only observations and clusters with positive weight,
  because a wider bias bandwidth could reduce the conventional standard error.
  1.53473 against 1.53392 (clustered) and 1.46116 against 1.46012 (HC1). The
  robust standard error and interval are unchanged. rdrobust-rust 0.1.1 has
  the older rule. StatsPAI has the corrected one by default since 2.0, and the
  older one with `rdrobust_version="4.0.0"` or `"4.1.1"`. In the HC1 run with
  h = b the two rules agree. The default is also checked against R 4.1.4 in `tests/reference_parity/test_rd_release_414_R_parity.py`.
- **StataFlow.** Clustered (`vce="cluster"`): bandwidth and conventional
  standard error match R 4.0.0, the robust standard error is 1.79393 against
  1.79594. With covariates h is 18.03283 against 18.03336. Its known-issues page
  lists gaps up to 3% for clustered standard errors and 1% for bandwidths.

## 4. Density test, Senate running variable (1,390 rows)

| Package | T | p | h left, right |
|---|---|---|---|
| R rddensity 3.0 | -0.875273 | 0.381425 | 19.8411, 27.1188 |
| rddensity 3.0.1 | -0.875273 | 0.381425 | 19.8411, 27.1188 |
| diff-diff 4.3.0 | -0.875273 | 0.381425 | 19.8411, 27.1188 |
| StatsPAI 2.0.1 | -0.875273 | 0.381425 | 19.8411, 27.1188 |

The first three binomial windows also agree between R, rddensity and StatsPAI
(`out/r_extra.txt`, `out/locrand_power.txt`). lddtest computes a McCrary-type
test, a different statistic: z = -0.865, p = 0.387. lddtest 0.1.2 stops at
import with a `NameError` unless plotly is installed.

## 5. Other approaches on Senate

| Method | Source | Result |
|---|---|---|
| Honest interval, defaults | R RDHonest 1.0.3 | 8.03026, [3.82043, 12.24010], h = 9.84425 |
| | StatsPAI `rd_honest` | 8.03026, [3.82043, 12.24010], h = 9.84425 |
| | rdhonest 0.0.1 | 8.02561, [3.81508, 12.23614], h = 9.86349 |
| Honest interval, M = 0.1, h = 10 | all three | 7.984687533, lower limit 3.889202963 |
| Local randomization, window ±0.75 | R rdlocrand 3.0, rdlocrand 3.0.1, StatsPAI | 9.68950, large-sample p 7.9547e-05 in all three |
| Power against 5 points | R rdpower 3.0, rdpower 2.0.1, StatsPAI | 0.81899, and 657 observations (366 + 291) for 80% power |
| Bayesian linear model, bandwidth 17.75 | CausalPy, PyMC back end | mean 7.06, sd 1.30 (R `lm`: 7.0854, classical SE 1.383) |
| Bayesian linear model, all data | CausalPy, default bandwidth | mean 6.04, sd 0.89 (R `lm`: 6.0440, SE 0.942) |
| Common-slope OLS, h = 17.75 | rdd 0.0.3 | 7.09567 (1.38174), equal to R `lm(y ~ t + x)` |
| Common-slope OLS, own bandwidth 7.55 | rdd 0.0.3 | 7.9586 (1.9898) |

- DoWhy 0.14, `iv.regression_discontinuity`: 12.4503 within 17.75 points and
  7.2090 within 5 points. Both equal cov(y, x) / cov(t, x) in the window
  (`out/dowhy.txt`), an instrumental-variable estimate without a slope in the
  score. It has no bandwidth selector.
- The rdhonest gap is in the selected bandwidth only. At a given bandwidth, and
  with the uniform kernel, it equals R to the digits printed.
- rdhonest 0.0.1, fuzzy design. The default nearest-neighbour variance stopped
  with a `TypeError` on the retirement data (`out/defaults.txt`). With
  `se_method="EHW"` it gives -0.087203 (0.069341), equal to R.
- Permutation p-values differ by the random draws (0.0004, 0.0008 and 0.0002
  with 10,000 permutations).
- CausalPy's PyMC back end did not compile C code with this machine's linker, so
  it ran through PyTensor's numba mode with two chains of 1,000 draws.

### Covariate adjustment by machine learning (1,108 complete rows)

| Method | conventional (SE) | bias-corrected (robust SE) |
|---|---|---|
| `sp.rdrobust`, no covariates | 6.736 (1.474) | 6.815 (1.750) |
| `sp.rdrobust(covs=)`, linear | 6.850 (1.407) | 6.988 (1.664) |
| DoubleML RDFlex, linear learner, mean of 10 splits | 6.886 (1.449) | 7.073 (1.711) |
| StatsPAI `rd_flex`, linear learner, mean of 10 splits | 6.930 (1.566) | 7.124 (1.858) |
| DoubleML RDFlex, random forest, mean of 10 splits | 6.809 (1.457) | 6.959 (1.725) |
| StatsPAI `rd_flex`, random forest, mean of 10 splits | 6.824 (1.657) | 6.945 (1.979) |
| StatsPAI `rd_flex`, default learner, one split | — | 8.016 (2.224) |

RDFlex weights the learner by a kernel around the cutoff (its example page says
so). `sp.rd_flex` fits it on the full sample without the running variable. On
these data that adds noise, and its own `var_reduction` field is negative.
RDFlex is the better tool here.

## 6. Timing

`scripts/time_all.sh` writes `out/timing.txt` and `out/timing.md`. Median of 20
(Senate), 10 (density) or 3 (large files) calls after a first call, imports and
file reading excluded, two threads. Two runs, one package at a time, with no
other job of ours running (load average about 3).

| Task, ms (run 1 / run 2) | rdrobust + numba | rdrobust, no numba | rdrobust-rust | StatsPAI | StatsPAI, no density test | diff-diff | StataFlow | R 4.1.4 |
|---|---|---|---|---|---|---|---|---|
| Senate, sharp | 2.9 / 3.0 | 18 / 18 | 0.68 / 0.69 | 7.4 / 7.5 | 3.5 / 3.5 | 23 / 24 | 38 / 38 | 13 / 13 |
| Density test | 4.2 / 4.4 | 4.1 / 4.1 | — | 3.8 / 3.8 | same function | 1.0 / 1.0 | — | 2 / 2 |
| Simulated, n = 100,000 | 58 / 58 | 886 / 877 | 47 / 47 | 148 / 149 | 101 / 104 | 1,440 / 1,490 | 1,950 / 1,950 | 657 / 667 |
| Mortgages, fuzzy, n = 214,144 | 1,710 / 1,730 | 128,600, one fit (`out/timing_no_numba.txt`) | 2,570 / 2,560 | 149 / 148 | 86 / 86 | 2,580 / 2,650 | needs h | 7,380 / 7,640 |

The first rdrobust call with numba took 171 ms on Senate, because it compiles.

## 7. Feature facts and where they come from (pages read on 2026-12-27)

A feature is "yes" on the page if a documented function or argument exists in
the tested version. Items marked "run" are also in the logs here.

- **rdpackages** (rdrobust, rddensity, rdlocrand, rdpower, rdmulti, rd2d,
  rdhte). https://rdpackages.github.io/ lists all seven for Python, R and Stata.
  Changelog with the three-language audit:
  https://github.com/rdpackages/rdrobust/blob/main/CHANGELOG.md. The `speed`
  extra (numba) is in the PyPI metadata of rdrobust.
- **diff-diff**.
  https://diff-diff.readthedocs.io/en/stable/api/regression_discontinuity.html:
  parity target rdrobust 4.0.0 and rddensity 3.0; "Cluster-robust variance,
  weights, kink estimands, weak-IV-robust fuzzy inference" are listed as not
  implemented. LLM guide: https://diff-diff.readthedocs.io/en/stable/llms.txt
- **rdrobust-rust**. PyPI page: 123 R-derived fixtures, a Stata comparison, no
  missing-value handling, `rdplot` returns numbers and draws nothing,
  `rdrobust_multi_cutoff`, "not an official rdpackages release".
- **StataFlow**.
  https://github.com/ZhenHaoFu810/StataFlow/blob/main/docs/command-support-matrix/rdrobust.md
  and https://github.com/ZhenHaoFu810/StataFlow/blob/main/docs/release/known-issues.md
- **DoubleML**.
  https://docs.doubleml.org/stable/examples/py_double_ml_rdflex.html. Sharp and
  fuzzy. Extra arguments go to rdrobust; `deriv=1` was run. Clustered data stop
  with "Clustered data is not supported for RDFlex yet" (run).
- **rdhonest**. PyPI page: fuzzy, clustering, covariates, discrete scores,
  scatter plot. Clustering and covariates were run. The repository link on PyPI
  returned 404 on this date.
- **CausalPy**.
  https://causalpy.readthedocs.io/en/stable/notebooks/regression-discontinuity-pymc.html;
  class docstrings of `RegressionDiscontinuity` ("sharp regression
  discontinuity"), `RegressionKink` and `checks.McCraryDensityTest`
  (histogram-based). Agent skills: https://github.com/pymc-labs/CausalPy#ai-agent-skills
- **rdd**. PyPI page: Imbens-Kalyanaraman bandwidth, OLS or WLS, sharp only;
  McCrary tests and fuzzy designs are listed as features to come.
- **insurance-rdd**. PyPI page and its dependencies (rdrobust, rddensity,
  rdlocrand, rdmulti). Not run.
- **StatsPAI**. `sp.parity_status("<function>")` and
  https://github.com/brycewang-stanford/StatsPAI/blob/main/docs/parity.md

## 8. Not verified

- Weights, bandwidth selectors other than `mserd`, and asymmetric bandwidths.
- `rdmulti`, `rd2d`, `rdhte`, StatsPAI's counterparts to them, `sp.bayes_rd`
  and RD plots were not compared.
- Stata was not run.
- Coverage of the intervals. This comparison is about agreement with the
  reference on given data, not about which method has better properties.
