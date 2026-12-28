# Python packages for IV / 2SLS: an executed comparison

Run on 2026-12-27. The StatsPAI scripts ran again on 2026-12-29 with 1.67.0 from PyPI.
Two errors of 1.65.0 that this comparison found are gone (section 5, items 4 and 5); no other result moved.
The timings are those of 2026-12-27. Every number below comes from the scripts in this folder
(`setup.sh`, `run_all.sh`, `scripts/`). Raw outputs are in `out/`.
Timings are separate (`scripts/time_all.sh`) and were taken with no other job of ours running.

## 1. Environment

| Item | Value |
|---|---|
| Machine | Apple M3, 8 cores, macOS 26.6.2, limited to 2 threads |
| Python | 3.12 (uv venv); numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, polars 2.2.0 |
| R reference | R 4.5.2; ivreg 0.6.7, AER 1.2.16, sandwich 3.1.1, fixest 0.14.0, ivmodel 1.9.1, ivDiag 1.0.9 (private library) |
| Second ivmodels run | numpy 2.3.5, scipy 1.16.3 (see section 5) |
| Stata | not run here; the few Stata 18 numbers quoted are results already committed in `tests/reference_parity/_fixtures/` |

CRAN had ivreg 0.6-8, AER 1.2-17 and fixest 0.14.2 on the run date. The older installed versions were used.

### Versions, licences, activity (PyPI, GitHub API and pypistats.org, fetched 2026-12-27)

| Package | Version | Upload date | Licence | Repository | Stars | Open issues + PRs | Last push | Downloads last month |
|---|---|---|---|---|---|---|---|---|
| linearmodels | 7.1 | 2026-10-16 | NCSA | bashtage/linearmodels | 1,100 | 46 | 2026-12-23 | 509,329 |
| pyfixest | 0.70.1 | 2026-12-03 | MIT | py-econometrics/pyfixest | 376 | 300 | 2026-12-26 | 142,545 |
| statsmodels | 0.15.0 | 2026-08-27 | BSD-3-Clause | statsmodels/statsmodels | 11,841 | 2,486 | 2026-12-26 | 40,755,158 |
| ivmodels | 0.10.0 | 2026-03-19 | BSD-3-Clause | mlondschien/ivmodels | 10 | 0 | 2026-07-06 | 487 |
| hdfe-stream | 0.13.4 | 2026-11-27 | MIT | leetucker/hdfe-stream | 5 | 0 | 2026-11-27 | 1,040 |
| spreg | 1.9.2 | 2026-11-09 | BSD-3-Clause | pysal/spreg | 91 | 25 | 2026-11-11 | 66,597 |
| crabbymetrics | 0.9.1 | 2026-09-27 | none stated | apoorvalal/crabbymetrics | 7 | 1 | 2026-11-26 | 1,227 |
| StatsPAI | 1.67.0 | 2026-12-28 | MIT | brycewang-stanford/StatsPAI | 400 | 0 | 2026-12-27 | 6,752 |

Downloads cover the whole package, not its IV functions. crabbymetrics publishes no licence on PyPI
and the GitHub API reports none, so it is run here but left out of the page tables.

Also looked at and left out: `econtools` (2SLS and LIML, last release 2020-03-11), `duckreg`
(its PyPI page mentions no IV). No PyPI project exists under `ivreg`, `ivreg2`, `weakiv`, `ivmodel`,
`ivdiag` or `manyiv`.

## 2. Data and specifications

| Case | Data | Model |
|---|---|---|
| `just` | `sp.datasets.card_1995()`, 3,010 men | `lwage` on `educ`, instrument `nearc4`; controls exper, expersq, black, south, smsa |
| `over` | same | instruments `nearc2` and `nearc4` |
| `adh_w` | `sp.datasets.china_shock()`, 722 commuting zones x 2 periods, 48 states | `d_sh_empl_mfg` on `d_tradeusch_pw`, instrument `d_tradeotch_pw_lag`; control `l_shind_manuf_cbp`; census-division and period fixed effects; weights `timepwt48`; clustered by state |
| `adh_u` | same | the same without weights |

SHA-256 of the exported CSV files are in `out/data_sha256.txt`. Both files are real data, not simulations.

## 3. Results

`out/summary.md` holds the full table. `se_iid` is the classical error with the n - k divisor,
`se_hc1` the HC1 error, `se_cl` the cluster error with the G/(G-1) x (n-1)/(n-k) factor.

| Case, quantity | R | StatsPAI | linearmodels | pyfixest | hdfe-stream | ivmodels | statsmodels | spreg |
|---|---|---|---|---|---|---|---|---|
| over, 2SLS b | 0.160849 | 0.160849 | 0.160849 | 0.160849 | 0.160849 | 0.160849 | 0.160849 | 0.160849 |
| over, classical SE | 0.0486291 | same | same | same | same | same (from its Wald test) | same | same |
| over, HC1 SE | 0.0485705 | same | same | same | same | not offered | raises | same |
| over, LIML b (SE) | 0.174638 (0.0538256) | same | same | not offered | not offered | same | not offered | not offered |
| over, first-stage F, classical | 9.45269 | same | same | same | same | same | not offered | not offered |
| over, first-stage F, HC1 | 9.71677 | same | same | same | same | not offered | not offered | not offered |
| over, effective F, HC1 | 9.64277 | 9.64277 | not offered | **15.4855** | 9.64277 | not offered | not offered | not offered |
| over, Sargan | 2.65081 | same | same | not offered | same | 2.64610 (another form) | not offered for 2SLS | not offered |
| over, Hansen J | 2.65321 (Stata) | same | same | not offered | same | not offered | not offered for 2SLS | not offered |
| over, Wu-Hausman F | 3.86850 | same | same | not offered | 3.87382 (C statistic) | not offered | 3.87382 (Durbin chi2) | same |
| over, AR 95% set, classical F | [0.08634, 0.31656] | same | not offered | not offered | [0.08662, 0.31585] | same with `critical_values="f"` | not offered | not offered |
| adh_w, b | -0.537642 | same | same | same | same | not run | no weights | not run |
| adh_w, cluster SE | 0.0922196 | same | same | same | same | not run | not run | not run |
| adh_u, cluster SE | 0.118107 | same | same | same | same | not run | **0.339094** | not run |

"Same" means a relative gap to R below 1e-6. The largest such gap for any package is 1.3e-9.
crabbymetrics matches the coefficient, the classical and the HC1 error on both Card cases.

Reference for each row: `ivreg::ivreg` and `AER::ivreg` (coefficient, classical SE, Sargan, Wu-Hausman,
classical F), `sandwich` (HC0, HC1), `fixest::feols` (robust F, fixed effects, cluster SE; the dummy-variable
`ivreg` with `vcovCL(type = "HC1")` gives the same cluster SE), `ivmodel` (LIML, AR, CLR), `ivDiag` 1.0.9 (effective F).
Stata 18 results on the same Card file, committed earlier: `weakivtest` effective F 9.64277214, `ivreg2` Kleibergen-Paap
F 9.71677075 (`gaps_econ_Stata.csv`), Hansen J 2.65321124 (`iv_gmm_Stata.json`).

### CLR and K sets, over-identified Card model, classical errors

| Package | CLR 95% | K / LM 95% |
|---|---|---|
| R ivmodel 1.9.1 | [0.0789044, 0.3368162] | not offered |
| StatsPAI 1.67.0, default call | [0.0789042, 0.3368167] | [-0.5214, -0.1771] U [0.0742, 0.3508] |
| StatsPAI 1.65.0, default call | same | [-0.3249, 0.3508] printed, **wrong**, see section 5 |
| StatsPAI 1.67.0, `test_vcov="classic"` | [0.0790, 0.3364] | [-0.5225, -0.1768] U [0.0742, 0.3507] |
| ivmodels 0.10.0 on numpy 2.3.5 | [0.0789045, 0.3368167] | [-0.5214, -0.1771] U [0.0742, 0.3508] |
| ivmodels 0.10.0 on numpy 2.5.5 | raises | same as above |

### Machine-learning IV (scope note, not a like-for-like row)

With OLS nuisance learners and five folds repeated 20 times on the just-identified Card model
(`out/dml_scope.txt`), DoubleML 0.11.5 `DoubleMLPLIV` gives 0.1318 (0.0484) and EconML 0.17.1 `OrthoIV`
gives 0.1321 (0.0485). 2SLS with HC1 errors gives 0.1323 (0.0486).

## 4. Defaults

| Package | Default standard error (Card, over) | Default first-stage F |
|---|---|---|
| StatsPAI `sp.ivreg` | classical, n - k: 0.04863 | follows the chosen covariance; the classical F is printed too |
| linearmodels `IV2SLS.fit()` | robust, no small-sample factor (HC0): 0.04851 | with robust errors a chi2 statistic, not divided by the number of instruments (19.49 here) |
| pyfixest `feols` | iid, n - k: 0.04863 | follows the chosen covariance |
| hdfe-stream `feols_stream` | iid, n - k: 0.04863 | follows the chosen covariance |
| statsmodels `IV2SLS` | classical, n - k: 0.04863 | none |
| ivmodels `KClass` | none on the estimator; tests and intervals come from `.summary()`, Wald by default | Cragg-Donald statistic, not divided by the number of instruments (18.91) |
| spreg `TSLS` | classical, divisor n: 0.04857 | none |
| crabbymetrics `TwoSLS` | HC1: 0.04857 | none |

## 5. Disagreements and failures

1. **pyfixest 0.70.1, effective F with controls and two or more instruments.** 15.4855 against 9.64277 from
   StatsPAI, hdfe-stream, ivDiag 1.0.9 and Stata `weakivtest`. Partialling the controls out by hand first and calling
   pyfixest on the residuals gives 9.6588, which differs from 9.6428 only by the degrees-of-freedom factor
   3002/3007. The same statistic computed from its definition in `run_pyfixest.py` is 9.64277. With one instrument
   the problem cancels, which is why the fixed-effects case here is right. An over-identified fixed-effects model was not tested. Known upstream and open:
   https://github.com/py-econometrics/pyfixest/issues/1963 (opened by the maintainer 2026-10-23, label "bug").
   ivDiag 1.0.6 had the same behaviour (15.4855, `out/r_ivdiag_old.txt`); ivDiag 1.0.9 (CRAN, 2026-11-12) returns 9.64277.
2. **statsmodels 0.15.0, sandbox `IV2SLS`, clustered errors.** `get_robustcov_results("cluster")` runs without a
   warning and returns 0.3391. R, StatsPAI, linearmodels, pyfixest and hdfe-stream give 0.1181. The number equals a
   sandwich whose scores use the raw endogenous regressor instead of its first-stage projection
   (`run_statsmodels.py` rebuilds both). HC0 and HC1 raise `AttributeError: 'IV2SLS' object has no attribute 'pinv_wexog'`.
3. **ivmodels 0.10.0 under numpy 2.5.5.** `inverse_conditional_likelihood_ratio_test` raises `UFuncTypeError`
   (complex to float cast) in the over-identified model, and intervals print as complex numbers with zero imaginary
   part. With numpy 2.3.5 everything runs. numpy 2.4.6 also worked in a separate check.
4. **StatsPAI 1.65.0, `sp.weakrobust` K set, default call.** The default single-regressor path inverts K on a fixed grid. Here it reports
   one interval [-0.3249, 0.3508] and flags it unbounded. The true set is two bounded pieces (table above). The printed
   interval contains 0 while the K test of 0 in the same output has p = 0.0025. `test_vcov="classic"` or `"robust"`
   gives the correct pieces. AR and CLR are not affected. Fixed in 1.66.0:
   1.67.0 returns both pieces in `k_set`, equal to ivmodels to the digits shown.
5. **StatsPAI 1.65.0, first-stage F with `absorb=`.** In the fixed-effects case the row "First-stage F" is 48.7288
   (17.2214 unweighted). The rows "KP rk Wald F" and "Olea-Pflueger effective F" are 48.3909 (17.1020), which is what
   fixest, pyfixest, linearmodels and hdfe-stream report, and what StatsPAI itself reports when the fixed effects enter
   as dummies. The "First-stage F" and Hausman rows do not charge the absorbed fixed effects as degrees of freedom:
   the classical F is 596.678 against 592.540, a ratio of exactly 1442/1432, and the Hausman F is 73.358 against 72.849.
   Fixed in 1.66.0: with 1.67.0 the rows read 48.3909, 17.1020, 592.540 and 72.849.
6. **AR intervals differ in the third decimal by convention.** Classical F with n - k (R ivmodel, StatsPAI,
   ivmodels with `critical_values="f"`): [0.0863, 0.3166]. Chi-squared critical values (ivmodels default):
   [0.0864, 0.3164]. hdfe-stream: [0.0866, 0.3159]. Robust versions: StatsPAI [0.0850, 0.3136], ivDiag [0.0851, 0.3133],
   hdfe-stream [0.0852, 0.3129].
7. **fixest 0.14.0** does not compute its `kpr` statistic for the over-identified robust fit (it warns), so that row
   uses `ivwald`. This is a gap in the installed version, not checked on 0.14.2.

## 6. Feature facts

Call-level answers were tested, not read off a list: `scripts/probe_features.py`, log in `out/features.txt`.
The rest comes from the sources in section 8, read 2026-12-27. "No" means it was not found in the tested version.

| Feature | StatsPAI | linearmodels | pyfixest | hdfe-stream | ivmodels | statsmodels | spreg |
|---|---|---|---|---|---|---|---|
| LIML, Fuller | yes | yes | no | no | yes | no | no |
| GMM for linear IV | two-step, iterated; CUE only through a user-written moment function in `sp.gmm` | two-step, iterated, CUE | no | no | no | `IVGMM` | spatial models only |
| Jackknife IV | yes | yes | no | no | no | no | no |
| Absorbed fixed effects | yes | no (dummies) | yes | yes | no | no | no |
| Several endogenous regressors | yes | yes | no | no | yes | yes | yes |
| Cluster SE, one- and two-way | yes | yes | yes | yes | no | one-way result is wrong (section 5) | no |
| HC3, CR2, CR3, wild cluster bootstrap for IV | yes | no | no | no | no | no | no |
| HAC for IV | yes | yes | yes | no | no | no | spatial HAC |
| Effective F | yes | no | yes, but see section 5 | yes | no | no | no |
| Kleibergen-Paap rank statistic | yes | yes | no | yes | no | no | no |
| Weak-IV-robust AR interval | classical, HC1, clustered | no | no | classical, robust, clustered | classical | no | no |
| CLR interval | yes | no | no | no | yes | no | no |
| Over-identification test | yes | yes | no | yes | yes | GMM class only | no |
| Endogeneity test | yes | yes | no | yes | no | yes | yes |
| Data larger than memory | no | no | no | yes | no | no | no |

linearmodels has an `anderson_rubin` property. It is the over-identification test for LIML, not a weak-IV interval.
In StatsPAI the stand-alone functions `sp.effective_f_test`, `sp.anderson_rubin_test`, `sp.anderson_rubin_ci`,
`sp.weakrobust` and `sp.iv_diag` take no weights in 1.67.0. The weighted statistics are printed by `sp.ivreg` itself.

### Evidence of agreement with R or Stata, and agent support

| Package | Evidence | Agent support |
|---|---|---|
| StatsPAI | frozen R and Stata results for `ivreg`, `liml`, `effective_f_test`, `anderson_rubin_ci` [sp-parity] | MCP server, function schemas, `llms.txt` |
| linearmodels | tests hold Stata numbers for Sargan, Basmann, Durbin, Wu-Hausman (1e-4) and R scripts for the C statistic, centred J and JIVE [lm-test] | none found (`llms.txt` 404) |
| pyfixest | tests call R `fixest` and `ivDiag` through rpy2 [pf-test] | `llms.txt`; agent skill shipped in the wheel |
| hdfe-stream | tests compare with pyfixest and with dense formulas that follow ivreg2 [hs-test] | none found (`llms.txt` 404) |
| ivmodels | tests compare with linearmodels (1e-5) and by simulation [iv-test] | none found (`llms.txt` 404) |
| statsmodels | GMM tests against `ivreg2` results [sm-test] | agent skill in the repository, not in the wheel; `llms.txt` 404 |
| spreg | tests against stored numbers [sr-test] | none found (`llms.txt` 404) |

## 7. Timing

`out/timing.txt`, 2 threads, one package at a time with no other job of ours running (load average about 3). Median, in milliseconds, imports and
data loading excluded. `card`: 3,010 rows, HC1. `big`: 500,000 simulated rows, five controls, two instruments, HC1.
`bigfe`: the same with two absorbed fixed effects (10,000 and 50 levels), clustered.

| Package | card | big | bigfe |
|---|---|---|---|
| ivmodels (coefficient only) | 1.1 | 51 | not offered |
| statsmodels (classical SE only) | 1.1 | 95 | not offered |
| crabbymetrics | 1.2 | 236 | not run |
| spreg | 3.4 | not run | not offered |
| StatsPAI, diagnostics off / `sp.feols` | 3.9 | 131 | 160 |
| StatsPAI `sp.ivreg`, all diagnostics | 5.3 | 171 | 394 |
| linearmodels | 5.7 | 387 | not offered |
| pyfixest | 6.9 (first call 842) | 90 | 391 |
| hdfe-stream, all diagnostics | 138 (first call 1,005) | 539 | 738 |
| R fixest, for scale | 6.6 | 186 | 198 |

The calls do not do the same work. StatsPAI's and hdfe-stream's default fits also compute the weak-instrument statistics.
hdfe-stream is built for files that do not fit in memory, which this test does not exercise.

## 8. Sources (read 2026-12-27)

- linearmodels: https://pypi.org/project/linearmodels/7.1/, https://bashtage.github.io/linearmodels/iv/introduction.html, https://bashtage.github.io/linearmodels/iv/reference.html, https://bashtage.github.io/linearmodels/iv/iv/linearmodels.iv.results.FirstStageResults.html, https://bashtage.github.io/linearmodels/changes.html
- [lm-test]: https://github.com/bashtage/linearmodels/blob/main/linearmodels/tests/iv/test_postestimation.py and https://github.com/bashtage/linearmodels/tree/main/linearmodels/tests/iv/results
- pyfixest: https://pypi.org/project/pyfixest/0.70.1/, https://pyfixest.org/tutorials/instrumental-variables.html, https://pyfixest.org/reference-guide/model-support.html, https://pyfixest.org/llms.txt
- [pf-test]: https://github.com/py-econometrics/pyfixest/blob/master/tests/test_iv.py
- hdfe-stream: https://pypi.org/project/hdfe-stream/0.13.4/, https://leetucker.github.io/hdfe-stream/examples/weights_and_iv.html
- [hs-test]: https://github.com/leetucker/hdfe-stream/blob/main/tests/test_ivtests.py and https://github.com/leetucker/hdfe-stream/blob/main/tests/test_iv_weights.py
- ivmodels: https://pypi.org/project/ivmodels/0.10.0/, https://ivmodels.readthedocs.io/en/latest/
- [iv-test]: https://github.com/mlondschien/ivmodels/blob/main/tests/models/test_compare_to_linearmodels.py
- statsmodels: https://pypi.org/project/statsmodels/0.15.0/, https://www.statsmodels.org/stable/generated/statsmodels.sandbox.regression.gmm.IV2SLS.html, https://www.statsmodels.org/stable/gmm.html
- [sm-test]: https://github.com/statsmodels/statsmodels/blob/main/statsmodels/sandbox/regression/tests/test_gmm.py
- spreg: https://pypi.org/project/spreg/1.9.2/, https://pysal.org/spreg/generated/spreg.TSLS.html
- [sr-test]: https://github.com/pysal/spreg/blob/main/spreg/tests/test_twosls.py
- crabbymetrics: https://pypi.org/project/crabbymetrics/0.9.1/, https://github.com/apoorvalal/crabbymetrics
- DoubleML: https://docs.doubleml.org/stable/guide/models.html; EconML: https://pypi.org/project/econml/0.17.1/
- [sp-parity]: https://brycewang-stanford.github.io/StatsPAI/parity/; StatsPAI IV guide: https://brycewang-stanford.github.io/StatsPAI/guides/choosing_iv_estimator/

## 9. Files

- `setup.sh`: environment, private R library and data export, all under `$IVCMP`.
- `run_all.sh`: runs every comparison script, then `scripts/collect.py`.
- `scripts/common.py`: shared data loading and output helpers, `exec`-ed by each runner (`python -I` drops the script folder from `sys.path`).
- `scripts/run_<package>.py`, `scripts/run_r.R`, `scripts/run_r_ivdiag_old.R`, `scripts/run_dml_scope.py`, `scripts/probe_features.py`.
- `scripts/time_all.sh`, `time_data.py`, `time_one.py`, `time_r.R`: timings only. Run them alone.
