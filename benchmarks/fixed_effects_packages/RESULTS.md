# Python packages for fixed-effects regression: an executed comparison

Run on 2026-12-27. The StatsPAI scripts ran again on 2026-12-29 with 1.67.0 from PyPI.
Coefficients did not change, and the Poisson standard errors moved closer to fixest (largest gap 1.6e-08, was 5.8e-08).
The timings are those of 2026-12-27. Every number below comes from the scripts in this folder
(`setup.sh`, `run_all.sh`, `scripts/`). Raw outputs are in `out/`.
The author of this comparison maintains StatsPAI.

## 1. Environment

| Item | Value |
|---|---|
| Machine | Apple M3, 8 cores, 24 GB, macOS 26.6.2 |
| Python | 3.12.11 (uv venv), every script run with `python -I` |
| Shared dependencies | numpy 2.5.5, pandas 3.1.2, polars 2.2.0, scipy 1.18.1, within-py 0.4.0 (pyfixest 0.70.1 requires `<0.5`) |
| R reference | R 4.5.2, fixest 0.14.0 (installed version, not upgraded). The reference run uses `fixef.tol = 1e-11`; Poisson also `glm.tol = 1e-12` |
| Threads | 2 for every package |
| Stata | not run for this comparison. The two `reghdfe` numbers in section 3 come from results already in this repository |

### Versions and licences (PyPI metadata, fetched 2026-12-27, `out/pypi.txt`)

| Package | Version tested | Latest upload | First release | Licence | Note |
|---|---|---|---|---|---|
| statspai | 1.67.0 | 2026-12-28 | 2025-07-26 | MIT | with statspai-hdfe 0.9.1 (Rust kernels) and pyfixest installed |
| pyfixest | 0.70.1 | 2026-12-03 | 2023-04-27 | MIT | needs Python >= 3.11 |
| fereg | 0.5.1 | 2026-11-23 | 2026-10-14 | MIT | the GitHub project is now `leoliu0/fixreg`; PyPI has no `fixreg` |
| hdfe-stream | 0.13.4 | 2026-11-27 | 2026-10-01 | MIT | reads Parquet and polars |
| fasthdfe | 0.2.2 | 2026-12-21 | 2026-07-28 | GPL-3.0-or-later | copyleft. Used as a black box; its source was not opened |
| linearmodels | 7.1 | 2026-10-16 | 2017-03-17 | NCSA | `PanelOLS` and `AbsorbingLS` |
| statsmodels | 0.15.0 | 2026-08-30 | 2012-06-19 | BSD-3-Clause | dummy variables |

Looked at and left out of the tables:

- **pyreghdfe** 0.3.0 and **reghdfe** 0.1.1 (PyPI) are by the author of StatsPAI.
  pyreghdfe is marked deprecated on PyPI, its GitHub repository is archived, and
  it points to StatsPAI.
- **pyhdfe** 0.2.1 absorbs fixed effects but does not run regressions.
  `AbsorbingLS` uses it.
- **duckreg** 0.4.3 runs compressed regressions inside a database. Its README says
  formula-level fixed effects are not part of `DuckRegression`; it offers Mundlak and
  double-demeaning estimators, with bootstrap clustered standard errors.
- **xhdfe** 2.43.0 (MIT, one C++ core for Stata, Python and R, optional CUDA) is not on
  PyPI and builds from source, with a compiler that has OpenMP. Not tested.
- **FixedEffectModel** 0.0.5 (2022-02), **regpyhdfe** 0.0.10 (2021-02), **econtools**
  0.3.2 (2020-03), **hdfe** 0.0.4 (2020-03): no release for more than four years.

## 2. Data

| Data | Source | Shape |
|---|---|---|
| castle | `sp.load_dataset("castle_doctrine")`, real | 550 rows, 50 states x 11 years |
| jobs | `scripts/make_data.py`, seed 20261227 | 7,184 rows, 1,000 workers, 100 firms, 8 years, 10 industries |
| jobs_single | the same plus 120 workers seen once | 7,304 rows |
| big | `scripts/make_big.py`, seed 20261227 | 1,000,000 rows, 50,000 firms x 20 years, balanced |
| akm | same script | 1,000,000 rows, 200,000 workers, 20,000 firms, 8 years, 5% of workers move each year to any firm |
| akmhard | same script | as akm, but a mover reaches only the 20 nearest firms on a ring. Built to be hard for alternating projections |

## 3. Same specification

21 specifications (`scripts/cases.py`): one-, two- and three-way effects, `region^year`,
weights, iid, HC1, one- and two-way clustering, IV, Poisson, and a sample with singletons.
All packages at their default tolerances and small-sample rules. Full table: `out/summary.md`.

**Coefficients.** Every package gives R's coefficient in every specification it can run.
The largest relative gap is 1.8e-13.

**Standard errors.** Coefficient (SE), default small-sample rule of each package:

| Run | castle, state + year, cluster state | same, `popwt` weights | castle, state + region^year, iid | jobs, 3 effects, cluster worker and firm | jobs, IV, cluster firm | jobs, Poisson, cluster firm |
|---|---|---|---|---|---|---|
| R fixest 0.14.0 | 0.0694 (0.0559) | 0.0755 (0.0332) | 0.0577 (0.0388) | 0.9606 (0.0189) | 0.5817 (0.0203) | 0.2682 (0.0128) |
| Stata reghdfe [a] | 0.0694 (0.0559) | 0.0755 (0.0332) | | | | |
| StatsPAI `sp.feols` / `sp.fepois` | 0.0694 (0.0559) | 0.0755 (0.0332) | 0.0577 (0.0388) [b] | 0.9606 (0.0189) | 0.5817 (0.0203) | 0.2682 (0.0128) |
| StatsPAI `sp.hdfe_ols` | 0.0694 (0.0559) | 0.0755 (0.0332) | 0.0577 (**0.0387**) | 0.9606 (0.0189) | 0.5817 (0.0203) | least squares only |
| pyfixest | 0.0694 (0.0559) | 0.0755 (0.0332) | 0.0577 (0.0388) | 0.9606 (0.0189) | 0.5817 (0.0203) | 0.2682 (0.0128) |
| fereg | 0.0694 (0.0559) | 0.0755 (0.0332) | 0.0577 (0.0388) | 0.9606 (0.0189) | 0.5817 (0.0203) | 0.2682 (0.0128) |
| hdfe-stream | 0.0694 (0.0559) | 0.0755 (0.0332) | 0.0577 (**0.0387**) | 0.9606 (0.0189) | 0.5817 (0.0203) | 0.2682 (0.0128) |
| fasthdfe | 0.0694 (0.0559) | no weights | 0.0577 (**0.0389**) | 0.9606 (0.0189) | no IV | 0.2682 (**0.0119**) |
| linearmodels `PanelOLS` | 0.0694 (**0.0581**) | 0.0755 (**0.0345**) | 0.0577 (0.0388) | at most 2 effects | no IV | no Poisson |
| linearmodels `AbsorbingLS` | 0.0694 (**0.0547**) | 0.0755 (**0.0325**) | 0.0577 (**0.0354**) | 0.9606 (**0.0188**) | no IV | no Poisson |
| statsmodels, dummies | 0.0694 (**0.0586**) | 0.0755 (**0.0348**) | 0.0577 (**0.0387**) | 0.9606 (**0.0205**) | not in the public API | 0.2682 (0.0128) |

[a] Stata 18, `docs/guides/mixtape_castle_replication.md`: 0.069398 (0.055860) and 0.075533 (0.033194).
[b] `sp.feols` hands `region^year` to pyfixest. See section 6.

Largest relative gap from fixest over the 21 specifications:

| Run | Cases | Coefficient | SE | Where the SE gap exceeds 1e-6 |
|---|---|---|---|---|
| R fixest at its own default tolerance | 21 | 9.8e-14 | 2.4e-07 | none |
| StatsPAI `sp.feols` / `sp.fepois` | 21 | 7.4e-15 | 1.6e-08 | none |
| fereg | 21 | 4.4e-14 | 2.4e-07 | none |
| pyfixest | 21 | 6.0e-14 | 2.2e-06 | 3 Poisson cases. 1.5e-08 with tighter tolerances |
| hdfe-stream, `fe_dof="pyfixest"` | 21 | 6.0e-14 | 2.2e-06 | 3 Poisson cases |
| hdfe-stream, default | 21 | 6.0e-14 | 3.3e-03 | plus `region^year` (redundant levels) |
| StatsPAI `sp.hdfe_ols` | 17 | 6.2e-15 | 3.3e-03 | `region^year` with iid errors (redundant levels) |
| fasthdfe | 17 | 5.1e-15 | 7.3e-02 | small-sample factors, 11 cases |
| PanelOLS | 10 | 2.4e-15 | 8.6e-02 | clustered cases |
| AbsorbingLS | 15 | 5.2e-15 | 8.9e-02 | all (no small-sample factor by default) |
| statsmodels | 19 | 1.8e-13 | 8.7e-02 | clustered, Poisson and `region^year` cases |

2.2e-06 in relative terms is the sixth digit of a standard error. It does not matter in a paper.
The rows with 1e-3 and above are different rules, explained next.

## 4. Why standard errors differ

None of these is a numerical error. Checked in `out/defaults.txt`, `out/fixest_ssc.txt`.

1. **Effects nested in the clusters.** State effects are nested in state clusters. fixest,
   StatsPAI, pyfixest, fereg, hdfe-stream and fasthdfe leave them out of the degrees of freedom.
   statsmodels counts every dummy, as `areg` does: 0.0586 against 0.0559. The switch is
   `K.fixef = "full"` in fixest, `k_fixef="full"` in pyfixest and fereg, `ssc=sp.ssc("areg")`
   in StatsPAI. All four then give 0.05859153, the statsmodels number.
2. **PanelOLS** leaves effects out only if all of them are nested. With state and year effects it
   counts both, and it applies no G/(G-1) factor unless `group_debias=True`: 0.0581, or 0.0586 with it.
3. **AbsorbingLS** applies no small-sample factor by default (`debiased=False`). With
   `debiased=True` it counts all effects and gives the statsmodels number.
4. **Redundant levels.** In `state + region^year` each state sits in one region, so 4 of the
   94 effects are redundant and not 1. fixest, pyfixest, fereg and `sp.feols` subtract 1 by
   default (iid SE 0.03882904). `sp.hdfe_ols`, hdfe-stream and dummy variables use the true rank
   (0.03870194), and so does fixest with `ssc(K.exact = TRUE)`. With clustering by state the state
   effects drop out of the count. fixest, StatsPAI, pyfixest, fereg and fasthdfe then count 43 of the 44
   region-year effects (0.0659). hdfe-stream still counts 40 (0.0657).
5. **fasthdfe** documents `df_model` as the "theoretical upper bound" and subtracts nothing (0.0389).
6. **Poisson.** fixest applies the (n-1)/(n-K) factor. `ppmlhdfe` in fasthdfe and
   `sp.ppmlhdfe` do not. On castle: 0.03958711 against 0.03918851. fixest with
   `ssc(K.adj = FALSE)` gives 0.03918851 too.
7. **Singletons.** fixest, StatsPAI, pyfixest, fereg, hdfe-stream and fasthdfe drop the 120
   singletons and report N = 7,184. linearmodels and statsmodels keep them, N = 7,304
   (`PanelOLS(..., singletons=False)` drops them). The coefficient is the same either way, and so is
   the iid SE once effects are counted.
8. **p-values.** With 50 clusters fixest-style packages use t(49), p = 0.2200. `PanelOLS` and
   `AbsorbingLS` use residual degrees of freedom, statsmodels the normal unless `use_t=True`.

A plain call without options reports iid standard errors in fixest 0.14, `sp.feols`, pyfixest,
fereg, hdfe-stream, `PanelOLS` and statsmodels, robust ones in `AbsorbingLS`, and none in fasthdfe.

## 5. Features, by running them

`out/features.txt` holds the result of each call. "yes" means it ran in this installation.

| Feature | StatsPAI | pyfixest | fereg | hdfe-stream | fasthdfe | linearmodels | statsmodels |
|---|---|---|---|---|---|---|---|
| Any number of effects | yes | yes | yes | yes | yes | `AbsorbingLS` (`PanelOLS`: 2) | dummies |
| Interacted effects | `sp.hdfe_ols`; `sp.feols` through pyfixest | yes (`f1:f2`) | yes | yes | yes (`a#b`) | build the column | build the column |
| Varying slopes | yes | yes | yes | yes, one dimension [hs] | — | `AbsorbingLS` | by hand |
| Weights | yes | yes | yes | yes | — | yes | yes |
| IV with effects | yes | yes | yes | yes | — | — | — |
| Poisson with effects | yes | yes | yes | yes | yes | — | dummies |
| Logit / probit with effects | both | both | logit | both | — | — | dummies |
| `csw0()`, several outcomes | yes | yes | yes | yes | — | — | — |
| `split=` | through pyfixest | yes | yes | — | — | — | — |
| CRV3 | through pyfixest; `vce="CR3"` natively | yes | yes | nested effects only | — | — | — |
| CR2 | yes | — | — | — | — | — | — |
| HC3 with effects | — | — | yes | — | — | — | dummies |
| Driscoll-Kraay | yes | yes | yes | — | — | `PanelOLS` | — |
| Conley | yes | — | yes | — | — | — | — |
| Wild cluster bootstrap | yes | needs `wildboottest` | yes | nested effects only | — | — | — |
| Regression table | `sp.regtable` | `etable` | `etable` | `etable` | text summary | `compare` | `summary_col` |
| Fixed-effect values | yes | yes | yes | yes, on disk [hs] | yes | yes | coefficients |
| Out of core / GPU | GPU: `sp.fast.feols_jax`, not tested here | GPU via PyTorch, experimental [pf-dem] | — | out of core; GPU experimental [hs] | — | — | — |

pyfixest also documents randomization inference, causal cluster variance, anytime-valid
inference, quantile regression and a Gelbach decomposition [pf]. StatsPAI has `sp.ri_test`,
`sp.qreg` and `sp.gelbach`; we did not compare them here. fereg and StatsPAI's `sp.feglm(bias_correction=True)`
correct fixed-effects logit for incidental-parameter bias.

## 6. What StatsPAI delegates

`sp.feols` runs on StatsPAI's own engine for `y ~ x | fe1 + fe2 + ...` and the IV form. In the tested
version it passes `f1^f2` effects, `split=`, `{"CRV3": ...}` and Poisson offsets to pyfixest, which is
an optional dependency (`pip install "statspai[fixest]"`). Without pyfixest those calls stop with
`MissingDependencyError`. `sp.hdfe_ols` accepts `f1^f2` without pyfixest.
19 of the 21 cases above ran on the native engine and 2 (`region^year`) on pyfixest; `out/run_statspai.txt`
prints the engine of each.

## 7. Timing

`scripts/time_all.sh`, raw output `out/timing.txt`. One package at a time, with no
other job of ours running (load average 2 to 3). Seconds, median of 3 calls after a warm-up on
small data (1 call for the last column). Clustered by firm (state for castle). Data in memory, except
hdfe-stream, which reads Parquet from disk by design. `PanelOLS` covers two effects only.
A first run beside other jobs gave times up to twice as long, so repeat it on an idle machine.

| Seconds | castle, 550 rows, 2 effects | jobs, 7,184 rows, 3 effects | big, 1M rows, 2 effects | big, Poisson | akm, 1M rows, 3 effects | akmhard, 1M rows, 3 effects |
|---|---|---|---|---|---|---|
| R fixest | 0.0050 | 0.0080 | 0.15 | 0.53 | 2.21 | 23 |
| StatsPAI 1.65.0 (own engine) | 0.0034 | 0.0061 | 0.11 | 0.37 | 2.74 | 22 |
| StatsPAI, commit 494613179 (released as 1.66.0) | 0.0034 | 0.0059 | 0.10 | 0.37 | 0.44 | 1.19 |
| StatsPAI, `backend="pyfixest"` | 0.0094 | 0.0153 | 0.17 | 1.58 | 0.69 | 0.79 |
| pyfixest | 0.0060 | 0.0101 | 0.11 | 0.90 | 0.65 | 0.76 |
| pyfixest, `MapDemeaner` | 0.0059 | 0.0100 | 0.12 | 0.54 | 19 | no convergence |
| fereg | 0.0009 | 0.0018 | 0.0262 | 0.13 | 0.13 | 0.12 |
| hdfe-stream | 0.0247 | 0.0346 | 0.56 | 1.40 | 0.78 | 2.51 |
| fasthdfe | 0.0047 | 0.0129 | 0.27 | 1.41 | 3.93 | no convergence |
| linearmodels `PanelOLS` | 0.0121 | — | 0.96 | — | — | — |
| linearmodels `AbsorbingLS` | 0.0052 | 0.0322 | 0.94 | — | over 150 | over 150 |
| linearmodels `AbsorbingLS`, `method="lsmr"` | 0.0037 | 0.0156 | 0.72 | — | 5.14 | 69 |
| statsmodels, dummies | 0.0041 | 0.85 | — | — | — | — |

Peak memory of the process on `akm`, data included: fereg 0.37 GB, StatsPAI 0.75, fasthdfe 0.77,
hdfe-stream 0.95, pyfixest 1.10.

- fereg was the fastest in every column.
- On the balanced panel StatsPAI, pyfixest and fixest are close.
- On worker-firm data pyfixest is several times faster than the engine of StatsPAI 1.65, and about 30 times
  on the chain. StatsPAI runs alternating projections first and falls back to a sparse direct solve
  when they do not converge. `sp.feols(..., backend="pyfixest")` gives pyfixest's speed.
- Commit 494613179 (after 1.65.1) solves the normal equations of the fixed effects on such data by
  conjugate gradients, or by factorising them on the chain. `out/timing_494613179.txt` has that build with
  R fixest and pyfixest rerun beside it: pyfixest 0.71 and 0.80, fixest 2.28 and 26. The slope and the
  standard error are those of 1.65.0 to all printed digits.
- On the chain, fixest at default tolerance stops at a slope of 0.500689; the converged packages give 0.500687.
- fasthdfe and pyfixest's `MapDemeaner` also use alternating projections. On the chain both
  stopped with a message that demeaning did not converge.

## 8. Evidence of agreement with R or Stata

| Package | Evidence |
|---|---|
| StatsPAI | frozen R fixest and Stata reghdfe / ppmlhdfe results on the same CSV files, checked in CI (`tests/r_parity/`, `tests/stata_parity/`, modules 03, 15, 37, 47); `sp.parity_status("feols")` |
| pyfixest | CI job "Tests vs R" runs R fixest through rpy2; `tests/test_vs_fixest.py` uses `rtol = 1e-08` for OLS and looser values for Poisson [pf-test] |
| fereg | stored fixest, pyfixest and alpaca results in `crates/fixreg-core/tests/data/` [fr-test] |
| hdfe-stream | "The test suite checks every feature against pyfixest on simulated data" [hs-bench] |
| fasthdfe | technical report linked from PyPI [fh]; tests not examined (GPL source not opened) |
| linearmodels | `PanelOLS` against stored Stata results (`test_simulated_against_stata.py`); `AbsorbingLS` against its own dummy-variable OLS (`test_absorbing.py`) [lm-test] |
| statsmodels | robust and clustered OLS against stored Stata results (`test_robustcov.py`) [sm-test] |

## 9. Agent support

StatsPAI: MCP server, function schemas, `llms.txt`. pyfixest: `llms.txt` and an agent skill inside
the wheel (`skills/pyfixest/SKILL.md`), no MCP server documented. fereg, hdfe-stream, fasthdfe,
linearmodels, statsmodels: no skill, `llms` or MCP file in the installed package; the documentation
sites of linearmodels, statsmodels and hdfe-stream return 404 for `/llms.txt` (2026-12-27).

## 10. Maintenance and use (fetched 2026-12-27)

| Package | Repository | Stars | Last push | PyPI releases | Downloads last month (pypistats) |
|---|---|---|---|---|---|
| statsmodels | statsmodels/statsmodels | 11,841 | 2026-12-26 | 42 | 40,755,158 |
| linearmodels | bashtage/linearmodels | 1,100 | 2026-12-23 | 46 | 509,329 |
| pyfixest | py-econometrics/pyfixest | 376 | 2026-12-26 | 84 | 142,545 |
| statspai | brycewang-stanford/StatsPAI | 400 | 2026-12-27 | 133 | 6,752 |
| hdfe-stream | leetucker/hdfe-stream | 5 | 2026-11-27 | 26 | 1,040 |
| fasthdfe | no repository listed on PyPI | | | 2 | 1,035 |
| fereg | leoliu0/fixreg | 9 | 2026-12-26 | 4 | 944 |

Downloads cover all uses of a package, not only fixed-effects regression.

## 11. Sources (all read 2026-12-27)

- [pf]: https://pyfixest.org/pyfixest.llms.md, https://pyfixest.org/reference-guide/model-support.llms.md, https://pyfixest.org/skills/inference.llms.md
- [pf-dem]: https://pyfixest.org/how-to/demeaner-backends.llms.md
- [pf-ssc]: https://pyfixest.org/explanation/ssc.llms.md
- [pf-test]: https://github.com/py-econometrics/pyfixest/blob/master/tests/test_vs_fixest.py and `.github/workflows/ci-tests.yaml`
- [fr]: https://pypi.org/project/fereg/ and https://github.com/leoliu0/fixreg
- [fr-test]: https://github.com/leoliu0/fixreg/tree/HEAD/crates/fixreg-core/tests/data
- [hs]: https://leetucker.github.io/hdfe-stream/ (features and limitations)
- [hs-bench]: https://leetucker.github.io/hdfe-stream/benchmarks/index.html
- [fh]: https://pypi.org/project/fasthdfe/
- [lm]: https://pypi.org/project/linearmodels/ and the docstrings of `PanelOLS.fit` and `AbsorbingLS`
- [lm-test]: https://github.com/bashtage/linearmodels/tree/main/linearmodels/tests
- [sm-test]: https://github.com/statsmodels/statsmodels/blob/main/statsmodels/regression/tests/test_robustcov.py
- [dr]: https://pypi.org/project/duckreg/
- [xh]: https://github.com/reisportela/xhdfe-xfe
- fixest: help pages `?feols` and `?ssc` of the installed version

## 12. Files

- `setup.sh WORKDIR`: environment and data. `run_all.sh WORKDIR`: all comparisons except timing.
- `scripts/time_all.sh WORKDIR [TASK ...]`: timing, one process per package and task. `scripts/timing_table.py out/timing.txt` prints the table.
- `scripts/cases.py`: the specifications. `scripts/run_<package>.py`, `scripts/run_fixest.R`: one runner each.
- `scripts/defaults.py`, `scripts/run_fixest_ssc.R`: default standard errors and the options behind them.
- `scripts/features.py`: feature calls. `scripts/collect.py`: writes `out/summary.md`.
