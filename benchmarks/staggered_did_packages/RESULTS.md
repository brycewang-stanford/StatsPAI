# Python packages for staggered DiD: an executed comparison

Run on 2026-12-18. The StatsPAI script ran again on 2026-12-29 with 1.67.0 from
PyPI: every ATT and standard error is the same to 1e-10. The timings were not taken
again. Every number below comes from the scripts in this folder
(`setup.sh`, `run_all.sh`, `scripts/`). Raw outputs are in `out/`.

## 1. Environment

| Item | Value |
|---|---|
| Machine | Apple M3, 8 cores, 24 GB, macOS 26.6.2 |
| Python | 3.12.11 (uv venv). Not 3.11: moderndid 0.4.1 declares `Requires-Python >=3.12`, and on 3.11 uv silently resolved moderndid **0.2.0** instead, so that environment was discarded |
| Shared deps | numpy 2.5.5, pandas 3.1.2, polars 2.2.0, scipy 1.18.1, statsmodels 0.15.0 |
| R reference | R 4.5.2; did 2.5.1, didimputation 0.5.1, did2s 1.2.1, fixest 0.14.0 |
| Python runs | every script run with `python -I` |

### Versions and licences (PyPI metadata, fetched 2026-12-18)

| Package | Version tested | Latest upload | PyPI licence metadata | Repo licence (GitHub API) | Note |
|---|---|---|---|---|---|
| diff-diff | 4.1.0 | 2026-11-27 | `License-Expression: MIT` | MIT | |
| csdid | 0.4.5 | 2026-10-27 | `License: MIT`, but classifier `Apache Software License` | MIT (LICENSE file is MIT) | metadata inconsistent |
| differences | 0.3.0 | 2026-04-12 | `License: GPLv3`, classifier GPLv3 | GPL-3.0 | **GPL**: copyleft |
| moderndid | 0.4.1 | 2026-10-25 | no licence field; classifier MIT | MIT | needs Python >= 3.12 |
| pyfixest | 0.70.1 | 2026-12-03 | `License: MIT`, classifier MIT | MIT | |
| diff-stream | 0.3.0 | 2026-11-22 | `License-Expression: MIT` | MIT | on PyPI (Census / leetucker). README body still says "Version 0.2.0" |
| statspai | 1.56.1 (repo HEAD `d4368ed9f`, installed non-editable from `git archive`) | PyPI showed 1.56.0 (2026-12-17) at query time | `License-Expression: MIT` | MIT | |

## 2. Data

| Dataset | Source | Shape | Units / periods | Cohorts (units) | SHA-256 of CSV |
|---|---|---|---|---|---|
| castle | `sp.datasets.castle_doctrine(event_time=True)` | 550 x 31 | 50 states, 2000-2010 | never 29; 2005: 1; 2006: 13; 2007: 4; 2008: 2; 2009: 1 | `d3f69358...3d4e` |
| mpdta | `sp.datasets.mpdta(simulated=False)` (downloaded original, worked) | 2500 x 6 | 500 counties, 2003-2007 | never 309; 2004: 20; 2006: 40; 2007: 131 | `70bc916f...cd3` |

Specification on both: Callaway-Sant'Anna (2021) ATT(g,t), never-treated controls,
no covariates, doubly robust (with no covariates DR, OR and IPW coincide),
varying base period, then the "simple" aggregation, analytic (influence-function) SE.

## 3. Main result: CS simple ATT and analytic SE

| Package | Version | castle ATT | castle SE | mpdta ATT | mpdta SE | max abs diff vs R did (ATT and SE, both datasets) |
|---|---|---|---|---|---|---|
| R did (reference) | 2.5.1 | 0.1104 | 0.0387 | -0.0400 | 0.0120 | 0 |
| statspai | 1.56.1 | 0.1104 | 0.0387 | -0.0400 | 0.0120 | 4.5e-11 |
| diff-diff | 4.1.0 | 0.1104 | 0.0387 | -0.0400 | 0.0120 | 4.5e-11 |
| csdid | 0.4.5 | 0.1104 | 0.0387 | -0.0400 | 0.0120 | 4.5e-11 |
| differences | 0.3.0 | 0.1104 | 0.0387 | -0.0400 | 0.0120 | 4.5e-11 |
| moderndid | 0.4.1 | 0.1104 | 0.0387 | -0.0400 | 0.0120 | 4.5e-11 |
| diff-stream | 0.3.0 | 0.1104 | 0.0387 | -0.0400 | 0.0120 | 4.5e-11 |
| pyfixest | 0.70.1 | n/a | n/a | n/a | n/a | no CS estimator |

Full precision. castle ATT 0.11038302836696914, SE 0.038724239259783924;
mpdta ATT -0.03995127515517701, SE 0.01203401277018542 (StatsPAI values).
R did prints 0.1103830284 / 0.0387242393 and -0.0399512752 / 0.0120340128.
The 4.5e-11 column is bounded by the 10 decimals the R script printed, not by
the packages. Among the six Python packages the largest pairwise gap is
8.3e-17 (castle ATT), 1.4e-17 (castle SE), 1.6e-15 (mpdta ATT) and 1.2e-17
(mpdta SE). **All six CS implementations return the same number to machine
precision; on this specification there is no numerical differentiation.**

### Defaults that differ from R did, and what was set

| Package | Point estimator default | SE default | Base period default | Never-treated coding | Set in the run |
|---|---|---|---|---|---|
| R did | `est_method="dr"` | multiplier bootstrap (`bstrap=TRUE`, `cband=TRUE`) | varying | 0 | `bstrap=FALSE, cband=FALSE` |
| statspai | `estimator="dr"` | analytic (`bstrap=False`) | **universal** (differs from R; result carries a convention note) | 0 | `base_period="varying"` |
| diff-diff | `estimation_method="dr"` | analytic (`n_bootstrap=0`) | varying | 0 or inf | nothing needed; set explicitly anyway |
| csdid | `est_method="dr"` | **multiplier bootstrap** (`fit(bstrap=True)`) | varying | 0 | `bstrap=False` in `fit()` and `aggte()` |
| differences | **`"reg"` in the `fit()` signature, but the docstring says `"dr-mle"`** (code and doc disagree) | analytic (`boot_iterations=0`) | varying | **must be NaN**; 0 raises a ValueError with a fix-it message | `est_method="dr"`, NaN cohorts, `[entity, time]` index |
| moderndid | `est_method="dr"` | analytic (`boot=False`) | varying | 0 | nothing needed |
| diff-stream | `adjustment="doubly_robust"` | analytic, `vcov="CRV0"` (= R did's IF SE) | varying | 0 or null | nothing needed; **input must be polars or Parquet**, a pandas frame raises `TypeError: data must be a Polars frame or a Parquet path/glob` |

The base period does not affect post-treatment cells, so it cannot move the simple ATT.

## 4. Timing (castle, CS fit + simple aggregation)

Wall time with `time.perf_counter()`, data already loaded, imports excluded.
"Cold" is the first call in a fresh process (includes JIT or lazy imports);
"median of 3" is the next three calls. Three full runs were made (run 3 is the
one whose logs are in `out/`); the machine was not otherwise idle, so the spread
across runs is shown.

| Package | cold (ms), run 3 | median of 3 (ms), run 3 | run 2 | run 1 |
|---|---|---|---|---|
| diff-diff | 6.0 | **4.2** | 5.4 | 3.6 |
| diff-stream | 477.5 (numba JIT) | 5.8 | 7.9 | 4.6 |
| R did (`system.time`, for scale) | n/a | 23.0 | 24.0 | 19.0 |
| statspai | 52.0 | 28.0 | 35.1 | 22.9 |
| csdid | 42.9 | 40.4 | 44.8 | 35.8 |
| moderndid | 149.3 | 63.7 | 65.9 | 54.2 |
| differences | 112.5 | 100.8 | 96.8 | 90.6 |

The ordering was the same in all three runs. castle is 550 rows and 50 cells,
so these times measure per-call overhead, not scaling. For StatsPAI, a cProfile
run shows the fit (24 ms) dominates the aggregation (0.6 ms) and is spent in
per-(g,t)-cell pandas operations (50 cells, about 0.5 ms each). diff-diff is
about 5-7x faster than StatsPAI here.

**Addendum, 2026-12-19.** The per-cell pandas operations were replaced by array
operations after StatsPAI 1.58.0 (development version, not yet released). Same
scripts, data and machine, StatsPAI and diff-diff 4.1.0 alternating, three runs,
median of 3: castle 10.9-11.7 ms against 3.5-3.9 ms, mpdta 6.2-6.9 ms against
2.0-2.2 ms. StatsPAI ran on Python 3.11 and diff-diff on 3.12. ATT and SE are
unchanged. diff-diff is still about 3x faster. The other packages were not
re-run, and the table above is left as measured.

## 5. Other staggered estimators, executed on castle

Overall ATT and SE, default options, no covariates, unit-clustered.

| Estimator | R reference | statspai | diff-diff | diff-stream | pyfixest |
|---|---|---|---|---|---|
| BJS imputation, overall ATT | didimputation 0.5.1: 0.0798 (0.0609) | 0.0798 (0.0609) | 0.0798 (0.0609) | 0.0798 (0.0609) | not offered |
| Gardner two-stage, static ATT | did2s 1.2.1: 0.0798 (0.0610) | 0.0798 (0.0610) | 0.0798 (0.0610) | 0.0798 (0.0610) | 0.0798 (0.0610) |
| Sun-Abraham, overall ATT | fixest `sunab` + `aggregate(agg="ATT")`: 0.1104 (0.0413) | 0.1104 (0.0413) | 0.1104 (0.0413) | 0.1104 (**0.0386**) | see note |

Notes on gaps (all visible in `out/*.log`).

- BJS. StatsPAI, diff-diff and diff-stream agree with R to 2e-11 (ATT) and 2e-10 (SE).
- Gardner. pyfixest's ATT is 0.07980164880, R's 0.07980154770 (gap 1.0e-7);
  the SE agrees to 3e-10. The gap is the size of an iterative fixed-effect
  demeaning tolerance; it was not investigated further.
- Sun-Abraham SE. diff-stream's default `vcov="CRV0"` gives 0.03860;
  `vcov="CRV1"` gives 0.03899; fixest, StatsPAI and diff-diff give 0.04132.
  diff-stream documents CRV0/CRV1 as its only choices. The remaining gap is
  consistent with fixest's small-sample (K) adjustment but was not pinned down.
- pyfixest's `event_study(estimator="saturated")` is the Sun-Abraham-style
  cohort-interacted event study; its `aggregate()` returns per-period
  effects, not one overall ATT, so it is not in the row above.
- HonestDiD. moderndid's `honest_did` on a varying-base event study raised
  `ValueError: honest_did requires an event study with a universal base period, but this one uses base_period='varying'. Re-estimate the group-time effects with base_period='universal' and aggregate them again with aggte(type='dynamic').`
  With `base_period="universal"` it ran (smoothness, e = 0: original CI
  [0.0195, 0.1749], FLCI at M = 0 [0.0175, 0.1077]). This is a documented
  refusal that matches R HonestDiD's requirement, not a bug.

## 6. Which staggered-DiD estimators each package offers

"Yes" means a public function or class exists in the tested version (checked by
import) and is documented at the linked source.

| Estimator | statspai | diff-diff | csdid | differences | moderndid | diff-stream | pyfixest |
|---|---|---|---|---|---|---|---|
| Callaway-Sant'Anna | Yes [sp-did] | Yes [dd-readme] | Yes [cs-readme] | Yes [df-readme] | Yes [md-readme] | Yes [ds-readme] | No [pf-es] |
| Sun-Abraham | Yes [sp-did] | Yes [dd-readme] | No [cs-readme] | No [df-readme] | No [md-readme] | Yes [ds-readme] | cohort-interacted ("saturated") [pf-es] |
| BJS imputation | Yes [sp-did] | Yes [dd-readme] | No | No | No [md-readme] | Yes [ds-readme] | No [pf-es] |
| Gardner two-stage | Yes [sp-did] | Yes [dd-readme] | No | No | No [md-readme] | Yes [ds-readme] | Yes [pf-es] |
| de Chaisemartin-D'Haultfoeuille | Yes [sp-did] | Yes [dd-readme] | No | No | Yes (`did_multiplegt`) [md-readme] | Yes (`did_dcdh`) [ds-readme] | No |
| Synthetic DiD | Yes [sp-did] | Yes [dd-readme] | No | No | No [md-readme] | No [ds-readme] | No |
| Extended TWFE (Wooldridge) | Yes [sp-did] | Yes [dd-readme] | No | No | Yes [md-readme] | Yes [ds-readme] | No |
| Stacked DiD | Yes [sp-did] | Yes [dd-readme] | No | No | No | Yes [ds-readme] | No |
| Local-projections DiD | Yes (`lp_did`) [sp-did] | Yes [dd-readme] | No | No | No | No | Yes (`lpdid`) [pf-es] |
| Continuous treatment (CGBS) | Yes [sp-did] | Yes [dd-readme] | No | multi-valued treatment [df-readme] | Yes [md-readme] | Yes [ds-readme] | No |
| Triple differences | Yes [sp-did] | Yes [dd-readme] | No | Yes [df-readme] | Yes [md-readme] | No | No |
| Goodman-Bacon decomposition | Yes [sp-did] | Yes [dd-readme] | No | No | No | Yes [ds-readme] | No |
| HonestDiD (Rambachan-Roth) | Yes [sp-honest] | Yes [dd-readme] | No | No | Yes [md-readme] | Yes (`trend_sensitivity`) [ds-sens] | No |

"No" for csdid, differences and pyfixest HonestDiD also rests on a source grep
of the installed wheels (no match for "Rambachan"); diff-diff, moderndid,
diff-stream (via hdfe-stream) and StatsPAI match.

## 7. Feature facts

| Feature | statspai | diff-diff | csdid | differences | moderndid | diff-stream | pyfixest |
|---|---|---|---|---|---|---|---|
| CS inference options | analytic IF (default); multiplier bootstrap; `clustervars`; uniform bands [sp-cs] | analytic IF (`hc1`); multiplier bootstrap; cluster; cluster jackknife CV3; survey design [dd-cs] | analytic; multiplier bootstrap (default); `clustervar`; uniform bands [cs-readme] | analytic; multiplier bootstrap; `cluster_var` [df-src] | analytic (default); multiplier bootstrap; `clustervars`; uniform bands [md-readme] | analytic CRV0/CRV1; multiplier bootstrap; refit bootstrap [ds-readme] | n/a (no CS); CRV1 for did2s [pf-es] |
| Event-study plot | Yes (result `.plot()`) [sp-ref] | Yes (`plot_event_study`) [dd-viz] | Yes (`plot_aggte`, matplotlib) [cs-readme] | Yes (results `.plot()`) [df-src] | Yes (plotnine) [md-readme] | Yes (`plot_event_study`, `plot` extra) [ds-results] | Yes (`iplot`) [pf-es] |
| Covariates in CS | Yes (`x=`) [sp-cs] | Yes [dd-cs] | Yes (`xformla`) [cs-readme] | Yes (formula) [df-readme] | Yes (`xformla`) [md-readme] | Yes (formula) [ds-readme] | n/a |
| Repeated cross-sections | Yes (`panel=False`) [sp-cs] | Yes (`panel=False`) [dd-readme] | Yes (`panel=False`) [cs-src] | Yes [df-readme] | Yes (`panel=False`) [md-api] | Yes [ds-readme] | n/a |
| Unbalanced panels | Yes (`allow_unbalanced_panel`) [sp-cs] | Yes (`allow_unbalanced_panel`) [dd-cs] | Yes (`allow_unbalanced_panel`) [cs-src] | Yes [df-readme] | Yes (`allow_unbalanced_panel`) [md-api] | Yes (`incomplete_units="keep"`) [ds-readme] | n/a |
| Larger-than-memory / GPU / Spark | No | No | No | No | GPU (CuPy) and Spark [md-readme] | out-of-core Parquet streaming [ds-readme] | n/a |
| Agent / LLM support | MCP server; function schemas; llms.txt [sp-mcp] | bundled LLM guides (`get_llm_guide()`), llms.txt; no MCP [dd-readme], [dd-llms] | none found | none found (no llms.txt, 404) | none found (no llms.txt, 404) | none found (no llms.txt, 404) | llms.txt + agent skill shipped in the wheel (`skills/pyfixest/SKILL.md`); no MCP [pf-llms] |
| R/Stata parity claim | CS vs R did 2.5.1: rel. ATT <= 1e-6, rel. SE <= 1e-9, observed 1.3e-15 [sp-parity] | "match R exactly" for CS; published gates are ATT < 1e-4 abs or < 1% rel, SE < 10% rel [dd-bench] | R `did` parity CI workflow + R reference scripts [cs-rref] | none stated | per-estimator R comparison notebooks with Python-minus-R columns [md-rcomp] | "within 2e-7 absolute, usually 1e-10" vs R did, fixest, didimputation, did2s, etwfe, Stata did_imputation [ds-readme] | did2s vs R did2s at 1e-5 [pf-test] |
| How parity is evidenced | frozen R/Stata goldens + parity harness (`tests/r_parity/`) [sp-parity] | 55 R scripts in `benchmarks/R/`, golden JSON fixtures in `tests/` [dd-bench] | `.github/workflows/r-upstream-parity.yml`, `csdid/test_csdid/r_ref/` [cs-rref] | the repo's 7 tests are smoke tests (`isinstance`, `len > 0`, `is not None`), no reference numbers [df-test] | `tests/validation/test_r_*.py` call R live and **skip when R is absent** [md-test] | frozen references in `tests/data/` and 41 R/Stata scripts in `benchmarks/external/` [ds-readme] | `tests/test_did.py` against hard-coded R did2s numbers (`run_did2s_r = False`) [pf-test] |

## 8. Maintenance and adoption (fetched 2026-12-18)

| Package | GitHub repo | Stars | Forks | Open issues+PRs | Last push | First PyPI release | PyPI releases (total / last 6 months) | Downloads last month (pypistats) |
|---|---|---|---|---|---|---|---|---|
| pyfixest | py-econometrics/pyfixest | 375 | 131 | 292 | 2026-12-16 | 2023-04-27 | 84 / 2 | 162,595 |
| diff-diff | igerber/diff-diff | 418 | 58 | 4 | 2026-12-17 | 2026-01-02 | 87 / 15 | 15,304 |
| csdid | d2cml-ai/csdid | 70 | 23 | 1 | 2026-10-29 | 2023-06-13 | 39 / 4 | 11,410 |
| statspai | brycewang-stanford/StatsPAI | 398 | 80 | 0 | 2026-12-17 | 2025-07-26 | 123 / 69 | 6,899 |
| differences | bernardodionisi/differences | 117 | 25 | 9 | 2026-04-12 | 2022-11-08 | 5 / 0 | 5,773 |
| moderndid | jordandeklerk/moderndid | 30 | 4 | 4 | 2026-12-18 | 2025-08-02 | 10 / 4 | 594 |
| diff-stream | leetucker/diff-stream | 1 | 0 | 0 | 2026-11-22 | 2026-11-09 | 4 / 4 | 337 |

Stars and issues from `gh api repos/<owner>/<repo>` (`open_issues_count` counts
PRs too). Downloads from `https://pypistats.org/api/packages/<name>/recent`.
pyfixest's downloads cover all of pyfixest (mostly regression use), not its DiD
functions.

## 9. Findings, failures and caveats

1. No package failed the CS benchmark. Six Python implementations reproduce R
   did on both datasets to machine precision. A docs page cannot claim a
   numerical edge for any of them on this specification.
2. pyfixest has no Callaway-Sant'Anna estimator (its `event_study()` offers
   `"twfe"`, `"did2s"`, `"saturated"`). Recorded as `NotImplementedError` in `out/pyfixest.log` by design.
3. differences: the `fit()` default `est_method="reg"` contradicts its own
   docstring (`"dr-mle"`). Never-treated must be NaN; 0 is refused loudly.
   Under pandas 3.1 every fit emits three `Pandas4Warning` (inplace deprecation).
   Its 7 repo tests are smoke tests with no reference values. GPL-3.0.
4. csdid: PyPI licence metadata is contradictory (MIT field, Apache classifier;
   the LICENSE file is MIT). Default SE is the multiplier bootstrap, so a
   default call does not give the analytic SE.
5. moderndid 0.4.1 needs Python >= 3.12; on 3.11 an installer silently gets
   0.2.0. Its `honest_did` refuses varying-base event studies (message quoted
   in section 5).
6. diff-stream accepts only polars frames or Parquet paths (pandas raises
   TypeError). Its first call pays about 0.5 s of numba JIT. Its Sun-Abraham
   SE uses CRV0 and differs from fixest's default by about 7%.
7. StatsPAI defaults to `base_period="universal"` while R did, csdid,
   diff-diff, differences, moderndid and diff-stream default to `"varying"`.
   Post-period cells and the simple ATT are unaffected; pre-period ATT(g,t)
   differ. StatsPAI says so in `model_info["convention_notes"]`.
8. Speed: on castle StatsPAI's CS (median 22.9-35.1 ms across three runs) is
   slower than diff-diff (3.6-5.4 ms) and diff-stream (4.6-7.9 ms warm), close
   to R did (19-24 ms), and faster than csdid, moderndid and differences.
   Small-panel numbers only.
9. Warnings emitted on castle (verbatim in the logs): csdid and moderndid warn
   about small groups and a singular pre-test covariance; diff-stream warns
   "Low effective sample size: 50 CS coefficients have a required
   treated/control stratum below 30 (minimum 1)"; StatsPAI and diff-diff emit
   none on this call.

## 10. Sources

- [sp-did]: https://brycewang-stanford.github.io/StatsPAI/guides/choosing_did_estimator/
- [sp-cs]: https://brycewang-stanford.github.io/StatsPAI/guides/callaway_santanna/
- [sp-ref]: https://brycewang-stanford.github.io/StatsPAI/reference/did/
- [sp-honest]: https://brycewang-stanford.github.io/StatsPAI/guides/honest_did/
- [sp-parity]: https://brycewang-stanford.github.io/StatsPAI/parity/ (row `callaway_santanna`)
- [sp-mcp]: https://brycewang-stanford.github.io/StatsPAI/guides/economist_mcp_workflow/ and https://brycewang-stanford.github.io/StatsPAI/llms.txt
- [dd-readme]: https://github.com/igerber/diff-diff (README; identical to https://pypi.org/project/diff-diff/4.1.0/)
- [dd-cs]: https://diff-diff.readthedocs.io/en/stable/api/staggered.html
- [dd-viz]: https://diff-diff.readthedocs.io/en/stable/api/visualization.html
- [dd-bench]: https://diff-diff.readthedocs.io/en/stable/benchmarks.html and https://github.com/igerber/diff-diff/tree/main/benchmarks/R
- [dd-llms]: https://diff-diff.readthedocs.io/en/stable/llms.txt
- [cs-readme]: https://github.com/d2cml-ai/csdid (README; https://pypi.org/project/csdid/0.4.5/)
- [cs-src]: https://github.com/d2cml-ai/csdid/blob/main/csdid/att_gt.py (`ATTgt(panel=..., allow_unbalanced_panel=...)`)
- [cs-rref]: https://github.com/d2cml-ai/csdid/blob/main/.github/workflows/r-upstream-parity.yml and https://github.com/d2cml-ai/csdid/tree/main/csdid/test_csdid/r_ref
- [df-readme]: https://github.com/bernardodionisi/differences and https://bernardodionisi.github.io/differences/latest/
- [df-src]: https://github.com/bernardodionisi/differences/blob/main/src/differences/models/attgt/attgt.py and .../results.py (`fit()`/`aggregate()`/`plot()` docstrings)
- [df-test]: https://github.com/bernardodionisi/differences/blob/main/tests/test_attgt.py
- [md-readme]: https://github.com/jordandeklerk/moderndid (README; https://pypi.org/project/moderndid/0.4.1/)
- [md-api]: https://moderndid.readthedocs.io/en/latest/api/index.html
- [md-rcomp]: https://moderndid.readthedocs.io/en/latest/r_comparisons/index.html
- [md-test]: https://github.com/jordandeklerk/moderndid/tree/main/tests/validation
- [ds-readme]: https://github.com/leetucker/diff-stream (README; https://pypi.org/project/diff-stream/0.3.0/)
- [ds-results]: https://github.com/leetucker/diff-stream/blob/main/docs/results.md
- [ds-sens]: https://github.com/leetucker/diff-stream/blob/main/docs/sensitivity.md
- [pf-es]: https://pyfixest.org/reference/did.estimation.event_study.html
- [pf-llms]: https://pyfixest.org/llms.txt
- [pf-test]: https://github.com/py-econometrics/pyfixest/blob/master/tests/test_did.py

## 11. Files

- `setup.sh`: environment and data export.
- `run_all.sh`: runs all package scripts and both R scripts, then `scripts/collect.py`.
- `scripts/harness_snippet.py`: shared timing/recording harness, `exec`-ed by each runner (needed because `python -I` drops the script directory from `sys.path`).
- `scripts/run_<package>.py`, `scripts/run_r_did.R`, `scripts/run_r_other.R`: the code below.
- `out/<package>.log`: full output, one `JSON` line per package; `out/r_*.txt`; `out/github.tsv`, `out/pypistats.txt`, `out/pypi_releases.txt`. The `tree_*.txt` repo file lists used for the parity-evidence row are not committed; regenerate them with `gh api repos/<owner>/<repo>/git/trees/HEAD?recursive=1`.

## 12. Exact code per package

### `scripts/harness_snippet.py`

```python
import json, sys, time, statistics, traceback, warnings, os
DATA = sys.argv[1]
SPECS = {
    "castle": dict(file="castle.csv", y="l_homicide", i="sid", t="year", g="gvar"),
    "mpdta": dict(file="mpdta.csv", y="lemp", i="countyreal", t="year", g="first_treat"),
}

def run_all(load, fit, pkg, version, extra=None):
    out = {"package": pkg, "version": version, "python": sys.version.split()[0], "results": {}}
    for nm, s in SPECS.items():
        rec = {}
        try:
            df = load(os.path.join(DATA, s["file"]), s)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                t0 = time.perf_counter(); att, se = fit(df, s); rec["cold_s"] = time.perf_counter() - t0
            rec["warnings"] = sorted({f"{x.category.__name__}: {str(x.message)[:300]}" for x in w})
            ts = []
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for _ in range(3):
                    t0 = time.perf_counter(); fit(df, s); ts.append(time.perf_counter() - t0)
            rec.update(att=float(att), se=float(se), median_s=statistics.median(ts), times_s=ts)
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
            rec["traceback"] = traceback.format_exc()[-3000:]
        out["results"][nm] = rec
    if extra is not None:
        try:
            out["extra"] = extra()
        except Exception as e:
            out["extra"] = {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-3000:]}
    print("JSON " + json.dumps(out, default=str))
```

### `scripts/run_statspai.py`

```python
import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness_snippet.py")).read())
import pandas as pd
import statspai as sp

def load(path, s):
    df = pd.read_csv(path); df[s["g"]] = df[s["g"]].astype(int); return df

def fit(df, s):
    # R did defaults except base_period (StatsPAI default 'universal'; R 'varying'; does not change post cells)
    cs = sp.callaway_santanna(df, y=s["y"], g=s["g"], t=s["t"], i=s["i"],
                              control_group="nevertreated", estimator="dr", base_period="varying")
    a = sp.aggte(cs, type="simple")
    return a.estimate, a.se

def extra():
    df = pd.read_csv(os.path.join(DATA, "castle.csv")); df["gvar"] = df["gvar"].astype(int)
    r = {}
    def tryit(name, f):
        try:
            res = f(); r[name] = {"att": float(res.estimate), "se": float(res.se)}
        except Exception as e:
            r[name] = {"error": f"{type(e).__name__}: {e}"}
    tryit("sun_abraham", lambda: sp.sun_abraham(df, y="l_homicide", g="gvar", t="year", i="sid"))
    tryit("did_imputation_bjs", lambda: sp.did_imputation(df, y="l_homicide", group="sid", time="year", first_treat="gvar"))
    tryit("gardner_did2s", lambda: sp.gardner_did(df, y="l_homicide", group="sid", time="year", first_treat="gvar"))
    return r

run_all(load, fit, "statspai", sp.__version__, extra)
```

### `scripts/run_diffdiff.py`

```python
import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness_snippet.py")).read())
import pandas as pd
import diff_diff as dd

def load(path, s):
    df = pd.read_csv(path); df[s["g"]] = df[s["g"]].astype(int); return df  # 0 = never treated (documented)

def fit(df, s):
    # Defaults already match R did: never_treated, dr, base_period='varying', n_bootstrap=0 (analytic)
    est = dd.CallawaySantAnna(control_group="never_treated", estimation_method="dr",
                              base_period="varying", n_bootstrap=0)
    r = est.fit(df, outcome=s["y"], unit=s["i"], time=s["t"], first_treat=s["g"])
    a = r.aggregate("simple")          # documented post-fit aggregation; equals r.att / r.se
    return a.att[0], a.se[0]

def extra():
    df = pd.read_csv(os.path.join(DATA, "castle.csv")); df["gvar"] = df["gvar"].astype(int)
    kw = dict(outcome="l_homicide", unit="sid", time="year", first_treat="gvar")
    r = {}
    for name, est in [("did_imputation_bjs", dd.ImputationDiD()), ("gardner_did2s", dd.TwoStageDiD()),
                      ("sun_abraham", dd.SunAbraham())]:
        try:
            res = est.fit(df, **kw); r[name] = {"att": float(res.overall_att if hasattr(res, "overall_att") else res.att),
                                                "se": float(res.overall_se if hasattr(res, "overall_se") else res.se)}
        except Exception as e:
            r[name] = {"error": f"{type(e).__name__}: {e}"}
    return r

run_all(load, fit, "diff-diff", dd.__version__, extra)
```

### `scripts/run_csdid.py`

```python
import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness_snippet.py")).read())
import contextlib, io
import pandas as pd
import csdid
from csdid.att_gt import ATTgt
from importlib.metadata import version

def load(path, s):
    df = pd.read_csv(path); df[s["g"]] = df[s["g"]].astype(int); return df  # 0 = never treated (R did convention)

def fit(df, s):
    # csdid .fit() defaults to bstrap=True (multiplier bootstrap); set bstrap=False for analytic SE
    with contextlib.redirect_stdout(io.StringIO()):   # aggte() prints a summary table
        o = ATTgt(yname=s["y"], gname=s["g"], idname=s["i"], tname=s["t"], data=df,
                  control_group="nevertreated").fit(est_method="dr", base_period="varying", bstrap=False)
        o.aggte(typec="simple", bstrap=False)
    return o.atte["overall_att"], o.atte["overall_se"]

run_all(load, fit, "csdid", version("csdid"))
```

### `scripts/run_differences.py`

```python
import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness_snippet.py")).read())
import numpy as np, pandas as pd
import differences
from importlib.metadata import version

def load(path, s):
    df = pd.read_csv(path)
    g = df[s["g"]].astype(float)
    df["cohort"] = np.where(g == 0, np.nan, g)       # documented: never treated must be NaN, not 0
    return df.set_index([s["i"], s["t"]])           # documented: index = [entity, time]

def fit(df, s):
    att = differences.ATTgt(data=df, cohort_column="cohort", base_period="varying")
    # fit() signature default est_method is "reg" (docstring says "dr-mle"); set "dr" explicitly.
    att.fit(formula=s["y"], est_method="dr", control_group="never_treated", boot_iterations=0, progress_bar=False)
    a = att.aggregate("simple")
    return a[("SimpleAggregation", "", "ATT")].iloc[0], a[("SimpleAggregation", "analytic", "std_error")].iloc[0]

run_all(load, fit, "differences", version("differences"))
```

### `scripts/run_moderndid.py`

```python
import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness_snippet.py")).read())
import pandas as pd
import moderndid as did
from importlib.metadata import version

def load(path, s):
    df = pd.read_csv(path); df[s["g"]] = df[s["g"]].astype(int); return df  # 0 = never treated (documented)

def fit(df, s):
    # Defaults: est_method='dr', control_group='nevertreated', base_period='varying', boot=False (analytic)
    r = did.att_gt(data=df, yname=s["y"], tname=s["t"], idname=s["i"], gname=s["g"],
                   est_method="dr", control_group="nevertreated", base_period="varying", boot=False)
    a = did.aggte(r, type="simple", boot=False)
    return a.overall_att, a.overall_se

def extra():
    df = pd.read_csv(os.path.join(DATA, "castle.csv")); df["gvar"] = df["gvar"].astype(int)
    out = {}
    for base in ("varying", "universal"):   # R HonestDiD needs a universal base; check moderndid's behaviour on both
        try:
            r = did.att_gt(data=df, yname="l_homicide", tname="year", idname="sid", gname="gvar", base_period=base)
            es = did.aggte(r, type="dynamic")
            h = did.honest_did(es, event_time=0, sensitivity_type="smoothness")
            out[f"honest_did_{base}"] = str(h)[:1500]
        except Exception as e:
            out[f"honest_did_{base}"] = {"error": f"{type(e).__name__}: {e}"}
    return out

run_all(load, fit, "moderndid", version("moderndid"), extra)
```

### `scripts/run_diffstream.py`

```python
import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness_snippet.py")).read())
import polars as pl
import diff_stream as ds
from importlib.metadata import version

def load(path, s):
    # documented: data is polars DataFrame / LazyFrame / Parquet path; cohort 0 or null = never treated
    return pl.read_csv(path).with_columns(pl.col(s["g"]).cast(pl.Int64))

def tidy_row(res):
    t = res.tidy().row(0, named=True); return t["Estimate"], t["Std. Error"]

def fit(df, s):
    # Defaults: never_treated, doubly_robust, base_period='varying', vcov='CRV0' (= R did's analytic SE)
    f = ds.did_callaway_santanna(f"{s['y']} ~ 1", df, panel=(s["i"], s["t"]), cohort=s["g"],
                                 control_group="never_treated", adjustment="doubly_robust", base_period="varying")
    return tidy_row(f.aggregate("overall"))

def extra():
    df = pl.read_csv(os.path.join(DATA, "castle.csv")).with_columns(pl.col("gvar").cast(pl.Int64))
    kw = dict(panel=("sid", "year"), cohort="gvar")
    r = {}
    for name, f in [("did_imputation_bjs", lambda: ds.did_bjs("l_homicide ~ 1", df, **kw).aggregate("overall")),
                    ("gardner_did2s", lambda: ds.did_two_stage("l_homicide ~ 1", df, event_study=False, **kw)),
                    ("sun_abraham", lambda: ds.did_sun_abraham("l_homicide ~ 1", df, **kw).aggregate("overall"))]:
        try:
            a, se = tidy_row(f()); r[name] = {"att": a, "se": se}
        except Exception as e:
            r[name] = {"error": f"{type(e).__name__}: {e}"}
    return r

run_all(load, fit, "diff-stream", version("diff-stream"), extra)
```

### `scripts/run_pyfixest.py`

```python
import os; exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "harness_snippet.py")).read())
import pandas as pd
import pyfixest as pf

# pyfixest has no Callaway-Sant'Anna ATT(g,t) estimator; the CS fit is reported as N/A.
def load(path, s):
    df = pd.read_csv(path); df[s["g"]] = df[s["g"]].astype(int); return df

def fit(df, s):
    raise NotImplementedError("pyfixest offers no Callaway-Sant'Anna estimator (event_study() supports 'twfe', 'did2s', 'saturated')")

def extra():
    df = pd.read_csv(os.path.join(DATA, "castle.csv")); df["gvar"] = df["gvar"].astype(int)
    r = {}
    try:
        m = pf.event_study(df, yname="l_homicide", idname="sid", tname="year", gname="gvar", estimator="did2s")
        t = m.tidy(); r["gardner_did2s"] = {"att": float(t["Estimate"].iloc[0]), "se": float(t["Std. Error"].iloc[0]), "term": str(t.index[0])}
    except Exception as e:
        r["gardner_did2s"] = {"error": f"{type(e).__name__}: {e}"}
    try:
        m = pf.event_study(df, yname="l_homicide", idname="sid", tname="year", gname="gvar", estimator="saturated")
        r["saturated_sun_abraham_aggregate"] = str(m.aggregate())[:1500]
    except Exception as e:
        r["saturated_sun_abraham"] = {"error": f"{type(e).__name__}: {e}"}
    return r

run_all(load, fit, "pyfixest", pf.__version__, extra)
```

### `scripts/run_r_did.R`

```r
# Reference: R did (Callaway & Sant'Anna), analytic SE, never-treated controls.
suppressPackageStartupMessages(library(did))
args <- commandArgs(trailingOnly = TRUE)
dir <- args[1]
specs <- list(
  castle = list(f = "castle.csv", y = "l_homicide", i = "sid", t = "year", g = "gvar"),
  mpdta  = list(f = "mpdta.csv",  y = "lemp",       i = "countyreal", t = "year", g = "first_treat")
)
cat("did version", as.character(packageVersion("did")), "\n")
for (nm in names(specs)) {
  s <- specs[[nm]]
  d <- read.csv(file.path(dir, s$f))
  d[[s$g]] <- as.integer(d[[s$g]])
  fit_once <- function() {
    a <- att_gt(yname = s$y, tname = s$t, idname = s$i, gname = s$g, data = d,
                control_group = "nevertreated", est_method = "dr", bstrap = FALSE, cband = FALSE)
    aggte(a, type = "simple", bstrap = FALSE)
  }
  ag <- fit_once()
  ts <- sapply(1:3, function(k) system.time(fit_once())[["elapsed"]])
  cat(sprintf("RESULT %s att=%.10f se=%.10f median_s=%.4f\n", nm, ag$overall.att, ag$overall.se, median(ts)))
}
```

### `scripts/run_r_other.R`

```r
# R references for the non-CS estimators on castle: BJS (didimputation), Gardner (did2s), Sun-Abraham (fixest::sunab)
suppressPackageStartupMessages({library(didimputation); library(did2s); library(fixest); library(data.table)})
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(file.path(args[1], "castle.csv")); d$gvar <- as.integer(d$gvar)
d$treat <- as.integer(d$gvar > 0 & d$year >= d$gvar)
cat("versions didimputation", as.character(packageVersion("didimputation")), "did2s", as.character(packageVersion("did2s")),
    "fixest", as.character(packageVersion("fixest")), "\n")
b <- did_imputation(data = d, yname = "l_homicide", gname = "gvar", tname = "year", idname = "sid")
cat(sprintf("RESULT bjs att=%.10f se=%.10f\n", b$estimate[1], b$std.error[1]))
g <- did2s(d, yname = "l_homicide", first_stage = ~ 0 | sid + year, second_stage = ~ i(treat, ref = FALSE),
           treatment = "treat", cluster_var = "sid", verbose = FALSE)
cat(sprintf("RESULT did2s att=%.10f se=%.10f\n", coef(g)[1], se(g)[1]))
d$g_sa <- ifelse(d$gvar == 0, 10000L, d$gvar)
s <- feols(l_homicide ~ sunab(g_sa, year) | sid + year, data = d, cluster = ~sid)
a <- aggregate(s, agg = "ATT")
cat(sprintf("RESULT sunab_att att=%.10f se=%.10f\n", a[1, 1], a[1, 2]))
```
