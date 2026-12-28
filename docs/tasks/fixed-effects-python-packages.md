---
description: What is reghdfe in Python? We ran pyfixest, fereg, hdfe-stream, fasthdfe, linearmodels, statsmodels and StatsPAI against R fixest on the same data. Coefficients all match; standard errors differ by rule, and speed differs a lot.
---

# What is reghdfe in Python? Fixed-effects packages compared

**Short answer.** The closest thing to `fixest` in Python is **pyfixest**. It
follows the same formula syntax and defaults closely, and it is the most
established package built for this job.
For `reghdfe` users, **StatsPAI** has `sp.feols` and `sp.hdfe_ols` and
translates the Stata command with `sp.from_stata("reghdfe ...")`. We ran seven
packages against R `fixest` on 2026-12-27. All of them return R's coefficient in
every model they can fit. Standard errors agree among the packages that follow
the `fixest` rules, and differ by up to 9% in those that do not. **fereg** was
the fastest in our timings, but its first release was in October 2026. **hdfe-stream**
handles data larger than memory. **linearmodels** and **statsmodels** work, with
other small-sample rules. StatsPAI relies on pyfixest for a few formula features.
Up to release 1.65.1 its own engine was also clearly slower than pyfixest on
worker-firm data. Release 1.66.0 closes most of that gap.

StatsPAI is our own package, so check what matters to you with the scripts below.

## How this comparison was made

- **Data.** The castle-doctrine panel (50 U.S. states, 2000–2010), a simulated
  worker-firm-year panel with 7,184 rows, and three simulated panels with one
  million rows for timing.
- **Specifications.** 21 models with one, two and three sets of fixed effects, an
  interacted effect (`region^year`), weights, iid, HC1, one-way and two-way
  clustered errors, singletons, Poisson, and IV.
- **Versions.** pyfixest 0.70.1, fereg 0.5.1, hdfe-stream 0.13.4, fasthdfe 0.2.2,
  linearmodels 7.1, statsmodels 0.15.0, StatsPAI 1.67.0, on Python 3.12. The
  reference is R `fixest` 0.14.0. The Stata `reghdfe` row quotes the
  [castle-doctrine replication](../guides/mixtape_castle_replication.md).
- **Reproduce.** The scripts, raw logs and the full report are in
  [`benchmarks/fixed_effects_packages/`](https://github.com/brycewang-stanford/StatsPAI/tree/main/benchmarks/fixed_effects_packages).

If a cell below is wrong or out of date, please
[open an issue](https://github.com/brycewang-stanford/StatsPAI/issues).

## Result: same coefficients, a few rules for standard errors

Coefficient (SE), each package with its default small-sample rule. Bold marks a
standard error that differs from R `fixest`.

| Package | castle, state + year effects, clustered by state | the same, population weights | three sets of effects, clustered by worker and firm | Poisson, two sets, clustered by firm |
| --- | --- | --- | --- | --- |
| R `fixest` 0.14.0 (reference) | 0.0694 (0.0559) | 0.0755 (0.0332) | 0.9606 (0.0189) | 0.2682 (0.0128) |
| Stata `reghdfe` | 0.0694 (0.0559) | 0.0755 (0.0332) | not run | not run |
| pyfixest | 0.0694 (0.0559) | 0.0755 (0.0332) | 0.9606 (0.0189) | 0.2682 (0.0128) |
| fereg | 0.0694 (0.0559) | 0.0755 (0.0332) | 0.9606 (0.0189) | 0.2682 (0.0128) |
| hdfe-stream | 0.0694 (0.0559) | 0.0755 (0.0332) | 0.9606 (0.0189) | 0.2682 (0.0128) |
| StatsPAI `sp.feols`, `sp.fepois` | 0.0694 (0.0559) | 0.0755 (0.0332) | 0.9606 (0.0189) | 0.2682 (0.0128) |
| fasthdfe | 0.0694 (0.0559) | no weights | 0.9606 (0.0189) | 0.2682 (**0.0119**) |
| linearmodels `PanelOLS` | 0.0694 (**0.0581**) | 0.0755 (**0.0345**) | at most two sets | no Poisson |
| linearmodels `AbsorbingLS` | 0.0694 (**0.0547**) | 0.0755 (**0.0325**) | 0.9606 (**0.0188**) | no Poisson |
| statsmodels with dummies | 0.0694 (**0.0586**) | 0.0755 (**0.0348**) | 0.9606 (**0.0205**) | 0.2682 (0.0128) |

Over all 21 models the largest relative gap in a coefficient is 2e-13. Against R,
the largest gap in a standard error is 2e-8 for `sp.feols` and `sp.fepois`, 2e-7
for fereg and 2e-6 for pyfixest. The pyfixest gap is in Poisson models only and falls to 2e-8 with
tighter tolerances. No reader of a paper would see any of these.

IV with fixed effects ran in pyfixest, fereg, hdfe-stream and StatsPAI, and all
four match R.

The StatsPAI row and an interacted effect, run here:

```python
import statspai as sp

df = sp.load_dataset("castle_doctrine")      # 50 states x 11 years, real data
df["region"] = df["northeast"] + 2 * df["midwest"] + 3 * df["south"] + 4 * df["west"]

fits = {
    "state + year": sp.feols("l_homicide ~ post | sid + year", data=df, cluster="sid"),
    "weighted": sp.feols("l_homicide ~ post | sid + year", data=df,
                         weights="popwt", cluster="sid"),
    "state + region^year": sp.hdfe_ols("l_homicide ~ post | sid + region^year",
                                       data=df, cluster="sid"),
}
for name, fit in fits.items():
    print(f"{name}: {fit.params['post']:.4f} ({fit.std_errors['post']:.4f})")
```

```text
state + year: 0.0694 (0.0559)
weighted: 0.0755 (0.0332)
state + region^year: 0.0577 (0.0659)
```

The first model in the other packages:

```py
pf.feols("l_homicide ~ post | sid + year", df, vcov={"CRV1": "sid"})       # pyfixest
fereg.feols("l_homicide ~ post | sid + year", df, vcov={"CRV1": "sid"})    # fereg
feols_stream("l_homicide ~ post | sid + year", "castle.parquet",           # hdfe-stream
             vcov={"CRV1": "sid"})
reghdfe(["l_homicide"], ["post"], ["sid", "year"], df,                     # fasthdfe
        setype="cluster", clustvars=["sid"])
```

## Why the standard errors differ

None of these is a bug. They are different small-sample rules.

- **Fixed effects nested in the clusters.** State effects are nested in state
  clusters. `fixest`, `reghdfe` and the packages that follow them leave those
  effects out of the parameter count. statsmodels counts every dummy, as Stata's
  `areg` does (0.0586 instead of 0.0559). `sp.feols(..., ssc=sp.ssc("areg"))` and
  `pf.ssc(k_fixef="full")` give the same 0.0586.
- **linearmodels.** `AbsorbingLS` applies no small-sample factor unless you pass
  `debiased=True`. `PanelOLS` counts the state effects as soon as the year effects
  are there too.
- **Redundant levels.** With `sid + region^year`, 4 of the 94 effects are
  redundant. `fixest`, pyfixest, fereg and `sp.feols` subtract 1 by default.
  hdfe-stream and `sp.hdfe_ols` find all 4, as a regression on dummies does. The
  iid standard error is 0.0388 or 0.0387.
- **Poisson.** `fixest` applies an (n−1)/(n−K) factor. fasthdfe and `sp.ppmlhdfe`
  do not. On castle that is 0.0396 against 0.0392.
- **Singletons.** linearmodels and statsmodels keep groups with one observation.
  The other packages drop them and report a smaller N.

## What each package offers

"Yes" means the call ran in the tested version. "—" means it failed or we found
no documented option.

| | StatsPAI | pyfixest | fereg | hdfe-stream | fasthdfe | linearmodels | statsmodels |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Three or more sets of effects | yes | yes | yes | yes | yes | `AbsorbingLS` | dummies |
| Interacted effects (`industry^year`) | `sp.hdfe_ols`; `sp.feols` uses pyfixest | yes | yes | yes | yes | build the column | build the column |
| Group-specific slopes | yes | yes | yes | yes | — | `AbsorbingLS` | by hand |
| Weights | yes | yes | yes | yes | — | yes | yes |
| IV with effects | yes | yes | yes | yes | — | — | — |
| Poisson with effects | yes | yes | yes | yes | yes | — | dummies |
| Logit, probit with effects | both | both | logit | both | — | — | dummies |
| Several models in one formula (`csw0()`) | yes | yes | yes | yes | — | — | — |
| Wild cluster bootstrap | yes | with `wildboottest` | yes | nested effects only | — | — | — |
| CR2 / CR3 cluster errors | both | CR3 | CR3 | CR3, nested effects only | — | — | — |
| Driscoll–Kraay / Conley | both | Driscoll–Kraay | both | — | — | Driscoll–Kraay | — |
| Regression tables | Word, Excel, LaTeX | `etable` | `etable` | `etable` | text summary | `compare` | `summary_col` |
| GPU or out of core | GPU function, not tested | GPU, experimental | — | out of core | — | — | — |

`sp.feols` runs most models on StatsPAI's own engine. It hands
`f1^f2` effects, `split=`, `{"CRV3": ...}` and Poisson offsets to pyfixest, which
is an optional install (`pip install "statspai[fixest]"`). Two of our 21 models, the
`region^year` ones, took that route.

## Speed

Seconds per fit with clustered errors and two threads, median of three calls (one
call in the last column). One package ran at a time. Your machine will give
other numbers.

| | 550 rows, 2 sets | 1M rows, firm + year | 1M rows, firm + year, Poisson | 1M rows, worker + firm + year | the same, badly connected |
| --- | --- | --- | --- | --- | --- |
| R `fixest` | 0.005 | 0.15 | 0.53 | 2.2 | 23 |
| fereg | 0.001 | 0.03 | 0.13 | 0.13 | 0.12 |
| pyfixest | 0.006 | 0.11 | 0.90 | 0.65 | 0.76 |
| StatsPAI 1.65 | 0.003 | 0.11 | 0.37 | 2.7 | 22 |
| StatsPAI 1.66 (timed at commit `494613179`) | 0.003 | 0.10 | 0.37 | 0.44 | 1.2 |
| hdfe-stream (from Parquet) | 0.025 | 0.56 | 1.4 | 0.78 | 2.5 |
| fasthdfe | 0.005 | 0.27 | 1.4 | 3.9 | did not converge |
| linearmodels `PanelOLS` | 0.012 | 0.96 | — | — | — |
| linearmodels `AbsorbingLS` | 0.005 | 0.94 | — | 5.1 | 69 |
| statsmodels with dummies | 0.004 | — | — | — | — |

On a balanced firm-year panel, any of the first four is fast enough. The last two
columns are the matched employer-employee case, where few workers change firms.
There pyfixest took 0.65 seconds and the engine of StatsPAI 1.65 took 2.7, and in the
badly connected network 0.76 against 22. `sp.feols(..., backend="pyfixest")` closes that
gap. After this comparison we gave StatsPAI another solver for such data. The code
is in release 1.66.0. We timed it the same afternoon, with
R `fixest` and pyfixest again beside it: 0.44 and 1.2 seconds, against 0.71 and 0.80
for pyfixest. fereg stays well ahead of both. For `AbsorbingLS` these two columns use `method="lsmr"`. Its default method
did not finish in 150 seconds.

## Evidence, licence and agent support

| | StatsPAI | pyfixest | fereg | hdfe-stream | fasthdfe | linearmodels | statsmodels |
| --- | --- | --- | --- | --- | --- | --- | --- |
| How agreement is checked | stored R `fixest` and Stata results, in CI | R `fixest` run in CI | stored `fixest` and pyfixest results | tests against pyfixest | technical report | stored Stata results (`PanelOLS`) | stored Stata results |
| First PyPI release | 2025-07 | 2023-04 | 2026-10 | 2026-10 | 2026-07 | 2017-03 | 2012-06 |
| Licence | MIT | MIT | MIT | MIT | GPL-3.0 or later | NCSA | BSD-3-Clause |
| Agent support | MCP server, function schemas, `llms.txt` | `llms.txt`, agent skill | — | — | — | — | — |

**Not in the tables.** `pyreghdfe` and `reghdfe` on PyPI are earlier packages by the
author of StatsPAI. `pyreghdfe` is deprecated and points here. `xhdfe` is an active
C++ project for Stata, Python and R, but it is not on PyPI and we did not test it.
`pyhdfe` absorbs effects without running a regression. `duckreg` runs compressed
regressions inside a database.

## Defaults to set

- **Ask for clustered errors.** `fixest` 0.14, pyfixest, fereg, hdfe-stream,
  `PanelOLS`, statsmodels and `sp.feols` all report iid errors in a plain call.
  `reghdfe` does too. `AbsorbingLS` reports robust ones and fasthdfe none.
- **Copying numbers from Stata.** `sp.hdfe_ols` follows `reghdfe` in counting
  degrees of freedom, and `sp.ppmlhdfe` follows `ppmlhdfe`. `sp.feols` and `sp.fepois`
  follow `fixest`.
- **pyfixest 0.70** prefers `f1:f2` to `f1^f2` for interacted effects and has no
  `cluster=` argument. Pass `vcov={"CRV1": "id"}`.
- **linearmodels.** Pass `debiased=True` to `AbsorbingLS`. Its singletons stay in the
  sample; `PanelOLS(..., singletons=False)` drops them.
- **statsmodels.** Pass `use_t=True` with clustered errors, or the p-value comes
  from the normal distribution.

## How to choose

- **You know `fixest` and need fixed-effects regression**: pyfixest. It has the
  longest record among the dedicated packages here and is actively developed.
- **Large worker-firm data**: pyfixest or hdfe-stream. Try fereg if speed is what
  limits you, and check its results against a second package while it is young.
- **Data larger than memory**: hdfe-stream.
- **Random effects, between estimators, Fama–MacBeth**: linearmodels.
- **A few dozen dummies in a small sample**: statsmodels is enough.
- **Regression as one step of a larger empirical workflow, Stata habits, or an AI
  agent doing the analysis**: StatsPAI. It keeps DiD, IV, RD, synthetic control
  and tables under one API. Check the evidence behind a function with
  `sp.parity_status("feols")`.

The [fixed-effects task page](fixed-effects.md) walks through the analysis in
StatsPAI. The [IV page](iv-2sls.md) covers instruments. If your treatment switches
on at different dates, read the
[staggered DiD comparison](staggered-did-python-packages.md) before running a
two-way fixed-effects model. The [Stata page](stata-to-python.md) shows how to
translate a do-file, and the [library comparison](python-econometrics-libraries.md)
covers Python econometrics beyond fixed effects.

**Learn the method.** [Chapter 22](https://brycewang-stanford.github.io/statspai-book/chapters/22-panel-data.html) of the free book
*Causal Inference with AI Agents*, with code in Python, Stata and R.

---

*Run on 2026-12-27, StatsPAI on 2026-12-29, with the versions above. The timings are those of 2026-12-27. Package facts come from each
package's own documentation, linked in the
[full report](https://github.com/brycewang-stanford/StatsPAI/blob/main/benchmarks/fixed_effects_packages/RESULTS.md).
The StatsPAI code on this page is run by `tests/test_docs_task_pages.py`.
[Report a correction](https://github.com/brycewang-stanford/StatsPAI/issues).*
