---
description: Which Python package for synthetic control? We ran pysyncon, scpi_pkg, mlsynth, diff-diff, CausalPy, augsynth-py, StatsPAI and the SDID packages on the California, Basque and German data and checked them against R.
---

# Synthetic control in Python: which package?

**Short answer.** If the weights are fitted to the pre-treatment outcomes only,
the choice hardly matters. Eight Python packages gave the same effect on the
California tobacco data when we ran them on 2026-12-27. If you add predictors,
it matters a lot, because the packages search for the predictor weights in
different ways and some stop early. **mlsynth** found the best fit by default on
all three datasets we tried, and it has the longest list of estimators.
**StatsPAI** found the same fit with `v_search="global"`, which this comparison
made the default from version 1.66. The default of 1.65 stopped at a local
optimum on two of the three. **diff-diff** has well-documented classic
synthetic control with placebo and conformal tests. **pysyncon** is small,
readable and close to R `Synth`, but do not rely on its default search.
**scpi_pkg** comes from the authors of the prediction-interval method.
**CausalPy** fits a Bayesian model. For synthetic difference-in-differences,
**sdid** gives the cleanest standard error with one treated unit.

## How this comparison was made

- **Data.** California's tobacco tax (39 states, 1970–2000), the Basque
  Country (17 regions, 1955–1997) and German reunification (17 countries,
  1960–2003). Every package read the same files. The California data are bundled
  with StatsPAI and are real. The Basque and German panels bundled with StatsPAI
  are simulated, so this comparison used the real ones, taken from R `Synth` and
  R `scpi`.
- **Measure.** We took the donor weights each package reported and computed the
  average effect and the pre-treatment error (RMSPE) ourselves. The predictor
  search tries to make the RMSPE small. A lower one is a better solution,
  whichever program found it.
- **Versions.** pysyncon 1.7.1, scpi_pkg 4.0.0, mlsynth 1.0.0, diff-diff 4.3.0,
  StatsPAI 1.65.1, CausalPy 0.9.0, augsynth-py 0.6.0, causaltensor 0.2.0,
  SyntheticControlMethods 1.1.17, SparseSC 0.2.0, synthdid-py 0.1.0, synthdid
  0.10.1, azcausal 0.2.5 and sdid 0.5.1. The R side is Synth 1.1-10, MSCMT
  1.4.4, synthdid 0.0.9, augsynth 0.2.0, scpi 4.0.1 and gsynth 1.4.0.
- **Reproduce.** The scripts, raw logs and the full report are in
  [`benchmarks/synth_packages/`](https://github.com/brycewang-stanford/StatsPAI/tree/main/benchmarks/synth_packages).
  `sh setup.sh` then `sh run_all.sh` re-runs every package and R.

We maintain StatsPAI. If a cell below is wrong or out of date, please
[open an issue](https://github.com/brycewang-stanford/StatsPAI/issues).

## Outcomes only: the packages agree

Matching every pre-treatment outcome with equal weight is a least-squares
problem with one solution. Average effect after treatment:

| Package | California (packs per person) | Basque Country (thousand 1986 USD) | West Germany (thousand USD) |
| --- | --- | --- | --- |
| StatsPAI, mlsynth, scpi_pkg, causaltensor, diff-diff with equal weights | −19.514 | −0.895 | −1.668 |
| pysyncon with `custom_V` | −19.514 | −0.895 | −1.668 |
| augsynth-py with `fixedeff=False` | −19.514 | −0.895 | −1.669 |
| CausalPy, least squares | −19.514 | −0.894 | −1.664 |
| R `Synth`, equal weights | −19.514 | −0.895 | −1.663 |

The small gaps for West Germany come from solver tolerance. The fit there is
almost flat near its best point.

Two defaults answer another question. augsynth-py adds a unit intercept unless
you pass `fixedeff=False`, and California becomes −11.11. CausalPy fits a
Bayesian model whose prior spreads weight over all donors. Its posterior mean
is −26.26 for California, with a pre-treatment error about three times as large.

The StatsPAI rows of this page, run here:

```python
import statspai as sp

df = sp.datasets.california_prop99()
panel = dict(outcome="cigsale", unit="state", time="year",
             treated_unit="California", treatment_time=1989)

sc = sp.synth(df, **panel)
print(f"outcomes only          ATT {sc.estimate:.3f}  RMSPE {sc.model_info['pre_treatment_rmse']:.3f}  placebo p {sc.pvalue:.3f}")

years = list(range(1980, 1989))
recipe = [("lnincome", years, "mean"), ("age15to24", years, "mean"), ("retprice", years, "mean"),
          ("beer", list(range(1984, 1989)), "mean"),
          ("cigsale", 1975, "mean"), ("cigsale", 1980, "mean"), ("cigsale", 1988, "mean")]
for search in ["multistart", "global"]:
    r = sp.synth(df, **panel, special_predictors=recipe, v_search=search, placebo=False)
    print(f"predictors, {search:10s} ATT {r.estimate:.3f}  RMSPE {r.model_info['pre_treatment_rmse']:.4f}")

sd = sp.sdid(df, **panel, seed=0)
print(f"SDID                   ATT {sd.estimate:.3f}")
```

```text
outcomes only          ATT -19.514  RMSPE 1.656  placebo p 0.077
predictors, multistart ATT -18.947  RMSPE 1.7562
predictors, global     ATT -18.982  RMSPE 1.7540
SDID                   ATT -15.604
```

mlsynth, diff-diff, pysyncon, augsynth-py and causaltensor give the same placebo
p-value, 3/39.

## With predictors: check who stopped early

With predictors such as income or schooling, the package must also choose how
much each predictor counts. That search has many local optima. Each cell shows
the average effect and, in brackets, the pre-treatment RMSPE.

| Package and setting | California | Basque Country | West Germany |
| --- | --- | --- | --- |
| R `MSCMT`, global search (reference) | −18.98 (1.7540) | −0.876 (0.0759) | −1.535 (0.1041) |
| mlsynth, default | −18.98 (1.7540) | −0.876 (0.0759) | −1.535 (0.1041) |
| StatsPAI, `v_search="global"` (default from 1.66) | −18.98 (1.7540) | −0.876 (0.0759) | −1.535 (0.1041) |
| StatsPAI 1.65, default (`v_search="multistart"`) | −18.95 (1.7562) | −0.745 (0.0816) | −1.535 (0.1041) |
| diff-diff, `n_starts=20` | −18.92 (1.7613) | −0.861 (0.0766) | −1.535 (0.1041) |
| diff-diff, default | −18.92 (1.7613) | −0.584 (0.0888) | −1.535 (0.1041) |
| R `Synth`, default | −18.72 (1.7914) | −0.585 (0.0888) | −1.470 (0.0998), see below |
| pysyncon, `optim_initial="ols"` | −17.77 (1.9659) | −0.544 (0.1791) | −1.605 (0.1021), see below |
| pysyncon, default | −20.00 (4.6547) | −0.032 (0.3315) | −1.561 (0.1055) |

- **StatsPAI's old default was not good enough.** On the Basque data the default
  of 1.65 stops at a local optimum. The effect is −0.745 with an RMSPE of 0.0816,
  against −0.876 and 0.0759 at the best fit, and there is no warning. We changed
  the default in 1.66 because of this result. In 1.65 and earlier, pass
  `v_search="global"` whenever you use predictors.
- **R is not automatically right.** R `Synth` stops at a local optimum on the
  Basque data. Three separate programs (MSCMT, mlsynth and StatsPAI's global
  search) find a better fit, and the effect is 50% larger there.
- **A lower number can also be a failed run.** In the two cells marked "see
  below", the donor weights do not solve the matching problem for the predictor
  weights the package reports. Those lower errors are not better solutions.
- **pysyncon** runs one search from one starting point. It reproduces its own
  Basque notebook here. Dropping one donor that has zero weight in that notebook
  doubled the pre-treatment error. The end point also moved with the numpy and
  scipy versions, as its README warns.
- **Do not read predictor weights as importance.** On California, MSCMT puts
  almost no weight on 1980 sales and R `Synth` puts 39% there. Their donor
  weights differ by at most 0.02.
- **scpi_pkg, CausalPy and augsynth-py** do not search for predictor weights.
  scpi_pkg can match on several features, which we did not run.

## Synthetic difference-in-differences

California again. The standard error is the placebo one, over five random seeds.

| Package | Effect | Placebo SE |
| --- | --- | --- |
| R `synthdid` (reference) | −15.6038 | 9.4 to 10.1 |
| StatsPAI, diff-diff, synthdid-py | −15.6038 | 9.7 to 10.9 |
| azcausal | −15.6038 | 9.03 |
| synthdid | −15.6038 | 7.0 to 12.6 |
| sdid | −15.6054 | 9.37 |
| mlsynth | −15.6054 | 7.58 |
| causaltensor | −15.6143 | none |
| CausalPy, Bayesian SDID | −14.68 (posterior mean) | 2.19 (posterior SD) |

- **Effect.** The R package stops its weight search at a tolerance. Solving the
  same problem to high accuracy gives −15.6054, as sdid and mlsynth do. The
  packages that print −15.6038 follow R. The gap is far below the standard error.
- **Standard error.** With one treated state and 38 donors there are only 38
  possible placebos, and their spread is 9.37. sdid runs exactly those 38.
  StatsPAI's `sp.sdid` draws 200 at random although only 38 exist, so its
  standard error moves with the seed. R, diff-diff and synthdid-py do the same.
- **synthdid** 0.10.1 ignores the number of draws you ask for and uses 50.
  **mlsynth** 1.0.0 leaves the placebo state in its own donor pool, which makes
  its standard error too small. **azcausal** gave one value for all five seeds.
- **CausalPy** solves a different, Bayesian version. Its posterior SD is not a
  placebo standard error, and the sampler reported 54 divergences with its
  default settings.

## Augmented versions, intervals and factor models

- **Ridge-augmented SC**, California, penalty chosen by cross-validation.
  R `augsynth`, StatsPAI, pysyncon and mlsynth all give −15.953. augsynth-py
  gives −12.375, because it takes the smallest cross-validation error and not
  R's one-standard-error rule. With the same fixed penalty all five agree. With
  four covariates, mlsynth gives −11.60 and R, StatsPAI and pysyncon −12.44.
  mlsynth averages covariates only over years in which all of them are observed.
- **Prediction intervals**, West Germany in 2003, nominal 90%. R `scpi` gives
  −5.34 to −1.15, StatsPAI −5.31 to −1.27, mlsynth −5.84 to −0.67 and scpi_pkg
  −5.92 to −0.68. Averaged over the years and three seeds, the width is 3.35 in
  R, 3.22 in StatsPAI, 3.64 in mlsynth and 3.82 in scpi_pkg. We did not find the
  cause of these differences.
- **Factor model.** `sp.gsynth` and R `gsynth` agree to six decimals with one,
  two and three factors. The effect goes from −13.9 to −0.4 between one and two
  factors, so report how you chose the number.

## Which methods each package offers

"Yes" means a documented option in the tested version. A dash means "not found
in its documentation or function signatures". It does not prove that the package
cannot do it.

| | pysyncon | scpi_pkg | mlsynth | diff-diff | StatsPAI | CausalPy | augsynth-py | causaltensor |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Predictor-weight search | one start | — | global | several starts | several starts or global | — | — | — |
| In-space placebo test | yes | — | yes | yes | yes | yes | yes | yes |
| Conformal inference | yes | — | yes | yes | yes | — | yes | — |
| scpi-type prediction intervals | — | yes | yes | — | yes | — | — | — |
| Ridge-augmented SC | yes | — | yes | — | yes | — | yes | — |
| Penalized or robust SC | yes | lasso, ridge, L1-L2 | yes | — | yes | — | — | robust |
| Bayesian SC | — | — | yes | — | yes | yes | — | — |
| Synthetic DiD | — | — | yes | yes | yes | Bayesian | — | yes |
| Factor model or matrix completion | — | — | yes | yes (TROP) | yes | — | — | yes |
| Several treated units | — | staggered dates | staggered dates | SDID, one date | staggered dates | one date | averaged, one date | staggered dates |

Only for SDID there are also synthdid-py and synthdid (three kinds of standard
error, covariates, staggered dates), azcausal (three kinds of standard error)
and sdid (placebo standard error, event-study plot).

Two older packages need care. **SyntheticControlMethods** has had no release
since 2021 and stops with an error on current SciPy. On an older SciPy it scales
each unit instead of each predictor, so its result depends on the units of your
predictors. **SparseSC** is not on PyPI and needs scikit-learn below 1.2.

## Evidence, agent support, dates and licence

| | How it shows its numbers are right | Agent support | First release | Latest release | Licence |
| --- | --- | --- | --- | --- | --- |
| pysyncon | notebooks reproducing published papers, in one pinned environment | — | 2023-01 | 2026-12-20 | MIT |
| scpi_pkg | the authors of the method maintain Python, R and Stata versions | — | 2022-02 | 2026-06-02 | GPL-3.0 |
| mlsynth | benchmark cases against published numbers and reference code | `llms.txt` | 2026-06 | 2026-06-20 | MIT |
| diff-diff | methodology review, R `synthdid` as target for SDID | LLM guides, `llms.txt` | 2026-01 | 2026-12-25 | MIT |
| StatsPAI | stored R and Stata results in its test suite | MCP server, function schemas, `llms.txt` | 2025-07 | 2026-12-27 | MIT |
| CausalPy | not a port | agent skills | 2022-11 | 2026-07-28 | Apache-2.0 |
| augsynth-py | validation suite that calls R; calls itself alpha | — | 2026-08 | 2026-10-12 | MIT |
| causaltensor | own tests and tutorials | — | 2023-01 | 2026-12-19 | Apache-2.0 |
| synthdid-py | README compares with R | — | 2026-07 | 2026-07-26 | BSD-3-Clause |
| synthdid | says it follows the R code | — | 2023-04 | 2024-06-27 | MIT |
| azcausal | says it follows the R code | — | 2023-08 | 2026-04-30 | Apache-2.0 |
| sdid | README compares with R | — | 2025-12 | 2026-11-25 | MIT |

## Defaults to set

- **StatsPAI with predictors.** Nothing from 1.66 on. In 1.65 and earlier pass
  `v_search="global"`, because their default can stop at a local optimum without
  a warning. `v_method="regression"` does not search at all.
- **diff-diff with predictors.** Raise `n_starts`. The default is 4.
- **pysyncon with predictors.** Try `optim_initial="ols"` and more than one
  `optim_method`, and keep the run with the lowest pre-treatment error.
- **augsynth-py.** Decide on the unit intercept (`fixedeff=`), and look at the
  chosen `lambda_`. Here it sat at the edge of the grid.
- **CausalPy.** Pass `WeightedProportion()` if you want classic weights.
- **SDID with one treated unit.** In StatsPAI, R, diff-diff and synthdid-py,
  report the seed. sdid needs none.
- **Any package.** Report the pre-treatment RMSPE next to the effect.

## How to choose

- **Classic synthetic control with predictors**: mlsynth, or StatsPAI (1.66 or later,
  or with `v_search="global"`). Run a second package and compare the RMSPE.
- **One treated unit, and placebo, leave-one-out and conformal checks from one
  result object**: diff-diff.
- **You follow a paper that used R `Synth` or `augsynth`, and want short code to
  read**: pysyncon.
- **Prediction intervals from the authors of the method, with several treated
  units**: scpi_pkg, if the GPL licence suits you.
- **A Bayesian model**: CausalPy.
- **SDID only**: sdid for one treated unit. synthdid-py, diff-diff or StatsPAI
  if you want R's numbers or need covariates.
- **Synthetic control as one step of a larger empirical workflow, Stata or R
  habits, or an AI agent doing the analysis**: StatsPAI. Check the evidence
  behind any function with `sp.parity_status("synth")`.

The [synthetic control task page](synthetic-control.md) walks through a full
analysis in StatsPAI, and the [guide](../guides/synth.md) covers its other
variants. If many units are treated at different dates, see the
[staggered DiD comparison](staggered-did-python-packages.md). The
[library comparison](python-econometrics-libraries.md) covers Python
econometrics beyond synthetic control.

**Learn the method.** [Chapter 25](https://brycewang-stanford.github.io/statspai-book/chapters/25-synthetic-control.html) of the free book
*Causal Inference with AI Agents*, with code in Python, Stata and R.

---

*Run on 2026-12-27 with the versions above. We did not compare speed or run
Stata. Package facts come from each package's own documentation, linked in the
[full report](https://github.com/brycewang-stanford/StatsPAI/blob/main/benchmarks/synth_packages/RESULTS.md).
The StatsPAI code on this page is run by `tests/test_docs_task_pages.py`.
[Report a correction](https://github.com/brycewang-stanford/StatsPAI/issues).*
