# Python packages for synthetic control: an executed comparison

Run on 2026-12-27. The StatsPAI scripts ran again on 2026-12-29 with 1.67.0 from PyPI.
Its default search for V is now the global one; every other number is the same. Every number below comes from the scripts in this folder
(`setup.sh`, `run_all.sh`, `scripts/`). Raw outputs are in `out/`, and
`out/summary.md` is the table that `scripts/collect_sc.py` builds from them.
We maintain one of the packages compared (StatsPAI). GPL packages (scpi_pkg and
the R packages) were run as black boxes, from their public documentation. Their
source code was not read. Where a cause below is said to come from the source,
the package has an MIT or Apache licence.

## 1. Environment

| Item | Value |
|---|---|
| Machine | Apple M3, macOS, busy with other jobs. No timings are reported |
| Main environment | Python 3.12, numpy 1.26.4, scipy 1.17.1, pandas 2.3.3, cvxpy 1.7.5, clarabel 0.11.1, two threads. Full lists in `out/versions.txt` |
| Separate environments | StatsPAI; CausalPy; pysyncon with the versions its README names (numpy 2.0.2, scipy 1.13.1); SyntheticControlMethods (scipy 1.10.1); synthdid (Python 3.11, numpy 1.23.5); SparseSC (Python 3.10, scikit-learn 1.1.3) |
| R references | R 4.5.2 with Synth 1.1-10, MSCMT 1.4.4, tidysynth 0.2.1, synthdid 0.0.9, augsynth 0.2.0, scpi 4.0.1, gsynth 1.4.0 (fect 2.4.1) |

### Versions, dates and licences (PyPI and GitHub, 2026-12-27, `out/package_facts.txt`)

| Package | Tested | First release | Latest release | Licence | Documentation |
|---|---|---|---|---|---|
| pysyncon | 1.7.1 | 2023-01-08 | 2026-12-20 | MIT | https://sdfordham.github.io/pysyncon/ |
| scpi_pkg | 4.0.0 | 2022-02-19 | 2026-06-02 | GPL-3.0-only | https://nppackages.github.io/scpi/ |
| mlsynth | 1.0.0 | 2026-06-20 | 2026-06-20 | MIT | https://mlsynth.readthedocs.io/en/latest/ |
| diff-diff | 4.3.0 | 2026-01-02 | 2026-12-25 | MIT | https://diff-diff.readthedocs.io/en/stable/api/synthetic_control.html |
| StatsPAI | 1.67.0 | 2025-07-26 | 2026-12-28 | MIT | https://pypi.org/project/statspai/ |
| CausalPy | 0.9.0 (1.0.0rc2 is a pre-release) | 2022-11-01 | 2026-07-28 | Apache-2.0 | https://causalpy.readthedocs.io/en/stable/ |
| augsynth-py | 0.6.0 (alpha, by its own README) | 2026-08-04 | 2026-10-12 | MIT | https://pypi.org/project/augsynth-py/ |
| synthdid-py | 0.1.0 | 2026-07-26 | 2026-07-26 | BSD-3-Clause | https://pypi.org/project/synthdid-py/ |
| synthdid | 0.10.1 | 2023-04-17 | 2024-06-27 | MIT in the repository, Apache on PyPI | https://github.com/d2cml-ai/synthdid.py |
| azcausal | 0.2.5 | 2023-08-03 | 2026-04-30 | Apache-2.0 | https://github.com/amazon-science/azcausal |
| sdid | 0.5.1 | 2025-12-16 | 2026-11-25 | MIT | https://pypi.org/project/sdid/ |
| causaltensor | 0.2.0 | 2023-01-01 | 2026-12-19 | Apache-2.0 | https://causaltensor.readthedocs.io/en/latest/ |
| SyntheticControlMethods | 1.1.17 | 2020-11-14 | 2021-10-07 | Apache-2.0 | https://github.com/OscarEngelbrektson/SyntheticControlMethods |
| SparseSC | 0.2.0, revision 3b4d2eb | not on PyPI | last push 2024-03-26 | MIT | https://github.com/microsoft/SparseSC |

Found but not run: [pysynthdid](https://github.com/MasaAsami/pysynthdid) (SDID,
not on PyPI, last push 2024-04-04), synthetic-control 0.0.5 (one release,
2023), syncontrol 0.2 (2024), treebased-synthetic-controls 0.1.12 (2021) and
geolift 1.0.1 (one release, 2026-12-17, no licence stated).

## 2. Data

| File | Source | Panel | Treated |
|---|---|---|---|
| `smoking.csv` | `sp.datasets.california_prop99()` | 39 states, 1970 to 2000 | California from 1989 |
| `basque.csv` | `Synth::basque` in R, without the row for Spain as a whole | 17 regions, 1955 to 1997 | Basque Country from 1970 |
| `germany.csv` | `scpi::scpi_germany` in R | 17 countries, 1960 to 2003 | West Germany from 1991 |

`setup.sh` builds the files, and the SHA-256 values are in `out/data.txt`. All
packages read the same bytes. The Basque and German panels that StatsPAI ships
are simulated replicas and say so in a warning, so they are not used here.

Predictor recipes:

- **California**: log income, share aged 15 to 24 and retail price averaged
  over 1980 to 1988, beer over 1984 to 1988, and cigarette sales in 1975, 1980
  and 1988.
- **Basque Country**: the recipe in the help page of R `Synth` (schooling,
  investment, GDP, sector shares, population density).
- **West Germany**: GDP, trade and inflation averaged over 1981 to 1990,
  industry over 1981 to 1989, schooling in 1980 and 1985. This follows the
  usual recipe as far as the columns of `scpi_germany` allow.

In all three the fit is judged on the whole pre-period.

## 3. Weights fitted to every pre-treatment outcome

With equal weight on every pre-treatment outcome this is a convex least-squares
problem, so there is one best fit. Each cell is the ATT and, in brackets, the
pre-period RMSPE. One evaluator computes both from the donor weights.

| Package and call | California | Basque Country | West Germany |
|---|---|---|---|
| StatsPAI `sp.synth()` | −19.5136 (1.65640) | −0.8946 (0.075558) | −1.6684 (0.072301) |
| mlsynth `VanillaSC` | −19.5136 (1.65640) | −0.8946 (0.075558) | −1.6684 (0.072301) |
| diff-diff, custom equal V | −19.5136 (1.65640) | −0.8946 (0.075558) | −1.6684 (0.072301) |
| causaltensor `OLSSCPanelSolver` | −19.5136 (1.65640) | −0.8946 (0.075558) | −1.6684 (0.072301) |
| scpi_pkg, simplex | −19.5136 (1.65640) | −0.8946 (0.075558) | −1.6684 (0.072301) |
| pysyncon, custom equal V | −19.5136 (1.65640) | −0.8946 (0.075558) | −1.6678 (0.072302) |
| CausalPy `WeightedProportion` | −19.5136 (1.65640) | −0.8945 (0.075558) | −1.6645 (0.072302) |
| augsynth-py `Synth(fixedeff=False)` | −19.5136 (1.65640) | −0.8946 (0.075558) | −1.6694 (0.072302) |
| R `Synth`, custom equal V | −19.5136 (1.65640) | −0.8946 (0.075558) | −1.6625 (0.072976) |
| diff-diff, default V search | −19.5136 (1.65640) | −0.8946 (0.075558) | −1.6671 (0.072359) |

- The German fit is flat near its best point. A change in the sixth decimal of
  the RMSPE moves the ATT in the third. R `Synth` with its default tolerance
  stops at a slightly worse fit there. With `Sigf.ipop = 10` it ended with
  "system is computationally singular".
- **augsynth-py** by default removes each unit's pre-period mean
  (`fixedeff=True`). That is another estimator: −11.109, −0.939 and −1.728.
- **CausalPy** defaults to a Bayesian model with a Dirichlet prior on the
  weights. Its posterior mean ATT is −26.26 for California, −0.629 for the
  Basque Country and −1.660 for West Germany, with pre-period RMSPE 4.892,
  0.0927 and 0.0843. The prior spreads weight over all donors. With 38 donors
  and 19 years this matters a lot. Two chains, 2,000 draws in total, two
  divergences on the Basque data.
- **SyntheticControlMethods** was run this way on the Basque data only, with
  one start: −0.045 (0.1743).

## 4. With predictors

Here the package also chooses V, the weight of each predictor. This outer
problem is not convex. The RMSPE is the outer objective, so among results with
the same recipe, the lower one is the better solution, whoever found it.

| Package and call | California | Basque Country | West Germany |
|---|---|---|---|
| R `MSCMT`, best of 5 seeds | −18.982 (1.75404) | −0.8765 (0.075942) | −1.5349 (0.104054) |
| mlsynth, default | −18.982 (1.75404) | −0.8765 (0.075942) | −1.5349 (0.104054) |
| StatsPAI, default | −18.982 (1.75404) | −0.8765 (0.075942) | −1.5349 (0.104054) |
| StatsPAI, `v_search="multistart"` (default up to 1.65) | −18.947 (1.75616) | −0.7448 (0.081618) | −1.5349 (0.104054) |
| diff-diff, default (4 starts) | −18.923 (1.76134) | −0.5842 (0.088778) | −1.5349 (0.104054) |
| diff-diff, `n_starts=20` | −18.923 (1.76134) | −0.8612 (0.076630) | −1.5349 (0.104054) |
| R `Synth`, default | −18.719 (1.79139) | −0.5847 (0.088758) | −1.4704 (0.099784), see below |
| R `tidysynth` | −18.846 (1.77938) | not run | not run |
| pysyncon, `optim_initial="ols"` | −17.767 (1.96588) | −0.5441 (0.179124) | −1.6053 (0.102138), see below |
| pysyncon, BFGS from the OLS start | −17.926 (2.02386) | −0.3866 (0.277682) | −1.6514 (0.106026), see below |
| pysyncon, default | −19.996 (4.65471) | −0.0323 (0.331514) | −1.5610 (0.105511) |
| StatsPAI, `v_method="regression"` (no search) | −17.969 (2.03785) | −1.4436 (0.259483) | −1.6112 (0.112686) |

- **Which solution is best.** MSCMT, mlsynth and StatsPAI's default search are
  three separate programs. They reach the same lowest objective on all three
  panels.
- **StatsPAI's old default search stops early on two of the three.** On the
  Basque data its RMSPE is 7.5% above the best one and the ATT is −0.745 instead
  of −0.876, with no warning that a better V exists. This was the default up to
  1.65.1 and is still there as `v_search="multistart"`. We changed the default
  to the global search in 1.66 because of this result.
- **pysyncon starts one search from one point.** Its own Basque notebook
  reproduces here (Cataluna 0.851, Madrid 0.149, RMSPE 0.0942 on 1960 to 1969).
  Donor order made no difference. Removing Spain as a whole, a donor with zero
  weight, moved the end point to an RMSPE of 0.1990
  (`out/pysyncon_order.txt`). The default run on `basque_pred` also depends on
  the numpy and scipy versions: the ATT is −0.032 in one environment and
  −0.234 in the other (`out/pysyncon_refenv.txt`). Its README warns about this.
- **"Slack" in `out/summary.md`** checks the inner problem. It takes the V a
  package reports and asks how far the reported W is from the best W for it.
  R `Synth` on Germany has a slack of 2.9e3: its W does not solve the inner
  problem for its V, so its lower RMSPE is not a better solution of the same
  problem. pysyncon's OLS start on Germany (0.66) and BFGS on Germany (0.063)
  have smaller versions of this.
- **V is not a measure of importance.** On California, MSCMT puts a third each
  on age, price and 1975 sales. R `Synth` puts 88% on 1975 and 1980 sales. The
  largest difference between their donor weights is 0.02.
- **Another rule for the same inputs.** mlsynth `backend="malo"` gives −19.600
  (1.6575), −0.764 (0.0804) and −1.724 (0.0726). causaltensor matches outcomes
  and predictors together and gives −19.602, −0.766 and −1.877. These solve a
  different problem, so they are not ranked against the table.

**SyntheticControlMethods** needs `scipy<1.11`. With current SciPy it stops with
`ValueError: 'x0' must only have one dimension`. With scipy 1.10.1 it gives
−18.374 (2.669), −0.893 (0.0756) and −1.611 (0.169). Its source (Apache-2.0)
divides each unit by its own standard deviation across predictors, instead of
each predictor by its standard deviation across units. The run confirms it: after
scaling, every unit has standard deviation 1 and the predictors do not
(`out/scm.txt`). The result therefore depends on the units the predictors are in.

**SparseSC** needs scikit-learn below 1.2. `estimate_effects(fast=True)` on the
California outcomes gives −17.575 with p = 0.103. It penalises the weights
towards 1/n, so it is another estimator. `fast=False` stopped with
`cdl_search() got an unexpected keyword argument 'cv_seed'`.

## 5. Synthetic difference-in-differences, California

| Package | ATT | Placebo SE, seeds 1 to 5, 200 draws |
|---|---|---|
| R `synthdid` 0.0.9 | −15.6038278560 | 10.05, 9.49, 9.65, 9.46, 9.45 |
| StatsPAI `sp.sdid` | −15.6038278560 | 10.91, 9.70, 10.42, 9.70, 10.20 |
| diff-diff `SyntheticDiD` | −15.6038278560 | 10.91, 9.70, 10.42, 9.70, 10.20 |
| synthdid-py | −15.6038278560 | 10.91, 9.70, 10.42, 9.70, 10.20 |
| azcausal `SDID` | −15.6038278560 | 9.03 with every seed |
| synthdid 0.10.1 | −15.60383 | 7.02, 9.26, 7.85, 8.89, 12.57 |
| sdid 0.5.1 | −15.6053978992 | 9.37 with every seed |
| mlsynth `SDID` | −15.6053978992 | 7.58 |
| causaltensor | −15.6143103915 | none |

CausalPy has a Bayesian version of SDID. Its posterior mean is −14.68 with a
posterior SD of 2.19, which is not a placebo standard error. The sampler reported
54 divergences (two chains, 2,000 draws, `out/causalpy_sdid.txt`).

- **Point estimate.** R `synthdid` finds the weights with a Frank-Wolfe loop
  that stops at a tolerance. Solving the same two quadratic programs to 1e-12
  gives −15.605398 (`out/sdid_optimum.txt`), which is what sdid and mlsynth
  report. The unit-weight objective is 9.35786 there and 9.37392 for R's loop.
  So the second group is the more exact optimum and the first group is the more
  exact copy of R. The gap is 0.0016 packs.
- **Placebo SE.** California is the only treated state, so there are 38
  possible placebos and no more. Their standard deviation is 9.368. A run of
  200 random draws only adds noise around that number. sdid enumerates the 38.
  R, StatsPAI, diff-diff and synthdid-py draw at random.
- **azcausal** gave one value for all five seeds, passed as `seed=` and through
  `np.random.seed`.
- **synthdid 0.10.1** accepts `n_reps=200` but its source (MIT) always draws 50,
  so its SE is noisier.
- **mlsynth 1.0.0** leaves the placebo state in its own donor pool. All 38 of
  its placebo effects match a fit with that state left in, and one matches a fit
  with it removed (`out/mlsynth_placebo.txt`). Its SE is too small here for that
  reason: 7.58 instead of 9.37.

## 6. Placebo test, ridge augmentation, intervals, factor model

Logs: `out/r_extra.txt` and `out/extra.txt`.

**In-space placebo test** (California, outcomes only, post/pre RMSPE ratio).
StatsPAI, mlsynth, diff-diff, pysyncon, augsynth-py and causaltensor all give
3/39 = 0.077.
Missouri and Virginia rank above California. The rank is the same whether
California stays in the placebo donor pools or not.

**Ridge-augmented synthetic control** (California, outcomes only unless noted).

| | λ by cross-validation | λ = 100 | λ = 1000 | λ = 1000, unit intercept | λ = 1000, four covariates |
|---|---|---|---|---|---|
| R `augsynth` 0.2.0 | −15.9526 (λ = 429.8) | −14.3433 | −16.7558 | −10.8926 | −12.4428 |
| StatsPAI `sp.augsynth` | −15.9526 (λ = 429.8) | −14.3433 | −16.7558 | −10.8926 | −12.4428 |
| pysyncon `AugSynth` | −15.9526 (λ = 429.8) | −14.3434 | −16.7559 | no option | −12.4439 |
| mlsynth `augment="ridge"` | −15.9526 | −14.3433 | −16.7558 | no option | −11.6050 |
| augsynth-py `AugSynth` | −12.3748 (λ = 0.013) | −14.3434 | −16.7558 | −10.8926 | no covariates |

- augsynth-py picks the λ with the smallest cross-validation error from its own
  grid, and here that is the lowest value on the grid. The others follow R's
  one-standard-error rule. Its default also adds a unit intercept, which gives
  −14.890.
- mlsynth averages the covariates over the years in which all four are observed
  (1984 to 1988 here, because beer starts in 1984). R and StatsPAI average each
  covariate over the years it has. Passing those averages to mlsynth as constant
  columns gives −12.4428.

**Prediction intervals** (West Germany, simplex weights, sub-Gaussian bounds,
5% + 5%, 1,000 simulations, three seeds).

| | Effect in 1991 | Effect in 2003 | Mean width |
|---|---|---|---|
| R `scpi` 4.0.1 | [−0.72, 1.32] | [−5.34, −1.15] | 3.35, 3.37, 3.32 |
| StatsPAI `sp.scpi` | [−0.66, 1.31] | [−5.31, −1.27] | 3.25, 3.25, 3.16 |
| scpi_pkg 4.0.0 | [−0.67, 1.33] | [−5.92, −0.68] | 3.79, 3.84, 3.81 |
| mlsynth, `inference="scpi"` | [−0.68, 1.26] | [−5.84, −0.67] | 3.68, 3.62, 3.62 |

The intervals shown are those of seed 1. We did not find the cause of these
differences. Two diagnostics differ. The tuning value ρ is 0.0774 in R and
0.0716 in StatsPAI and scpi_pkg. The variance of the out-of-sample error for
1991, 1995, 2001 and 2003 is 0.029, 0.059, 0.056 and 0.0006 in R and StatsPAI,
and 0.029, 1.40, 19832 and 480 in scpi_pkg.

**Interactive fixed effects** (`gsynth`, California, two-way, fixed number of
factors). R `gsynth` 1.4.0 and `sp.gsynth` agree to all six decimals printed:
−13.891223 with one factor, −0.404207 with two, −1.872775 with three. The
estimate depends strongly on the number of factors here. R's cross-validation
picks one. mlsynth, causaltensor and diff-diff have related factor or
matrix-completion estimators that we did not run.

## 7. Features

From the documentation, help text and signatures of the tested versions. A dash
means "not found there", which does not prove that the package cannot do it. We
did not run every option. Links are in section 1.

| | Classic SC with predictors | SDID | Ridge-augmented | scpi-type intervals | Conformal | Several treated units |
|---|---|---|---|---|---|---|
| pysyncon | `Synth` | — | `AugSynth` | — | `confidence_interval` | — |
| scpi_pkg | `scdata(features=)`, no V search | — | — | `scpi` | — | `scdataMulti`, staggered |
| mlsynth | `VanillaSC` | `SDID` | `augment="ridge"` | `inference="scpi"` | `inference="conformal"` | `PPSCM`, `SSC`, `SDID`, staggered |
| diff-diff | `SyntheticControl` | `SyntheticDiD` | — | — | `conformal_test` | `SyntheticDiD`, one date |
| StatsPAI | `sp.synth` | `sp.sdid` | `sp.augsynth` | `sp.scpi` | `sp.conformal_synth` | `sp.staggered_synth`, `sp.sdid(treat=)`, staggered |
| CausalPy | — | `SyntheticDifferenceInDifferences`, Bayesian | — | — | — | `treated_units=`, one date |
| augsynth-py | — | — | `AugSynth` | — | `conformal_test` | averaged into one, one date |
| causaltensor | `X=`, another rule | `SDIDPanelSolver` | — | — | — | staggered |

In-space placebo tests: pysyncon (`PlaceboTest`), mlsynth (`inference="placebo"`),
diff-diff (`in_space_placebo`), StatsPAI (`placebo=`), CausalPy
(`checks.PlaceboInSpace`), augsynth-py (`placebo_in_space`) and causaltensor
(`pval=True`). We ran all but the CausalPy one. We found none in the scpi_pkg
documentation.

SDID-only packages: synthdid-py and synthdid have placebo, bootstrap and
jackknife errors, covariates and staggered adoption. azcausal has the three
errors. sdid has the placebo error. diff-diff and StatsPAI also have the three
errors and covariates.

How each package shows that its numbers are right:

- [pysyncon](https://github.com/sdfordham/pysyncon#readme): notebooks that
  reproduce published papers, checked in continuous integration on one pinned
  environment.
- [scpi_pkg](https://nppackages.github.io/scpi/): the authors of the method
  maintain the Python, R and Stata versions.
- [mlsynth](https://mlsynth.readthedocs.io/en/latest/validation.html):
  benchmark cases against published numbers and reference code, in the
  repository.
- [diff-diff](https://github.com/igerber/diff-diff/blob/main/METHODOLOGY_REVIEW.md):
  a review document, with R `synthdid` as the target for SDID.
- StatsPAI: stored R and Stata results in the test suite.
  `sp.parity_status("synth")` shows them.
- [augsynth-py](https://pypi.org/project/augsynth-py/): a validation suite that
  calls R `augsynth`, `Synth` and `SCtools`.
- [sdid](https://pypi.org/project/sdid/) and
  [synthdid-py](https://pypi.org/project/synthdid-py/): the California numbers
  against R `synthdid`, in the README.
- [azcausal](https://github.com/amazon-science/azcausal) and
  [synthdid](https://github.com/d2cml-ai/synthdid.py) say they follow the R code.
- [CausalPy](https://causalpy.readthedocs.io/en/stable/) is not a port.

## 8. Not compared

- Stata. `synth`, `synth2`, `allsynth` and `sdid` were not run.
- Predictors in scpi_pkg, and penalised, robust or distributional synthetic
  control in any package.
- Several treated units and staggered adoption.
- Conformal intervals, and bootstrap and jackknife errors for SDID.
- Covariates in SDID.
- Speed. The machine was busy.

## 9. Reproduce

```bash
sh setup.sh /path/to/work      # environments, private R library, data
sh run_all.sh /path/to/work    # every script; raw logs go to out/
```

Python 3.10, 3.11 and 3.12, uv, git and R are needed. The work folder can be
deleted afterwards.
