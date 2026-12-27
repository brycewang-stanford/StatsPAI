---
description: Run synthetic control in Python on the California Proposition 99 data, with placebo inference, a gap plot and synthetic difference-in-differences that matches R synthdid and Stata sdid.
---

# Synthetic control in Python

**Short answer.** When one unit (a state, a country) is treated and a few
dozen units are not, `sp.synth(df, outcome=..., unit=..., time=...,
treated_unit=..., treatment_time=...)` builds a weighted average of the
untreated units that tracks the treated unit before treatment, and reports the
post-treatment gap, in-space placebo inference and the donor weights.
`sp.sdid` adds synthetic difference-in-differences, and `method=` on
`sp.synth` switches between about twenty variants (augmented, penalized,
conformal and others). On the California tobacco data below, `sp.sdid`
returns −15.60, the number R `synthdid` and Stata `sdid` print on the same
panel.

## When this applies

- **Estimand**: the effect on the treated unit, period by period after
  treatment and averaged over the post-period.
- **Assumption**: a weighted average of untreated units reproduces what the
  treated unit would have done without treatment. That needs a long
  pre-period that the weights fit well and donors that were not affected by
  the treatment.
- **Data**: a balanced panel with one treated unit (or a few) and a single
  treatment date. Many treated units adopting at different dates fit
  [difference-in-differences](difference-in-differences.md) better, or
  `sp.sdid` with a 0/1 `treat=` column.
- **Not the right tool** when the treated unit is outside the range of the
  donors (it has the highest or lowest outcome every year). The weights
  cannot then reproduce it, and the pre-period fit will say so.

## Install

```bash
pip install statspai
```

## 1. The synthetic control estimate

The data are the panel of Abadie, Diamond and Hainmueller (2010): cigarette
packs sold per capita in 39 U.S. states, 1970–2000. California's
Proposition 99 raised the tobacco tax from 1989. This is the real panel, the
same rows as the `smoking` data in R's `tidysynth`.

```python
import statspai as sp

df = sp.datasets.california_prop99()

sc = sp.synth(df, outcome="cigsale", unit="state", time="year",
              treated_unit="California", treatment_time=1989)
print(f"ATT {sc.estimate:.2f}, pre-period RMSE {sc.model_info['pre_treatment_rmse']:.2f}")
print(sc.model_info["weights"].round(3).to_string(index=False))
```

```text
ATT -19.51, pre-period RMSE 1.66
unit weight
Utah 0.394
Montana 0.232
Nevada 0.205
Connecticut 0.109
...
```

After 1989 California sold about 19.5 fewer packs per person per year than
its synthetic control. Without predictors, the weights match the 19
pre-treatment outcomes by least squares on the simplex. That problem has one
solution, and StatsPAI checks it (`model_info["weight_solution_nonunique"]`
is `False`).

## 2. Placebo inference and the plot

`sp.synth` reruns the method with each of the 38 donor states as if it had
been treated, and ranks California's post/pre RMSPE ratio among the 39.

```python
print(f"placebo p-value {sc.pvalue:.3f} = {round(sc.pvalue * 39)}/39")
lo, hi = sc.ci
print(f"95% interval from inverting the placebo test [{lo:.1f}, {hi:.1f}]")
sc.plot()
```

```text
placebo p-value 0.077 = 3/39
95% interval from inverting the placebo test [-58.6, 19.6]
```

California ranks third: two placebo states (Missouri and Virginia) have a
larger ratio because their pre-period fit is very tight. So with these
outcome-only weights the placebo test does not reject at 5%. The interval
is the set of constant effects the same rank test does not reject (Firpo and
Possebom 2018), so it is not symmetric around the estimate. `sc.plot()`
draws California against its synthetic control.

## 3. Synthetic difference-in-differences

`sp.sdid` reweights both units and pre-periods and allows a level difference
between California and its synthetic control.

```python
sd = sp.sdid(df, outcome="cigsale", unit="state", time="year",
             treated_unit="California", treatment_time=1989, seed=0)
print(f"SDID {sd.estimate:.2f} (placebo SE {sd.se:.1f})")
for m in ["sc", "did"]:
    r = sp.sdid(df, outcome="cigsale", unit="state", time="year",
                treated_unit="California", treatment_time=1989, method=m, seed=0)
    print(f"{m:4s} {r.estimate:.2f}")
```

```text
SDID -15.60 (placebo SE 10.3)
sc -19.62
did -27.35
```

These three point estimates are the ones R `synthdid` 0.0.9 and Stata `sdid`
report on this panel. `method="sc"` uses the `synthdid` weight solver, so it
is close to, but not identical with, `sp.synth` above. The placebo standard
error is random (200 placebo draws), so it changes a little with `seed`.

## What these numbers have been checked against

- `sp.sdid` on this panel: −15.6038278727 from R
  `synthdid::synthdid_estimate` (synthdid 0.0.9, its own
  `california_prop99` data), matched to a relative 1e-8, and the in-time
  placebo (−1.667) to 1e-6
  (`tests/reference_parity/test_oct2026_fourth_pass.py`). Stata `sdid`
  prints −15.60383, −19.61966 and −27.34911 for `method(sdid)`,
  `method(sc)` and `method(did)` in a textbook log that StatsPAI replays
  (`tests/external_parity/test_clarke_microeconometrics_logs.py`).
- `sp.synth` with its default (outcome-only) weights: on the Basque panel
  used in the test suite, the estimate matches R `Synth` to 1e-9, the 16
  placebo effects to the precision R's solver reaches, and the placebo
  standard deviation to 1e-6
  (`tests/reference_parity/test_synth_basque_equal_v_parity.py`). That panel
  is a simulated replica, so this checks the solver, not a published
  number. `sp.parity_status("synth")` lists the rest.
- With predictors (`special_predictors=`), the classic estimator searches
  over predictor weights, a non-convex problem. StatsPAI, R `Synth` and
  Stata `synth` can stop at different local optima, so their donor weights
  differ even on the same data. StatsPAI records these cases rather than
  claiming agreement (see the [synthetic control guide](../guides/synth.md)).
  Pass `v_search="global"` with predictors. It found the same best fit as R
  `MSCMT` on the California, Basque and German data, while the default search
  stopped early on the first two
  ([comparison](synthetic-control-python-packages.md)).

## Check before you report

- **Pre-period fit.** Look at `model_info["pre_treatment_rmse"]` and the
  plot before reading the gap. A poor fit makes the post-period gap
  uninterpretable.
- **Specification.** Outcome-only weights and the Abadie–Diamond–Hainmueller
  predictor recipe give different weights here. Report which one you used,
  and if you use predictors, say which predictor-weight rule (`v_method=`).
- **Placebos with bad fit.** Placebo states whose own pre-period fit is poor
  inflate or deflate the rank test. `sp.synth_loo` drops one donor at a time;
  `sp.synth_compare` runs several methods side by side.
- **Alternatives.** Augmented SC (`sp.augsynth`) corrects the fit with an
  outcome model. Prediction intervals in the style of `scpi` come from
  `sp.scpi`.

## Stata and R equivalents

| Task | Stata | R | StatsPAI |
| --- | --- | --- | --- |
| Classic SC | `synth` (SSC) | `Synth::synth()`, `tidysynth` | `sp.synth()` |
| Placebo runs and p-values | `synth_runner` (GitHub, needs `synth`) | `tidysynth`: `generate_placebos = TRUE`, `grab_significance()` | `sp.synth()` (default) |
| Synthetic DiD | `sdid` (SSC) | `synthdid::synthdid_estimate()` (GitHub) | `sp.sdid()` |
| Augmented SC | | `augsynth::augsynth()` (GitHub) | `sp.augsynth()` |
| Prediction intervals | `scpi` (GitHub, runs Python) | `scpi` (CRAN) | `sp.scpi()` |

Check the evidence for any of these with `sp.parity_status("sdid")`.

## Other Python options

Checked on 2026-12-18 against each package's PyPI page and README. Methods
are those the package's own documentation lists.

| Package | Version (date) | Licence | What its documentation lists |
| --- | --- | --- | --- |
| [pysyncon](https://github.com/sdfordham/pysyncon) | 1.7.1 (2026-12-20) | MIT | Synth, robust, augmented and penalized SC; placebo tests and confidence intervals. Aims to reconcile with R `Synth` and `augsynth`, with notebooks reproducing published examples. |
| [scpi_pkg](https://nppackages.github.io/scpi/) | 4.0.0 (2026-06-02) | GPL-3.0 | Estimation and prediction intervals for SC with one or many treated units and staggered adoption, from the authors of the method. Same package exists for R and Stata. |
| [mlsynth](https://github.com/jgreathouse9/mlsynth) | 1.0.0 (2026-06-20) | MIT | 46 estimator classes (vanilla SC, panel data approaches, factor models, SDID, proximal SC, experimental design) behind one config interface. The README recommends installing from GitHub. |
| [CausalPy](https://github.com/pymc-labs/CausalPy) | 0.9.0 (2026-07-28) | Apache-2.0 | Bayesian synthetic control through PyMC, alongside DiD, RD and interrupted time series. |
| [synthdid](https://github.com/d2cml-ai/synthdid.py) | 0.10.1 (2024-06-27) | MIT (licence field) | SDID with placebo, bootstrap and jackknife SEs, covariates and staggered adoption, following the R and Stata code. |
| [azcausal](https://github.com/amazon-science/azcausal) | 0.2.5 (2026-04-30) | Apache-2.0 | DiD and SDID, with placebo, bootstrap and jackknife errors. |
| [SyntheticControlMethods](https://github.com/OscarEngelbrektson/SyntheticControlMethods) | 1.1.17 (2021-10-07) | Apache-2.0 | Classic and penalized SC, in-time and in-space placebos, plots. No release since 2021. |

scpi_pkg comes from the authors of its method. pysyncon stays close to R
`Synth` and `augsynth` in what it computes, but its default predictor search
often stops early. StatsPAI's case is
breadth and one interface: SC, SDID, augmented SC, prediction intervals and
the rest share one result object, and the checks above say which numbers
agree with R or Stata. We ran the packages on the same data in
[synthetic control: which package?](synthetic-control-python-packages.md). See also the
[library comparison](python-econometrics-libraries.md).

**Learn the method.** [Chapter 25](https://brycewang-stanford.github.io/statspai-book/chapters/25-synthetic-control.html) of the free book
*Causal Inference with AI Agents*, with code in Python, Stata and R.

---

*Tested with StatsPAI 1.56.1 on 2026-12-18. The code and numbers on this page
are run by `tests/test_docs_task_pages.py`.
[Report a problem](https://github.com/brycewang-stanford/StatsPAI/issues).*
