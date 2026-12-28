---
description: Which Python package for instrumental variables, 2SLS and weak-instrument diagnostics? We ran linearmodels, pyfixest, hdfe-stream, ivmodels, statsmodels, spreg and StatsPAI on the same data and checked them against R.
---

# IV and 2SLS in Python: which package?

**Short answer.** For the 2SLS coefficient and its classical standard error,
any of the seven packages below will do. They all return the same number as R.
They differ in what comes after the coefficient. **linearmodels** is the
established choice for the classic toolkit (2SLS, LIML, GMM, CUE, jackknife IV
and over-identification tests). **pyfixest** is a good fit for a fixest-style
workflow with fixed effects, but its effective F is wrong in 0.70.1 when the
model has controls and several instruments. **hdfe-stream** prints a full set
of weak-instrument statistics and reads data larger than memory. **ivmodels**
is the specialist for weak-instrument-robust tests. **StatsPAI** has 2SLS,
LIML, the effective F and the Anderson–Rubin and CLR intervals in one API, with
fixed effects. It is slower than pyfixest without fixed effects, and it has no
one-line CUE. Avoid the `IV2SLS` class in the statsmodels `sandbox` for
clustered errors.

## How this comparison was made

- **Data.** Card's (1995) returns-to-schooling extract (3,010 men), with one
  instrument (`nearc4`) and with two (`nearc2` and `nearc4`). For fixed
  effects, the China-shock panel of Autor, Dorn and Hanson (2013), with 722
  commuting zones, two periods and errors clustered by 48 states.
- **Specification.** The same model and the same small-sample correction in
  every package. Defaults differ, and the table under "Defaults to set" lists
  them.
- **Versions.** linearmodels 7.1, pyfixest 0.70.1, hdfe-stream 0.13.4,
  ivmodels 0.10.0, statsmodels 0.15.0, spreg 1.9.2, StatsPAI 1.67.0, on Python
  3.12. The references are R ivreg 0.6.7, fixest 0.14.0, ivmodel 1.9.1 and
  ivDiag 1.0.9. Everything was run on 2026-12-27, and StatsPAI
  again on 2026-12-29 with 1.67.0.
- **Reproduce.** The scripts, raw logs and the full report are in
  [`benchmarks/iv_packages/`](https://github.com/brycewang-stanford/StatsPAI/tree/main/benchmarks/iv_packages).

We maintain StatsPAI. If a cell below is wrong or out of date, please
[open an issue](https://github.com/brycewang-stanford/StatsPAI/issues).

## Result: same estimates, two exceptions

Card data, effect of schooling on log wages, two instruments.

| | 2SLS (classical SE) | HC1 SE | LIML (SE) | First-stage F, HC1 | Effective F |
| --- | --- | --- | --- | --- | --- |
| R (reference) | 0.1608 (0.0486) | 0.0486 | 0.1746 (0.0538) | 9.72 | 9.64 |
| linearmodels | 0.1608 (0.0486) | 0.0486 | 0.1746 (0.0538) | 9.72 | — |
| pyfixest | 0.1608 (0.0486) | 0.0486 | — | 9.72 | **15.49** |
| hdfe-stream | 0.1608 (0.0486) | 0.0486 | — | 9.72 | 9.64 |
| ivmodels | 0.1608 (0.0486) | — | 0.1746 (0.0538) | — | — |
| statsmodels | 0.1608 (0.0486) | error | — | — | — |
| spreg | 0.1608 (0.0486) | 0.0486 | — | — | — |
| StatsPAI | 0.1608 (0.0486) | 0.0486 | 0.1746 (0.0538) | 9.72 | 9.64 |

China-shock data, effect of import exposure on manufacturing employment, with
census-division and period fixed effects, not weighted.

| | 2SLS | Clustered SE | First-stage F, clustered |
| --- | --- | --- | --- |
| R `fixest` (reference) | −0.3239 | 0.1181 | 17.10 |
| linearmodels (dummies) | −0.3239 | 0.1181 | 17.10 |
| pyfixest | −0.3239 | 0.1181 | 17.10 |
| hdfe-stream | −0.3239 | 0.1181 | 17.10 |
| statsmodels (dummies) | −0.3239 | **0.3391** | — |
| StatsPAI | −0.3239 | 0.1181 | 17.10 |

Outside the bold cells, every number agrees with R to a relative gap of about
1e-9 or less. The four packages that take weights also agree with R on the
population-weighted version.

- **pyfixest's effective F.** The value should be 9.64. R ivDiag 1.0.9, Stata's
  `weakivtest`, hdfe-stream and StatsPAI all give it. pyfixest does not remove
  the controls from the instruments first. The error disappears with a single
  instrument. Its maintainers have an
  [open bug report](https://github.com/py-econometrics/pyfixest/issues/1963).
  The older ivDiag 1.0.6 has the same problem.
- **statsmodels' clustered error.** The sandbox class returns 0.3391 with no
  warning. It uses the raw treatment where 2SLS needs its first-stage
  prediction. Asking it for HC1 errors raises an exception.

The StatsPAI column, run here:

```python
import statspai as sp

card = sp.datasets.card_1995()
fml = "lwage ~ (educ ~ nearc2 + nearc4) + exper + expersq + black + south + smsa"
iv = sp.ivreg(fml, data=card, robust="hc1")
liml = sp.liml(fml, data=card)
print(f"2SLS {iv.params['educ']:.4f} (HC1 SE {iv.std_errors['educ']:.4f})")
print(f"LIML {liml.params['educ']:.4f} (SE {liml.std_errors['educ']:.4f})")
```

```text
2SLS 0.1608 (HC1 SE 0.0486)
LIML 0.1746 (SE 0.0538)
```

An effective F of 9.64 is weak for two instruments, so the interval matters
more than the star. These two stay valid when the instruments are weak:

```python
weak = sp.weakrobust(card, y="lwage", endog="educ",
                     instruments=["nearc2", "nearc4"],
                     exog=["exper", "expersq", "black", "south", "smsa"])
print(f"Effective F {weak['effective_F']:.2f}")
print("AR 95% interval  [{:.4f}, {:.4f}]".format(*weak["ar_ci"]))
print("CLR 95% interval [{:.4f}, {:.4f}]".format(*weak["clr_ci"]))
```

```text
Effective F 9.64
AR 95% interval [0.0863, 0.3166]
CLR 95% interval [0.0789, 0.3368]
```

R `ivmodel` returns the same two intervals, and so does ivmodels with the
settings listed under "Defaults to set". hdfe-stream's Anderson–Rubin interval is [0.0866, 0.3159], because it uses a slightly
different large-sample form.

## Which features each package offers

"—" means we did not find it in the tested version.

| Feature | StatsPAI | linearmodels | pyfixest | hdfe-stream | ivmodels | statsmodels | spreg |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LIML, Fuller | yes | yes | — | — | yes | — | — |
| GMM for linear IV | yes, CUE only by hand | yes, with CUE | — | — | — | yes | spatial models |
| Jackknife IV | yes | yes | — | — | — | — | — |
| Absorbed fixed effects | yes | — (use dummies) | yes | yes | — | — | — |
| Several endogenous regressors | yes | yes | — | — | yes | yes | yes |
| Clustered SE, one- and two-way | yes | yes | yes | yes | — | wrong, see above | — |
| CR2, CR3 or wild cluster bootstrap | yes | — | — | — | — | — | — |
| HAC errors | yes | yes | yes | — | — | — | spatial |
| Effective F | yes | — | wrong in some models, see above | yes | — | — | — |
| Kleibergen–Paap statistic | yes | yes | — | yes | — | — | — |
| Anderson–Rubin interval | yes, also robust | — | — | yes, also robust | yes | — | — |
| CLR interval | yes | — | — | — | yes | — | — |
| Over-identification test | yes | yes | — | yes | yes | GMM class only | — |
| Endogeneity test | yes | yes | — | yes | — | yes | yes |
| Data larger than memory | — | — | — | yes | — | — | — |

The `anderson_rubin` result in linearmodels is an over-identification test for
LIML. It is not a weak-instrument-robust interval.

**DoubleML** and **EconML** answer a different question. They use machine
learning for the control variables and then estimate a partially linear or
interactive IV model. With plain OLS learners on the one-instrument Card model,
DoubleML gives 0.1318 and EconML 0.1321, next to 0.1323 for 2SLS. See
[double machine learning](double-machine-learning.md).

## Speed, evidence and agent support

| | StatsPAI | linearmodels | pyfixest | hdfe-stream | ivmodels | statsmodels | spreg |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Card, 3,010 rows, ms | 5 | 6 | 7 | 138 | 1 | 1 | 3 |
| 500,000 rows, ms | 171 | 387 | 90 | 539 | 51 | 95 | not run |
| 500,000 rows, two fixed effects, ms | 394 (`sp.feols` 160) | — | 391 | 738 | — | — | — |
| How agreement is evidenced | stored R and Stata results | tests with Stata and R numbers | tests that call R `fixest` and `ivDiag` | tests against pyfixest and dense formulas | tests against linearmodels | GMM tests against Stata `ivreg2` | tests with stored numbers |
| Agent support | MCP server, function schemas, `llms.txt` | — | `llms.txt`, agent skill | — | — | — | — |
| Licence | MIT | NCSA | MIT | MIT | BSD-3 | BSD-3 | BSD-3 |

Times are medians with two threads, one package at a time. Your machine will
give other numbers, and the calls do not do equal work. StatsPAI and hdfe-stream compute
the weak-instrument statistics inside the fit. The ivmodels time is for the
coefficient alone, and the statsmodels time is for classical errors. The first
pyfixest or hdfe-stream call in a session took close to a second. The
500,000-row file is simulated.

## Defaults to set

- **Standard errors.** linearmodels reports robust errors with no small-sample
  factor (HC0) unless you ask otherwise. Pass `debiased=True` for HC1. spreg
  divides by n, and `sig2n_k=True` switches to n − k. StatsPAI, pyfixest,
  hdfe-stream and statsmodels start from classical errors with n − k. Stata's
  `ivregress` needs the `small` option to match them, or use `small=False` in
  StatsPAI.
- **First-stage F.** With robust errors, linearmodels reports a chi-squared
  statistic, 19.49 here. Do not compare it with an F threshold before dividing
  by the number of instruments. ivmodels prints 18.91 for the same reason.
- **Anderson–Rubin critical values.** ivmodels uses the chi-squared version.
  Pass `critical_values="f"` to match R `ivmodel`.
- **ivmodels and NumPy.** With NumPy 2.5.5 the CLR interval for two instruments
  stopped with an error. With NumPy 2.3.5 it ran and matched R.
- **StatsPAI with `absorb=`.** Read the rows "KP rk Wald F" and "Olea-Pflueger
  effective F". They match `fixest`. In 1.65.0 the row "First-stage F" does not
  count the absorbed effects and comes out slightly higher, 17.22 instead of
  17.10 here. We found this while making the page, and it is fixed in
  1.66.0.
- **StatsPAI's Kleibergen K interval.** Pass `test_vcov="classic"` or
  `"robust"` to `sp.weakrobust` if you need it. The default call in 1.65.0
  reports a K interval cut off by its search grid. Release 1.66.0
  searches the whole line and lists every piece in `k_set`. The AR and CLR
  intervals on this page are not affected.

## How to choose

- **Classic IV with LIML, GMM or CUE, and a long track record**: linearmodels.
- **Regressions already in pyfixest, one instrument, fixed effects**: pyfixest.
  With several instruments and controls, take the effective F from another
  package until the bug is fixed.
- **Fixed effects on data that do not fit in memory**: hdfe-stream.
- **Weak-instrument tests as the main subject, or several endogenous
  regressors**: ivmodels, whose tests also cover one coefficient at a time.
- **Spatial models with endogenous regressors**: spreg.
- **Many controls and flexible first stages**: DoubleML or EconML.
- **IV as one step of a longer empirical workflow, weak-instrument intervals
  next to the estimate, Stata or R habits, or an AI agent doing the work**:
  StatsPAI. Check the evidence behind a function with
  `sp.parity_status("ivreg")`.

The [IV task page](iv-2sls.md) walks through the one-instrument Card example in
StatsPAI. The [IV chooser](../guides/choosing_iv_estimator.md) covers more
designs, and the [library comparison](python-econometrics-libraries.md) covers
Python econometrics beyond IV. There is a similar comparison for
[staggered DiD](staggered-did-python-packages.md).

**Learn the method.** [Chapter 20](https://brycewang-stanford.github.io/statspai-book/chapters/20-instrumental-variables.html) of the free book
*Causal Inference with AI Agents*, with code in Python, Stata and R.

---

*Run on 2026-12-27, StatsPAI on 2026-12-29, with the versions above. Package facts come from each
package's own documentation, linked in the
[full report](https://github.com/brycewang-stanford/StatsPAI/blob/main/benchmarks/iv_packages/RESULTS.md).
The StatsPAI code on this page is run by `tests/test_docs_task_pages.py`.
[Report a correction](https://github.com/brycewang-stanford/StatsPAI/issues).*
