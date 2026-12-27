---
description: Which Python package for regression discontinuity? We ran rdrobust, diff-diff, rdrobust-rust, StataFlow, StatsPAI, DoubleML RDFlex, rdhonest, CausalPy and rdd on the same data and checked them against R rdrobust.
---

# Regression discontinuity in Python: which package?

**Short answer.** For the standard robust bias-corrected estimate, five Python
packages give the same number as R `rdrobust` on the U.S. Senate data. We ran
them on 2026-12-27. **rdrobust** is the official port, written by the authors
of the method, and it gets new fixes first. Its sister packages add the density
test, local randomization, power, several cutoffs and boundary designs.
**diff-diff** covers sharp and fuzzy designs, the density test and RD plots
under an MIT licence, without clustering or kink designs. **rdrobust-rust** is
the fastest here for a single sharp fit on a small file. **StatsPAI** has all
of these designs, plus honest intervals, in one MIT-licensed package with an
MCP server for AI agents. By default it follows R `rdrobust` 4.0.0, not the
newest release. **DoubleML** is the better choice for machine-learning
covariate adjustment. **CausalPy** fits a Bayesian regression and leaves the
bandwidth to you.

## How this comparison was made

- **Data.** U.S. Senate elections (1,390 races, 1,297 with an outcome, sharp),
  as shipped by StatsPAI. The retirement-consumption data from the
  `rdhonest` package (30,006 Italian households, fuzzy, age in whole years).
  Two more checks, one with covariates and one with standard errors clustered
  by state, use the Senate file inside the `rdrobust` package.
- **Specification.** Local linear fit, quadratic bias correction, triangular
  kernel, MSE-optimal bandwidth (`mserd`), nearest-neighbour variance,
  mass-point adjustment. These are the defaults of R `rdrobust`.
- **Versions.** rdrobust 2.1.4, rddensity 3.0.1, rdlocrand 3.0.1, rdpower
  2.0.1, diff-diff 4.3.0, rdrobust-rust 0.1.1, StataFlow 1.4.0, StatsPAI
  1.65.0, DoubleML 0.11.5, rdhonest 0.0.1, CausalPy 0.9.0, rdd 0.0.3, DoWhy
  0.14, on Python 3.12. The reference is R rdrobust 4.1.4, rddensity 3.0 and RDHonest
  1.0.3. We also ran R rdrobust 4.0.0, because three packages target it.
- **Reproduce.** The scripts, raw logs and the full report are in
  [`benchmarks/rd_packages/`](https://github.com/brycewang-stanford/StatsPAI/tree/main/benchmarks/rd_packages).
  `sh setup.sh` then `sh run_all.sh` re-runs every package and R.

We maintain StatsPAI. If a cell below is wrong or out of date, please
[open an issue](https://github.com/brycewang-stanford/StatsPAI/issues).

## Result: the same number from five packages

| Package | Senate, sharp: estimate (SE) | robust 95% CI | Retirement, fuzzy: estimate (SE) | robust 95% CI |
| --- | --- | --- | --- | --- |
| R `rdrobust` 4.1.4 (reference) | 7.4141 (1.4587) | [4.0937, 10.9193] | −0.2270 (0.1346) | [−0.5166, 0.0385] |
| rdrobust 2.1.4 | 7.4141 (1.4587) | [4.0937, 10.9193] | −0.2270 (0.1346) | [−0.5166, 0.0385] |
| diff-diff 4.3.0 | 7.4141 (1.4587) | [4.0937, 10.9193] | −0.2270 (0.1346) | [−0.5166, 0.0385] |
| rdrobust-rust 0.1.1 | 7.4141 (1.4587) | [4.0937, 10.9193] | −0.2270 (0.1346) | [−0.5166, 0.0385] |
| StatsPAI 1.65.0 | 7.4141 (1.4587) | [4.0937, 10.9193] | −0.2270 (0.1346) | [−0.5166, 0.0385] |
| StataFlow 1.4.0 | 7.4141 (1.4587) | [4.0937, 10.9193] | needs a given bandwidth | |

The estimate is the conventional one and the interval is the robust
bias-corrected one, as `rdrobust` prints them. The bandwidth on Senate is
h = 17.754 and b = 28.028 in every row.

Past the digits shown, the packages fall into two groups. rdrobust 2.1.4 agrees
with R 4.1.4 to about 1e-12 on Senate. StatsPAI, diff-diff, rdrobust-rust and
StataFlow agree with R 4.0.0 to about 1e-12, and with R 4.1.4 to about 6e-8.
The bandwidth step changed slightly between those releases.
`sp.rdrobust(..., rdrobust_version="4.1.1")` switches StatsPAI to the newer
rule.

The StatsPAI row, run here:

```python
import statspai as sp

senate = sp.datasets.lee_2008_senate()
rd = sp.rdrobust(senate, y="y", x="x", c=0)
conv, robust = rd.model_info["conventional"], rd.model_info["robust"]
print(f"h {rd.model_info['bandwidth_h']:.3f}  estimate {conv['estimate']:.4f}  SE {conv['se']:.4f}")
print(f"robust CI {robust['ci'][0]:.4f} to {robust['ci'][1]:.4f}")

dens = sp.rddensity(senate, x="x", c=0)
print(f"density test T {dens.estimate:.4f}  p {dens.pvalue:.4f}")
```

```text
h 17.754 estimate 7.4141 SE 1.4587
robust CI 4.0937 to 10.9193
density test T -0.8753 p 0.3814
```

rddensity, diff-diff and R `rddensity` 3.0 give the same density test.

## Where the numbers differ

- **Clustered and HC1 standard errors.** The 21 December 2026 release of
  rdrobust (R 4.1.4, Python 2.1.3) corrected the conventional standard error
  for `vce="hc1"` and for clustering when the bias bandwidth is wider than the
  main one. On Senate, clustered by state, it is 1.5347 in rdrobust 2.1.4 and
  1.5339 in StatsPAI and rdrobust-rust. The robust standard error is 1.7959 in
  all of them, so the robust interval does not change. The StatsPAI release
  after 1.65.1 adds the corrected rule as `rdrobust_version="4.1.4"`.
- **StataFlow** gives a robust standard error of 1.7939 with
  `vce="cluster"`, where R has 1.7959. With covariates its bandwidth
  differs from R in the fifth digit. Its documentation lists these gaps.
- **Honest intervals.** R `RDHonest` gives 8.030 with a 95% interval of
  [3.820, 12.240]. StatsPAI `sp.rd_honest` gives the same. Python rdhonest
  0.0.1 gives 8.026 and [3.815, 12.236], because it picks a bandwidth of 9.863
  instead of 9.844. With the same bandwidth all three agree. In rdhonest 0.0.1
  the fuzzy design stopped with an error under the default variance and ran
  with `se_method="EHW"`.
- **Machine-learning covariate adjustment.** On the 1,108 Senate races with
  three covariates, the robust standard error is 1.75 without covariates and
  1.66 with the linear adjustment in `rdrobust`. With a random forest, averaged
  over ten sample splits, DoubleML gives 1.73 and StatsPAI `sp.rd_flex` gives
  1.98. The default learner of `sp.rd_flex` (gradient boosting) gives 2.22.
  RDFlex fits the learner near the cutoff. `sp.rd_flex` fits it on all the
  data, and here that made the interval wider than no adjustment.
- **CausalPy** uses the whole sample unless you set `bandwidth=`. Its posterior
  mean is 6.04 on all the data and 7.06 within 17.75 points of the cutoff.
- **rdd** 0.0.3 forces one slope on both sides of the cutoff by default. With
  its own bandwidth of 7.55 it gives 7.96 (1.99). It has had no release since
  2019.
- **DoWhy** 0.14 has an RD option that uses the score as an instrument inside
  a window you choose. It fits no slope, so it is a different estimator. On
  Senate it gives 12.45 within 17.75 points and 7.21 within 5 points.

## Which designs each package offers

"Yes" means a documented option or function in the tested version. The first
column is the rdpackages family, with the package name where it is not
`rdrobust`.

| | rdpackages | StatsPAI | diff-diff | rdrobust-rust | StataFlow | DoubleML | rdhonest | CausalPy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Sharp | yes | yes | yes | yes | yes | yes | yes | yes |
| Fuzzy | yes | yes | yes | yes | with a given bandwidth | yes | yes, `se_method="EHW"` | — |
| Kink | yes | yes | — | yes | — | `deriv=1` | — | yes |
| Automatic bandwidth | yes | yes | yes | yes | yes | yes | yes | — |
| Covariates | yes | yes | yes | yes | yes | machine learning | yes | in the formula |
| Clustered SE | yes | yes | — | yes | yes | — | yes | — |
| Mass points or discrete score | yes | yes | yes | yes | yes | via rdrobust | yes | — |
| RD plot | yes | yes | yes | numbers only | yes | — | binned scatter | yes |
| Density test | `rddensity` | yes | yes | — | — | — | — | histogram check |
| Local randomization | `rdlocrand` | yes | — | — | — | — | — | — |
| Honest intervals | — | yes | — | — | — | — | yes | — |
| Power and sample size | `rdpower` | yes | — | — | — | — | — | — |
| Several cutoffs or scores | `rdmulti` | yes | — | one fit per cutoff | — | — | — | — |
| Boundary (two-dimensional) | `rd2d` | yes | — | — | — | — | — | — |
| Bayesian estimate | — | yes | — | — | — | — | — | yes |

For local randomization and power we ran both sides. In a window of ±0.75
points, `rdlocrand` and `sp.rdrandinf` both give 9.6895. Power against an
effect of 5 points is 0.819 in R `rdpower`, Python `rdpower` and `sp.rdpower`.
We did not compare the several-cutoff, boundary and Bayesian functions here.

`lddtest` offers McCrary-type density tests and `insurance-rdd` wraps the
rdpackages for insurance pricing. Neither fits a different RD estimator for
general use.

## Speed

Median time in milliseconds, two runs. **The machine was not idle**, so read
these as orders of magnitude.

| | Senate, sharp (1,297 rows) | Simulated, sharp (100,000 rows) | Mortgages, fuzzy (214,144 rows, 84 distinct scores) |
| --- | --- | --- | --- |
| rdrobust with numba | 3–7 | 68–96 | 2,300–2,700 |
| rdrobust without numba | 32–34 | 1,400–1,500 | about 150,000 |
| rdrobust-rust | 1 | 78–82 | 3,800–4,000 |
| StatsPAI, default call | 16–18 | 260–270 | 260–280 |
| StatsPAI, `manipulation_test=False` | 7 | 150–180 | 150–190 |
| diff-diff | 40–41 | 2,500 | 4,800–5,200 |
| StataFlow | 66–67 | 3,300–3,400 | — |
| R `rdrobust` 4.1.4 | 22–23 | 1,200 | 13,000 |

`pip install rdrobust` does not install numba. Use
`pip install "rdrobust[speed]"`. The first call then takes about 0.1 seconds
longer while it compiles. StatsPAI runs a density test inside every default
`sp.rdrobust` call, which costs part of its time. It is slower than rdrobust
with numba and rdrobust-rust on a continuous score, and faster when the score
has many ties.

## Evidence, agent support and licence

| | How agreement with R or Stata is shown | Agent support | Licence |
| --- | --- | --- | --- |
| rdpackages | same authors as the R and Stata versions; the changelog records a three-language audit | — | GPL-3.0 |
| StatsPAI | frozen R and Stata results in its test suite | MCP server, function schemas, `llms.txt` | MIT |
| diff-diff | stored results from R `rdrobust` 4.0.0 and `rddensity` 3.0 | LLM guides, `llms.txt` | MIT |
| rdrobust-rust | 123 fixtures made with R, and a Stata comparison | — | GPL-3.0 |
| StataFlow | comparisons with Stata 17, with a list of known gaps | — | MIT |
| DoubleML | calls `rdrobust` for the final step | — | BSD-3-Clause |
| rdhonest | port of R `RDHonest` | — | GPL-3.0 |
| CausalPy | not a port | agent skills | Apache-2.0 |

## Defaults to set

- **Which estimate you quote.** `rdrobust` prints the conventional estimate
  (7.41) with the robust interval. StatsPAI `.estimate` and diff-diff `.att`
  hold the bias-corrected one (7.51). Both packages store the other as well.
- **StatsPAI** follows R 4.0.0. Pass `rdrobust_version="4.1.1"` for the newer
  bandwidth rule. From the release after 1.65.1, `rdrobust_version="4.1.4"`
  also has the December 2026 change to conventional HC1 and clustered standard
  errors.
- **Missing values.** rdrobust, StatsPAI, diff-diff and StataFlow drop the 93
  races without an outcome. StatsPAI and diff-diff say so in a warning.
  rdrobust-rust and rdhonest stop with an error.
- **CausalPy** needs `bandwidth=`, and `x:treated` in the formula if you want
  separate slopes.
- **rdd** needs `equation=` for separate slopes.
- **Local randomization** p-values depend on the random seed, which differs
  across packages.

## How to choose

- **You want the reference implementation, or the newest fixes**: rdrobust with
  the numba extra, plus rddensity.
- **You need an MIT licence and a sharp or fuzzy design without clustering**:
  diff-diff. StatsPAI if you also need clustering, a kink design or honest
  intervals.
- **Thousands of small sharp fits**: rdrobust-rust.
- **Many covariates and a machine-learning adjustment**: DoubleML `RDFlex`.
- **A Bayesian model you want to write yourself**: CausalPy.
- **RD as one step of a larger empirical workflow, Stata or R habits, or an AI
  agent doing the analysis**: StatsPAI. Check the evidence behind any function
  with `sp.parity_status("rdrobust")`.

The [RD task page](regression-discontinuity.md) walks through a full analysis
in StatsPAI. The [RD chooser](../guides/choosing_rd_estimator.md) helps you
pick the estimator, and the
[library comparison](python-econometrics-libraries.md) covers Python
econometrics beyond RD.

**Learn the method.** [Chapter 21](https://brycewang-stanford.github.io/statspai-book/chapters/21-regression-discontinuity.html) of the free book
*Causal Inference with AI Agents*, with code in Python, Stata and R.

---

*Run on 2026-12-27 with the versions above. Package facts come from each
package's own documentation, linked in the
[full report](https://github.com/brycewang-stanford/StatsPAI/blob/main/benchmarks/rd_packages/RESULTS.md).
The StatsPAI code on this page is run by `tests/test_docs_task_pages.py`.
[Report a correction](https://github.com/brycewang-stanford/StatsPAI/issues).*
