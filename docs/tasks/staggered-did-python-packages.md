---
description: Which Python package for staggered difference-in-differences? We ran Callaway-Sant'Anna in diff-diff, csdid, differences, moderndid, diff-stream and StatsPAI on the same data. All six match R did; they differ in coverage, speed and agent support.
---

# Staggered DiD in Python: which package?

**Short answer.** Six Python packages implement the Callaway–Sant'Anna
estimator, and on the same data they all return the same number as R `did`,
to machine precision. We ran them on 2026-12-18. So choose by what else you
need. **diff-diff** is the fastest here and covers most modern DiD
estimators. **pyfixest** fits a fixest-style workflow and offers Gardner's
`did2s`, a saturated event study and local projections, but no
Callaway–Sant'Anna. **csdid** is the closest port of R `did` and Stata
`csdid`. **moderndid** adds GPU and Spark backends. **diff-stream** reads
Parquet larger than memory. **StatsPAI** puts the DiD estimators next to IV,
RD, synthetic control and DML in one API. It keeps frozen R and Stata
reference results for each estimator and gives AI agents an MCP server. It is
slower than diff-diff on small panels.

## How this comparison was made

- **Data.** The castle-doctrine panel (50 U.S. states, 2000–2010, staggered
  adoption) and the original `mpdta` panel from R `did` (500 counties,
  2003–2007).
- **Specification.** ATT(g,t) with never-treated controls, no covariates,
  doubly robust, varying base period, then the simple aggregation with
  analytic (influence-function) standard errors. Defaults that differ from R
  were set explicitly. The table under "Defaults to set" lists them.
- **Versions.** diff-diff 4.1.0, csdid 0.4.5, differences 0.3.0,
  moderndid 0.4.1, diff-stream 0.3.0, pyfixest 0.70.1, StatsPAI 1.56.1,
  R did 2.5.1, on Python 3.12 (moderndid 0.4.1 needs 3.12 or later).
- **Reproduce.** The scripts, raw logs and the full report are in
  [`benchmarks/staggered_did_packages/`](https://github.com/brycewang-stanford/StatsPAI/tree/main/benchmarks/staggered_did_packages).
  `sh setup.sh` then `sh run_all.sh` re-runs every package and R.

If a cell below is wrong or out of date, please
[open an issue](https://github.com/brycewang-stanford/StatsPAI/issues).

## Result: the same number everywhere

| Package | castle ATT (SE) | mpdta ATT (SE) |
| --- | --- | --- |
| R `did` 2.5.1 (reference) | 0.1104 (0.0387) | −0.0400 (0.0120) |
| diff-diff 4.1.0 | 0.1104 (0.0387) | −0.0400 (0.0120) |
| csdid 0.4.5 | 0.1104 (0.0387) | −0.0400 (0.0120) |
| differences 0.3.0 | 0.1104 (0.0387) | −0.0400 (0.0120) |
| moderndid 0.4.1 | 0.1104 (0.0387) | −0.0400 (0.0120) |
| diff-stream 0.3.0 | 0.1104 (0.0387) | −0.0400 (0.0120) |
| StatsPAI 1.56.1 | 0.1104 (0.0387) | −0.0400 (0.0120) |
| pyfixest 0.70.1 | no Callaway–Sant'Anna estimator | |

The six Python results agree with each other to about 1e-15. They agree with
R to the ten decimals R printed. On this specification no package is more
accurate than another.

The StatsPAI row, run here:

```python
import statspai as sp

df = sp.datasets.castle_doctrine(event_time=True)
cs = sp.callaway_santanna(df, y="l_homicide", g="gvar", t="year", i="sid",
                          control_group="nevertreated", base_period="varying")
att = sp.aggte(cs, type="simple")
print(f"ATT {att.estimate:.4f}  SE {att.se:.4f}")
```

```text
ATT 0.1104 SE 0.0387
```

Other estimators on castle, overall ATT (SE), against their R references:

| Estimator | R reference | StatsPAI | diff-diff | diff-stream | pyfixest |
| --- | --- | --- | --- | --- | --- |
| Borusyak–Jaravel–Spiess imputation | `didimputation`: 0.0798 (0.0609) | 0.0798 (0.0609) | 0.0798 (0.0609) | 0.0798 (0.0609) | not offered |
| Gardner two-stage | `did2s`: 0.0798 (0.0610) | 0.0798 (0.0610) | 0.0798 (0.0610) | 0.0798 (0.0610) | 0.0798 (0.0610) |
| Sun–Abraham | `fixest::sunab`: 0.1104 (0.0413) | 0.1104 (0.0413) | 0.1104 (0.0413) | 0.1104 (0.0386) | per-period effects only |

diff-stream's Sun–Abraham SE uses CRV0 clustering by default (CRV1 gives
0.0390); fixest applies a further small-sample adjustment. pyfixest's
`did2s` point estimate differs from R's in the seventh decimal.

## Which estimators each package offers

"Yes" means a documented public function exists in the tested version.

| Estimator | StatsPAI | diff-diff | csdid | differences | moderndid | diff-stream | pyfixest |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Callaway–Sant'Anna | yes | yes | yes | yes | yes | yes | — |
| Sun–Abraham | yes | yes | — | — | — | yes | saturated event study |
| Borusyak–Jaravel–Spiess imputation | yes | yes | — | — | — | yes | — |
| Gardner two-stage | yes | yes | — | — | — | yes | yes |
| de Chaisemartin–D'Haultfœuille | yes | yes | — | — | yes | yes | — |
| Synthetic DiD | yes | yes | — | — | — | — | — |
| Extended TWFE (Wooldridge) | yes | yes | — | — | yes | yes | — |
| Stacked DiD | yes | yes | — | — | — | yes | — |
| Local-projections DiD | yes | yes | — | — | — | — | yes |
| Continuous treatment | yes | yes | — | multi-valued | yes | yes | — |
| Triple differences | yes | yes | — | yes | yes | — | — |
| Goodman-Bacon decomposition | yes | yes | — | — | — | yes | — |
| HonestDiD sensitivity | yes | yes | — | — | yes | yes | — |

## Speed, evidence and agent support

| | StatsPAI | diff-diff | csdid | differences | moderndid | diff-stream | pyfixest |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CS fit + aggregation on castle, median ms | 23–35 | 4–5 | 36–45 | 91–101 | 54–66 | 5–8 (first call ~0.5 s, JIT) | — |
| How R agreement is evidenced | frozen R and Stata results, checked in CI | R scripts and golden fixtures; published gates ATT 1e-4 or 1%, SE 10% | CI workflow against R `did` | no reference values in its tests | R comparisons that skip when R is absent | frozen R and Stata references | `did2s` tests against R numbers |
| Agent support | MCP server, function schemas, `llms.txt` | LLM guides, `llms.txt` | — | — | — | — | `llms.txt`, agent skill |
| Other scope | regression, IV, RD, synthetic control, DML and more | DiD and related designs | DiD | DiD | DiD, on CPU, GPU or Spark | DiD, out-of-core Parquet | fixed-effects regression |
| Licence | MIT | MIT | MIT | GPL-3.0 | MIT | MIT | MIT |

R `did` itself took 19–24 ms on the same fit. castle has 550 rows, so these
times measure per-call overhead, not how the packages scale. StatsPAI spent
its time in per-cell pandas work. The development version after 1.58.0 removes
that: re-timed on 2026-12-19 on the same machine, StatsPAI takes about 11 ms and
diff-diff about 4 ms, with unchanged estimates. The table still shows 1.56.1,
as measured on 2026-12-18.

## Defaults to set

These differ from R `did` and change results if you compare packages:

- **StatsPAI** uses `base_period="universal"` by default; R and the others
  use `"varying"`. Post-treatment effects and the simple ATT are the same;
  pre-treatment ATT(g,t) differ. Pass `base_period="varying"` to match R.
- **csdid** reports multiplier-bootstrap standard errors unless you pass
  `bstrap=False`.
- **differences** codes never-treated units as missing (not 0), and its
  `fit()` default estimator differs from its docstring, so set `est_method`
  explicitly.
- **diff-stream** takes a polars frame or a Parquet path, not pandas.
- **R `did`** itself defaults to a multiplier bootstrap with uniform bands.

## How to choose

- **Only staggered DiD, as fast as possible, broad estimator menu**:
  diff-diff.
- **Your regressions already live in pyfixest**: pyfixest's `did2s` or
  saturated event study, and another package for Callaway–Sant'Anna.
- **A line-by-line port of R `did` or Stata `csdid`**: csdid.
- **Data too large for memory, or a GPU or Spark cluster**: diff-stream or
  moderndid.
- **DiD as one step of a larger empirical workflow, Stata or R habits, or an
  AI agent doing the analysis**: StatsPAI. Check the evidence behind any
  function with `sp.parity_status("callaway_santanna")`.

The [DiD task page](difference-in-differences.md) walks through a full
staggered-adoption analysis in StatsPAI, and the
[library comparison](python-econometrics-libraries.md) covers Python
econometrics beyond DiD.

**Learn the method.** [Chapter 24](https://brycewang-stanford.github.io/statspai-book/chapters/24-staggered-did.html) of the free book
*Causal Inference with AI Agents*, with code in Python, Stata and R.

---

*Run on 2026-12-18 with the versions above. StatsPAI 1.67.0 gave the same
estimates and standard errors on 2026-12-29. Package facts come from each
package's own documentation, linked in the
[full report](https://github.com/brycewang-stanford/StatsPAI/blob/main/benchmarks/staggered_did_packages/RESULTS.md).
The StatsPAI code on this page is run by `tests/test_docs_task_pages.py`.
[Report a correction](https://github.com/brycewang-stanford/StatsPAI/issues).*
