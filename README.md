[简体中文](https://github.com/brycewang-stanford/statspai/blob/main/README_CN.md) | English

<!-- mcp-name: io.github.brycewang-stanford/statspai -->

<p align="center">
  <img src="https://raw.githubusercontent.com/brycewang-stanford/StatsPAI/main/docs/logo/readme-1.png" alt="StatsPAI - agent-native econometrics and causal inference for Python" width="780">
</p>

# StatsPAI: agent-native econometrics and causal inference that an AI agent can run and you can check

[![PyPI version](https://img.shields.io/pypi/v/StatsPAI.svg)](https://pypi.org/project/StatsPAI/)
[![Python versions](https://img.shields.io/pypi/pyversions/StatsPAI.svg)](https://pypi.org/project/StatsPAI/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/brycewang-stanford/statspai/blob/main/LICENSE)
[![Tests](https://github.com/brycewang-stanford/statspai/workflows/CI%2FCD%20Pipeline/badge.svg)](https://github.com/brycewang-stanford/statspai/actions)
[![Docs](https://img.shields.io/badge/docs-mkdocs--material-blue.svg)](https://brycewang-stanford.github.io/StatsPAI/)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/statspai?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/statspai)
[![JOSS](https://joss.theoj.org/papers/10.21105/joss.10604/status.svg)](https://doi.org/10.21105/joss.10604)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.19933900-blue.svg)](https://doi.org/10.5281/zenodo.19933900)

<p align="center">
  <img src="https://raw.githubusercontent.com/brycewang-stanford/StatsPAI/main/docs/logo/stanford-reap-logo.png" alt="Stanford Rural Education Action Program (REAP) - Center on China's Economy &amp; Institutions" height="94">
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://doi.org/10.21105/joss.10604"><img src="https://raw.githubusercontent.com/brycewang-stanford/StatsPAI/main/docs/logo/joss-logo.png" alt="JOSS - The Journal of Open Source Software" height="72"></a>
  <br>
  Developed and maintained by the <strong>Stanford REAP</strong> team
  <br>
  Published in the <strong><em>Journal of Open Source Software</em> (JOSS)</strong>: Wang &amp; Rozelle (2026), 11(125), 10604 · <a href="https://doi.org/10.21105/joss.10604">doi:10.21105/joss.10604</a>
</p>

StatsPAI is an agent-native Python toolkit for empirical researchers. One `import statspai
as sp` covers the everyday Stata and R workflow, from regression to difference-
in-differences, instrumental variables, regression discontinuity, synthetic
control and double machine learning. A person and an AI agent call the same
functions and get the same numbers: every function describes itself in a
machine-readable schema, and the bundled MCP server lets an agent call it
directly.

**StatsPAI 2.0: full alignment with Stata and R, and a new era of empirical
research in Python, opened by StatsPAI and the Stanford REAP team.** Every
estimator that has a comparable implementation in R or Stata has been compared
with a run of it, and every difference above one part in a million is explained.
`sp.parity_status("<function>")` shows the evidence for the one you use. Four
defaults changed in 2.0, and the
[migration guide](https://github.com/brycewang-stanford/statspai/blob/main/MIGRATION.md)
says how to keep the old numbers.

<sub>"Full alignment" means that what can be aligned has been: 1,212 of the 1,355
estimators in 2.0.0 have been compared with a run of R or Stata, and each of the
other 143 has a recorded reason. A comparison covers the data and the options it
ran, not every input.</sub>

## Try it in one minute

`pip install statspai`, then run a staggered difference-in-differences on real
data:

```python
import statspai as sp

df = sp.datasets.castle_doctrine(event_time=True)      # 50 U.S. states, 2000-2010
cs = sp.callaway_santanna(df, y="l_homicide", g="gvar", t="year", i="sid",
                          control_group="nevertreated", base_period="varying")
att = sp.aggte(cs, type="simple")
print(f"ATT {att.estimate:.4f}  SE {att.se:.4f}")
print(sp.parity_status("callaway_santanna")["reference"])
```

```text
ATT 0.1104  SE 0.0387
did::att_gt + aggte
```

R's `did` package gives the same estimate and standard error on this data. The
last line names the reference that the function is checked against.

**Nothing to install.** Open a chapter notebook of our free book in Google
Colab. The install line is in its first code cell; uncomment it.

[First analysis](https://colab.research.google.com/github/brycewang-stanford/statspai-book/blob/gh-pages/notebooks/03-first-analysis.ipynb) ·
[Double ML](https://colab.research.google.com/github/brycewang-stanford/statspai-book/blob/gh-pages/notebooks/17-double-ml.ipynb) ·
[IV](https://colab.research.google.com/github/brycewang-stanford/statspai-book/blob/gh-pages/notebooks/20-instrumental-variables.ipynb) ·
[RD](https://colab.research.google.com/github/brycewang-stanford/statspai-book/blob/gh-pages/notebooks/21-regression-discontinuity.ipynb) ·
[Staggered DiD](https://colab.research.google.com/github/brycewang-stanford/statspai-book/blob/gh-pages/notebooks/24-staggered-did.ipynb) ·
[Synthetic control](https://colab.research.google.com/github/brycewang-stanford/statspai-book/blob/gh-pages/notebooks/25-synthetic-control.ipynb)

Each everyday task also has [one page with runnable code](https://brycewang-stanford.github.io/StatsPAI/tasks/).

**New to the methods?** Read the free online book
[*Causal Inference with AI Agents*](https://brycewang-stanford.github.io/statspai-book/),
in English and [Chinese](https://brycewang-stanford.github.io/statspai-book/zh/), with
code in Python, Stata and R.

## Let an agent do the empirical work, and check what it did

An agent can run a hundred regressions and show you one. StatsPAI puts the
study in a file before anything is estimated, and keeps a record of what was.

```bash
statspai protocol init study --design did --y lemp --id countyreal \
    --time year --cohort first_treat --data counties.csv --checkpoint
statspai protocol run study --data counties.csv     # stops and asks you
statspai protocol approve study main --by "PI" --note "same national cycle"
statspai protocol run study                         # every estimate is recorded
statspai protocol verify study                      # anyone can run this
```

- **A standard procedure.** Templates for DiD, IV, RD and regression name
  one primary analysis, the variations beside it, and the checks with their
  thresholds and sources.
- **You can change it.** The protocol is one text file. Edit the steps, the
  thresholds, the sample, or the points where a person has to agree.
- **It can be checked.** One command confirms that the record is intact and
  that a rerun gives the same numbers. Estimates nobody declared are counted.

In 1,000 simulated samples with a true effect of zero, the analysis declared
in advance was significant at 5% in 5.3% of them. The best of 72 valid
regressions, picked afterwards, was significant in 39.8%
([script](examples/protocol_vs_search.py)). The record makes such a search
visible when it happens inside it. It cannot show what was run elsewhere, or
whether an identifying assumption is true. The
[study protocol guide](docs/guides/study_protocol.md) lists what the check
shows and what it does not.

Study protocols need StatsPAI 1.56.0 or later.

In Claude Code, the [StatsPAI plugin](docs/guides/claude_code_plugin.md)
also checks each estimator call while the agent's script runs. `sp.preflight`
reads the data before the fit and `sp.audit` reads the result after it. When
a check fails, the agent is told before it writes its answer. Estimates are
not changed. The check itself, `sp.guard`, needs StatsPAI 1.57.0 or later
and works without the plugin too.

```text
/plugin marketplace add brycewang-stanford/statspai-plugin
/plugin install statspai@statspai
```

## The numbers behind it

The estimators are compared with Stata and R on the same data where a
reference exists, and each function says how far that evidence goes. It is
meant to be a practical replacement path for new Python-first work:

- Stata-style routines: `regress`, `ivregress`, `reghdfe`, `csdid`, `rdrobust`,
  `synth`, `psmatch2`, `esttab` / `outreg2`.
- R-style routines: `lm`, `fixest`, `did`, `rdrobust`, `Synth`, `DoubleML`,
  `MatchIt`, `modelsummary`, `broom`.
- Stata conventions where they matter: `vce="robust"` / `vce="cluster firm"`
  on `regress`, `ivreg` and the likelihood estimators, Stata's small-sample
  factors and z / t reference distributions, `test` / `lincom` /
  `margins, dydx()` after any fit, and `sp.stata("...", data=df)` to run
  Stata command lines you already have.
- Python-native outputs: `.summary()`, `.tidy()`, `.plot()`, `.to_latex()`,
  `.to_docx()`, `.to_agent_summary()` where supported by the result object.
- Agent-native access: every public function is registered with a
  machine-readable schema (`sp.list_functions()`, `sp.describe_function()`,
  `sp.function_schema()`), and the bundled `statspai-mcp` server exposes the
  estimators to MCP clients such as Claude Code, Claude Desktop, Codex,
  Cursor, Gemini CLI and WorkBuddy.
- Companion Stata tooling: our own
  [`stata-code`](https://github.com/brycewang-stanford/stata-code/) can work
  with StatsPAI so agents can understand existing Stata workflows, translate
  them into Python, and cross-check results more smoothly.
- Companion skill repos:
  [`Auto-Empirical-Research-Skills`](https://github.com/brycewang-stanford/Auto-Empirical-Research-Skills),
  [`AER-Skills`](https://github.com/brycewang-stanford/AER-Skills),
  [`Awesome-Journal-Skills`](https://github.com/brycewang-stanford/Awesome-Journal-Skills),
  and [`Paper-WorkFlow`](https://github.com/brycewang-stanford/Paper-WorkFlow)
  can work alongside StatsPAI and an agent as the methods, journal, manuscript,
  and reproducibility skill layer.
- Textbook companion:
  [`awesome-econometric-books-with-code`](https://github.com/brycewang-stanford/awesome-econometric-books-with-code)
  lists econometrics textbooks that come with Python, R or Stata code. For
  twelve of them so far (Wooldridge, *The Mixtape*, *Mostly Harmless
  Econometrics*, Stock & Watson and Hansen among them) it also has a StatsPAI
  version, compared with Stata 18 number by number, with the differences
  listed.

StatsPAI is not a promise that every Stata/R command is bit-for-bit identical.
The API is broad, and the numerical evidence behind it is uneven: some
estimators are checked against R/Stata on identical data, others only against
known-truth simulations, and many are API-stable without a numerical-parity
claim yet. Every function says which case applies:
`validation_status` distinguishes certified/validated evidence from API-stable breadth. See
[Validation](#validation-what-has-been-checked-and-what-has-not) before relying
on a number for publication.

---

## Install

### Ask your coding agent

Most people now have a coding agent set things up. In Claude Code, Codex,
WorkBuddy, Doubao, Cursor or any agent that can run shell commands, paste:

```
Install StatsPAI (open-source Python toolkit for causal inference and econometrics) for me:
1. In the Python environment this project uses (Python 3.10-3.13; create a virtual environment first if there is none), run: pip install -U statspai
2. Run statspai doctor and tell me which StatsPAI version and Python it found.
3. If you can use MCP servers: run statspai mcp config --client <client>, picking the closest of claude-code, codex, workbuddy, cursor, vscode, windsurf, gemini or claude-desktop, and apply what it prints. If your client is not on that list, add the mcpServers entry that statspai mcp config --client cursor prints. Then run statspai mcp doctor.
4. If you can load skills: run statspai skill install, adding --target <your skills directory> if you are not Claude Code (WorkBuddy: ~/.workbuddy/skills, Gemini CLI: ~/.gemini/skills).
5. Check it works: python -c "import statspai as sp; print(sp.__version__)"
Setup guide for agents: https://brycewang-stanford.github.io/StatsPAI/tasks/ai-agents-mcp/
```

The agent installs the package into the right environment, connects the MCP
server and the `statspai-analysis` skill where the client supports them, and
reports the version it installed. Steps 3 and 4 are skipped by agents that
have no MCP or skill support; the package still works from Python.
Agents can also fetch the request from
[docs/assets/agent-install-request.txt](docs/assets/agent-install-request.txt).

### Or install it yourself

```bash
pip install statspai
```

Python 3.10 – 3.13 on Linux and macOS. The core install covers estimation, diagnostics, the bundled
datasets, `.xlsx` / `.docx` / LaTeX export, and matplotlib figures (`.plot()`,
`sp.ggdid()` and the rest). seaborn / plotly styles and heavier backends are
optional extras:

| Extra | Adds | Needed for |
| --- | --- | --- |
| `statspai[plotting]` | seaborn, plotly (matplotlib is a core dependency) | seaborn-styled and interactive plotly figures |
| `statspai[fixest]` | pyfixest (Python ≥ 3.10) | `sp.fixest.*` wrappers and the pyfixest cross-validation engine |
| `statspai[bayes]` | PyMC, ArviZ | Bayesian estimators |
| `statspai[neural]` / `statspai[deepiv]` | PyTorch | neural causal models, DeepIV |
| `statspai[performance]` | JAX | accelerated backends |
| `statspai[rust]` (installed by default wherever a `statspai-hdfe` wheel exists; the extra builds it from source elsewhere) | [statspai-hdfe](https://pypi.org/project/statspai-hdfe/) | Rust kernels for HDFE demeaning, Poisson IRLS and cluster SEs in `sp.fast.*`, `sp.hdfe_ols`, `sp.ppmlhdfe`, `sp.regress(cluster=)`; `sp.fast.backend_info()` reports whether they are used ([guide](docs/guides/rust_kernels.md)) |
| `statspai[spatial]` | geopandas, libpysal, shapely | shapefile / geometry-based spatial weights |

The interactive figure editor additionally needs `ipywidgets` inside Jupyter.

```python
import statspai as sp

print(sp.datasets.list_datasets()[["name", "design", "source"]])
```

`sp` is the convention used throughout these docs, but the alias is your
choice. If `sp` is already taken in your code (for example by
`import scipy as sp`), `import statspai as si` works just as well.

StatsPAI ships 15 datasets that load offline, and fetches 5 larger real
datasets on first use (checked against a pinned SHA-256, then cached). Most of
the shipped ones are real published
extracts (`source == "bundled CSV"`): Card (1995) NLSYM schooling data,
LaLonde/NSW with a PSID comparison group, the U.S. Senate RD data distributed
with R's `rdrobust`, California Proposition 99, the castle-doctrine panel, and
NHEFS, among others. A few are deterministic **simulated replicas** calibrated
to a published design (`source == "simulated"`), including the
Callaway–Sant'Anna `mpdta` panel used below; their numbers are not the numbers
from the original data.

At a glance: 2,278 registered functions across 98 submodules; 1156k LOC (core) + 827k LOC (tests). Run `python scripts/registry_stats.py` to reproduce these numbers.

---

## If You Come From Stata Or R

| What you used before | Stata / R examples | StatsPAI entry point |
| --- | --- | --- |
| OLS / robust SE | `reg y x, vce(robust)` / `lm()` + `sandwich` | `sp.regress("y ~ x", data=df, vce="robust")` |
| Clustered SE | `vce(cluster firm)` / `sandwich::vcovCL()`, `feols(..., cluster = ~firm)` | `vce="cluster firm"` (or `cluster="firm"`); `sp.feols(..., cluster="firm")` |
| Logit / probit / count models | `logit`, `probit`, `poisson`, `nbreg` / `glm()`, `MASS::glm.nb()` | `sp.logit()`, `sp.probit()`, `sp.poisson()`, `sp.nbreg()`, `sp.glm()` |
| IV / 2SLS | `ivregress 2sls` / `AER::ivreg()` | `sp.ivreg("y ~ (d ~ z) + x", data=df)` |
| High-dimensional FE | `reghdfe` / `fixest::feols()` | `sp.feols("y ~ x \| firm + year", data=df)` |
| Staggered DiD | `csdid` / `did::att_gt()` | `sp.callaway_santanna()` + `sp.aggte()` |
| Regression discontinuity | `rdrobust` / `rdrobust::rdrobust()` | `sp.rdrobust()` |
| Synthetic control | `synth` / `Synth::synth()` | `sp.synth()` |
| Matching / PSM | `psmatch2` / `MatchIt` | `sp.psmatch2()`, `sp.match()` |
| Double machine learning | `ddml` / `DoubleML` | `sp.dml()` |
| Post-estimation | `test`, `lincom`, `margins, dydx()` | `fit.test()`, `fit.lincom()`, `sp.margins(fit)` |
| Publication tables | `esttab`, `outreg2` / `modelsummary` | `sp.regtable()` |
| Run Stata lines as they are | a `.do` snippet | `sp.stata("logit y x, vce(cluster id)\nmargins, dydx(x)", data=df)` |
| Translate a command | — | `sp.from_stata("reghdfe y x, absorb(id year)")`, `sp.from_r("feols(...)")` |

On `regress`, `ivreg`, `glm`, `logit`, `probit`, `poisson`, `nbreg`, the
ordered / multinomial / conditional logits, the zero-inflated and hurdle
models, `liml` and more, `vce=` / `robust=` follow Stata's `vce()` grammar
(`sp.feols` keeps fixest's `vcov=` / `cluster=`): `True`, `"robust"`,
`"vce(robust)"`, `"oim"`, `"hc0"`–`"hc3"`, and a cluster variable written
inline (`"cluster firm"`, `"vce(cluster firm)"`, `"cl firm"`). A spelling an
estimator does not implement raises an error instead of quietly falling back
to different standard errors. Robust and cluster SEs apply Stata's
small-sample factors, clustered OLS / IV use t(G-1), and likelihood-based fits
report z. The oim / robust / cluster standard errors of 29 estimators are
pinned to Stata 18 at the 1e-6 parity budget (three documented exceptions
where the two optimisers stop at slightly different points). See the
[shared argument grammar](docs/guides/grammar.md) guide.

Causal entry points also accept one shared set of argument names next to each
estimator's native spelling: `id=` for the panel unit, `time=`,
`first_treat=` for adoption cohorts, `covariates=`, and `running=` /
`cutoff=` for RD. `sp.callaway_santanna(data=mp, y="lemp", time="year",
id="countyreal", first_treat="first_treat")` is the same call as the
`t=` / `i=` / `g=` version below; a misspelt keyword names the closest one
(`runing=` → "did you mean 'running'?"), and
`sp.describe_function(name)["aliases"]` lists the accepted spellings.

`sp.esttab()`, `sp.outreg2()`, and `sp.modelsummary()` still exist, but they are
deprecated thin wrappers over `sp.regtable()` and emit a `DeprecationWarning`.

---

## Compared With Other Python Packages

StatsPAI aims to be one broad Stata/R-style workbench. Several focused Python
packages do one part of that job, often with a longer track record; if you only
need that part, they are good choices.

| Package | What it focuses on | How StatsPAI relates |
| --- | --- | --- |
| [`pyfixest`](https://github.com/py-econometrics/pyfixest) | fixest-style OLS / IV / GLM with high-dimensional fixed effects, event-study DiD, wild bootstrap, tables | StatsPAI has its own `sp.feols` (checked against R `fixest`) and uses pyfixest as an optional wrapper and cross-validation engine. On worker-firm data pyfixest is several times faster than StatsPAI 1.65; 1.66 closes most of that gap. See the [side-by-side run](https://brycewang-stanford.github.io/StatsPAI/tasks/fixed-effects-python-packages/). |
| [`linearmodels`](https://github.com/bashtage/linearmodels) | panel models, IV / GMM, system estimation | A core StatsPAI dependency for parts of the panel module, and an independent engine in `sp.cross_validate`. See the [IV side-by-side run](https://brycewang-stanford.github.io/StatsPAI/tasks/iv-python-packages/). |
| [`DoubleML`](https://github.com/DoubleML/doubleml-for-py) | double/debiased ML (PLR, PLIV, IRM, IIVM), with an R twin | `sp.dml` is checked against DoubleML on identical learners and folds. See the [side-by-side run](https://brycewang-stanford.github.io/StatsPAI/tasks/dml-python-packages/). |
| [`EconML`](https://github.com/py-why/EconML) | heterogeneous treatment effects: DML, causal forests, DR learners, IV, policy learning | `sp.metalearner` is checked against EconML's S/T/X learners. |
| [`DoWhy`](https://github.com/py-why/dowhy) | graph-based model → identify → estimate → refute workflow; graphical causal models | StatsPAI has DAG and causal-discovery tools, but is estimator-first rather than graph-first. |
| [`CausalPy`](https://github.com/pymc-labs/CausalPy) | Bayesian-first quasi-experiments in PyMC (plus OLS via scikit-learn): DiD, synthetic control, RD, ITS, IV | StatsPAI centres frequentist econometric conventions (clustered / robust SEs, bias-corrected RD, CS-DiD aggregation) and cross-language parity evidence. |
| [`diff-diff`](https://github.com/igerber/diff-diff), [`csdid`](https://github.com/d2cml-ai/csdid), [`differences`](https://github.com/bernardodionisi/differences), [`moderndid`](https://github.com/jordandeklerk/moderndid) | staggered DiD: Callaway–Sant'Anna and newer estimators | On the same data every Callaway–Sant'Anna implementation, StatsPAI's included, returns the R `did` number; diff-diff is faster on small panels. See the [side-by-side run](https://brycewang-stanford.github.io/StatsPAI/tasks/staggered-did-python-packages/). |
| [`rdrobust`](https://github.com/rdpackages/rdrobust) and its sister packages | regression discontinuity, by the authors of the method | StatsPAI returns the same numbers as R `rdrobust` 4.1.4 by default. New fixes appear in rdrobust first. See the [side-by-side run](https://brycewang-stanford.github.io/StatsPAI/tasks/rd-python-packages/). |
| [`causallib`](https://github.com/BiomedSciAI/causallib) | scikit-learn-style IPW, standardization, doubly robust estimation, and causal evaluation | StatsPAI covers these alongside regression, panel, DiD, RD, and synthetic-control workflows in one API. |

Use StatsPAI when you want one package, one function registry, and one agent
interface across the everyday Stata/R empirical workflow.

---

## Beginner Examples With Results

The outputs below come from the current release run on the bundled
datasets. Long summaries are abridged (`...` marks omitted lines). The numbers
are pinned by `tests/test_readme_examples.py` and
`tests/test_synth_placebo_pvalue.py`, so they cannot drift from the code
silently.

### 1. OLS: the first `regress` / `lm` replacement

Question: how much higher is log wage for one more year of schooling in the
Card (1995) NLSYM data?

```python
import statspai as sp

card = sp.datasets.card_1995()
ols = sp.regress(
    "lwage ~ educ + exper + expersq + black + south + smsa",
    data=card,
    robust="hc1",
)
print(ols.summary())
```

Result:

```text
Model: OLS
Method: Least Squares
Dependent Variable: lwage
...
           Coefficient  Std. Error  t-statistic  P>|t|  [0.025  0.975]
Intercept       4.7337      0.0702      67.4718 0.0000  4.5961  4.8712
educ            0.0740      0.0036      20.3208 0.0000  0.0669  0.0812
exper           0.0836      0.0067      12.4165 0.0000  0.0704  0.0968
expersq        -0.0022      0.0003      -7.0443 0.0000 -0.0029 -0.0016
black          -0.1896      0.0174     -10.8781 0.0000 -0.2238 -0.1555
south          -0.1249      0.0154      -8.1339 0.0000 -0.1550 -0.0948
smsa            0.1614      0.0152      10.6374 0.0000  0.1317  0.1912

Model Diagnostics:
--------------------
R-squared           : 0.2905
...
```

Read it like a Stata/R regression table: conditional on experience, race,
region, and SMSA, one more year of schooling is associated with about `0.074`
higher log wage (roughly 7.4%). This is a correlation, not yet a causal return:
schooling is plausibly correlated with unobserved ability, which motivates the
IV in example 2. The HC1 standard errors follow Stata's `vce(robust)` /
`sandwich::vcovHC(type = "HC1")` convention.

### 2. IV / 2SLS: replace `ivregress 2sls` or `AER::ivreg`

Question: instrument schooling with growing up near a four-year college
(`nearc4`).

```python
import statspai as sp

card = sp.datasets.card_1995()
iv = sp.ivreg(
    "lwage ~ (educ ~ nearc4) + exper + expersq + black + south + smsa",
    data=card,
)
print(iv.summary())
```

Result:

```text
Model: IV-2SLS
Method: Two-Stage Least Squares
Dependent Variable: lwage
...
           Coefficient  Std. Error  t-statistic  P>|t|  [0.025  0.975]
...
educ            0.1323      0.0492       2.6870 0.0072  0.0358  0.2288

Model Diagnostics:
...
First-stage F (educ)        : 16.7176
...
Partial R² (educ)           : 0.0055
Hausman F-stat              : 1.5390
Hausman p-value             : 0.2149
```

The IV estimate (`0.132`) is larger than OLS but about 13 times less precise.
The instrument is not strong — `nearc4` explains only 0.55% of the residual
variation in schooling (first-stage F ≈ 16.7) — and the Hausman test does not
reject exogeneity of `educ` (p = 0.21). Default standard errors are the
unadjusted ones with the small-sample correction used by `AER::ivreg` (Stata:
`ivregress 2sls ..., small`); pass `robust="hc1"` for heteroskedasticity-robust
errors, and the first-stage F then uses the same variance estimator, as Stata's
`estat firststage` does.

With a first stage this modest, report a weak-instrument-robust interval too:

```python
ar = sp.anderson_rubin_ci(
    y="lwage", endog="educ", instruments=["nearc4"],
    exog=["exper", "expersq", "black", "south", "smsa"], data=card,
)
print(ar.summary())
```

```text
Anderson-Rubin (AR) — weak-IV-robust confidence set
------------------------------------------------------------
  level                : 95%
  grid                 : 401 points on [-0.359, 0.624]
  confidence set       : [0.0384, 0.2612]
```

### 3. Staggered DiD: replace `csdid` or R `did`

Question: what is the average effect of minimum-wage increases on teen
employment in the Callaway–Sant'Anna `mpdta` design?

```python
import statspai as sp

mp = sp.datasets.mpdta()   # simulated replica of R did's mpdta
gt = sp.callaway_santanna(
    data=mp,
    y="lemp",
    t="year",
    i="countyreal",
    g="first_treat",
)
overall = sp.aggte(gt, type="simple", bstrap=False)
print(overall.summary())
```

Result:

```text
==============================================================================
  Callaway and Sant'Anna (2021) — aggte[simple]
==============================================================================

  ATT:      -0.0330 ***
  Std. Error:  (0.0078)
  [95% CI]:    [-0.0482,  -0.0178]
  P-value:     <0.001
...
  Observations:    2,500
...
```

The aggregated ATT is about `-0.033` log points and statistically precise. The
bundled `mpdta` is a calibrated simulated replica, so this is not the number R
reports on the original `mpdta` data. What *is* checked: the same CSV run
through R `did::att_gt()` + `aggte()` and Stata `csdid` returns the same ATT
and standard error (Track A parity module `04_csdid`).

The other staggered-DiD estimators are checked the same way: one CSV, run in
Python, R and Stata, headline estimate within a relative error of 1e-6 of the
R package named below (`sp.parity_status("<name>")` prints the record).

| Estimator | StatsPAI | Checked against |
| --- | --- | --- |
| Callaway–Sant'Anna | `sp.callaway_santanna` + `sp.aggte` | R `did`, Stata `csdid` |
| Sun–Abraham | `sp.sun_abraham` | R `fixest::sunab` |
| Borusyak–Jaravel–Spiess imputation | `sp.did_imputation` | R `didimputation` |
| Extended TWFE (Wooldridge) | `sp.etwfe` | R `etwfe` |
| de Chaisemartin–D'Haultfœuille | `sp.did_multiplegt_dyn` | R `DIDmultiplegtDYN` |
| Stacked DiD | `sp.stacked_did` | hand-written stack + `fixest::feols` |
| Synthetic DiD | `sp.sdid` | R `synthdid` |
| Doubly robust 2×2 | `sp.drdid` | R `DRDID` |
| Goodman-Bacon decomposition | `sp.bacon_decomposition` | R `bacondecomp` |
| HonestDiD sensitivity | `sp.honest_did` | R `HonestDiD` |

Coming from Stata `csdid`, `method="dripw"` works as written; the full option
mapping is in the [Callaway–Sant'Anna guide](https://brycewang-stanford.github.io/StatsPAI/guides/callaway_santanna/).

### 4. Regression discontinuity: replace `rdrobust`

Question: is there a party incumbency advantage at the zero-margin cutoff in
U.S. Senate elections?

```python
import statspai as sp

senate = sp.datasets.lee_2008_senate()  # rdrobust's Senate data: x = margin, y = vote share
rd = sp.rdrobust(data=senate, y="y", x="x", c=0)
print(rd.summary())
```

Result:

```text
==============================================================================
  Sharp RD Estimation
==============================================================================

  RD Effect:       7.51 ***
  Std. Error:  (1.74)
  [95% CI]:    [4.09,  10.92]
  P-value:     <0.001

------------------------------------------------------------------------------
  Inference
------------------------------------------------------------------------------
      method  estimate     se      z  pvalue  ci_lower  ci_upper
Conventional    7.4141 1.4587 5.0826  0.0000    4.5551   10.2732
      Robust    7.5065 1.7413 4.3110  0.0000    4.0937   10.9193

------------------------------------------------------------------------------
  Observations:    1,297
...
  Bandwidth H:    17.7544
  Bandwidth B:    28.0281
...
  N Effective Left:    360
  N Effective Right:    323
...
```

The data are the extract of Cattaneo, Frandsen & Titiunik (2015,
[doi:10.1515/jci-2013-0010](https://doi.org/10.1515/jci-2013-0010)) that ships
with R's `rdrobust` (the loader keeps its historical name): `x` is the party's
vote-share margin in the election at time t and `y` its vote share (0–100) in
the election at t+2, following `rdrobust`'s own illustration. Barely winning at
t raises the vote share at t+2 by about 7.4 percentage points (conventional),
7.5 with robust bias correction; the headline line reports the robust
bias-corrected estimate and CI. On this data
the default MSE-optimal bandwidths, estimates, and standard errors match R
`rdrobust::rdrobust()` and Stata `rdrobust` (Track A parity module `06_rd`).
Observations are 1,297 because 93 rows have a missing outcome.

### 5. Synthetic control: replace Stata/R `synth`

Question: how did California's Proposition 99 affect cigarette sales?

```python
import statspai as sp

prop99 = sp.datasets.california_prop99()
sc = sp.synth(
    data=prop99,
    outcome="cigsale",
    unit="state",
    time="year",
    treated_unit="California",
    treatment_time=1989,
)
print(sc.summary())
```

Result:

```text
==============================================================================
  Synthetic Control Method
==============================================================================

  ATT:      -19.5 *
  Std. Error:  (10.8)
  [95% CI]:    [-58.6,  19.6]
  P-value:     0.077

------------------------------------------------------------------------------
  Detailed Estimates
------------------------------------------------------------------------------
         unit  weight
         Utah  0.3939
      Montana  0.2318
       Nevada  0.2049
  Connecticut  0.1091
New Hampshire  0.0454
     Colorado  0.0148
...
```

The estimate says California consumed about 20 fewer packs per capita per year
after the intervention. The p-value is the in-space placebo rank: California's
post/pre RMSPE ratio ranks 3rd of the 39 states, so p = 3/39 ≈ 0.077. This
default matches on pre-treatment outcomes only; pass `covariates=` (e.g.
`["lnincome", "retprice", "age15to24", "beer"]`) for an ADH-style predictor
specification. That path re-solves the nested V-W problem for every placebo
state and is much slower: pass `n_jobs=-1` to fit the placebos in parallel
(bit-identical results), or `placebo=False` while iterating on the
specification.

Read this number with its caveat, which the full summary also prints:
classical SCM weights are often not uniquely identified on empirical data, and
different correct solvers can land on different donor weights. StatsPAI's
native solver is certified on uniquely identified designs and labelled
identification-dependent elsewhere. On this specification R `Synth` reaches an
ATT of about `-19.59` rather than `-19.51`; pass `backend="synth"` (needs a
local R with the `Synth` package; outcome-lag specification only) when you need
R's exact numbers.

### 6. Logit, clustered SEs and post-estimation: Stata's `logit` + `margins`

Question: in Thornton's Malawi experiment, how much did a randomly offered
cash incentive raise the probability that people collected their HIV test
results? Villages are the clusters.

```python
import statspai as sp

hiv = sp.datasets.thornton_hiv(complete_case=True)
fit = sp.logit("got ~ C(any) + distvct + male + age", data=hiv,
               vce="cluster villnum")
print(fit.summary())
print(sp.margins(fit, data=hiv, variables=["any"]).round(4))   # margins, dydx(any)
```

Result:

```text
Model: Logit
Method: Maximum Likelihood (Newton-Raphson)
Dependent Variable: got
...
               Coefficient  Std. Error  z-statistic  P>|z|  [0.025  0.975]
Intercept          -0.6370      0.2010      -3.1691 0.0015 -1.0310 -0.2431
C(any)[T.1.0]       2.0178      0.0994      20.3029 0.0000  1.8230  2.2126
distvct            -0.1696      0.0408      -4.1610 0.0000 -0.2496 -0.0897
male               -0.0530      0.1051      -0.5046 0.6139 -0.2590  0.1529
age                 0.0100      0.0034       2.9046 0.0037  0.0032  0.0167
...
```

```text
  variable  dy/dx      se        z  pvalue  ci_lower  ci_upper
0    1.any   0.45  0.0217  20.7367     0.0    0.4075    0.4926
```

As in Stata, the 9 rows with a missing `age` or village id leave the
estimation sample (N = 2,825, 119 villages); the 4 dropped for a missing
cluster variable are reported in a `StatsPAIWarning` and in
`fit.model_info["n_missing_cluster_dropped"]`.

The logit coefficient is on the log-odds scale; `sp.margins` reports the effect
on the probability, with a delta-method standard error. `any` is a 0/1
treatment, so it enters as `C(any)` (Stata's `i.any`) and the margin is the
discrete change from 0 to 1. Being offered any incentive raised the probability
of collecting results by about 45 percentage points, close to the raw difference
in means of 45.1 points. Without `C()` the column counts as continuous, as in
Stata without `i.`, and `margins` returns the average slope (0.3558). That slope
is not the effect of the offer. The coefficients, the village-clustered standard
errors, and the marginal effect match Stata 18
`logit got i.any distvct male age, vce(cluster villnum)` followed by
`margins, dydx(any)` (0.4500223, SE 0.0217017).

Tests and linear combinations use the full covariance matrix and the fit's own
reference distribution (χ² / z here, F / t after OLS):

```python
fit.test("distvct = 0")    # chi2(1) = 17.31, p < 0.001  (Stata: test distvct)
fit.lincom("1.any + male") # 1.9648, SE 0.1412           (Stata: lincom 1.any + male)
```

If you already have the Stata lines, run them as they are:

```python
ame = sp.stata("""
logit got i.any distvct male age, vce(cluster villnum)
margins, dydx(any)
""", data=hiv)
```

`sp.stata` returns the output of the last line — here the same marginal-effects
table. A line it cannot translate faithfully (for example `xtreg, fe` without
the panel id that `xtset` would have supplied) raises instead of running a
different model; `sp.from_stata(line)` shows the Python call without running
it.

---

## Export Results

`sp.regtable()` is the single table builder behind every format. Build the table
once, then write it wherever your co-authors need it:

```python
import statspai as sp

card = sp.datasets.card_1995()
m1 = sp.regress("lwage ~ educ", data=card, robust="hc1")
m2 = sp.regress("lwage ~ educ + exper + expersq", data=card, robust="hc1")
m3 = sp.regress("lwage ~ educ + exper + expersq + black + south + smsa",
                data=card, robust="hc1")
m4 = sp.ivreg("lwage ~ (educ ~ nearc4) + exper + expersq + black + south + smsa",
              data=card, robust="hc1")

tbl = sp.regtable(
    m1, m2, m3, m4,
    model_labels=["OLS (1)", "OLS (2)", "OLS (3)", "2SLS (4)"],
    coef_labels={"educ": "Years of schooling", "exper": "Experience",
                 "expersq": "Experience squared", "black": "Black",
                 "south": "South", "smsa": "SMSA"},
    drop=["Intercept"],
    title="Returns to Schooling (Card 1995)",
    notes=["HC1 robust SE. Column (4) instruments schooling with nearc4."],
)
print(tbl)                    # terminal
tbl.to_excel("table1.xlsx")   # Excel
tbl.to_word("table1.docx")    # Word
tbl.to_latex()                # LaTeX source; also .to_markdown(), .to_html()
```

<p align="center">
  <img src="https://raw.githubusercontent.com/brycewang-stanford/StatsPAI/main/docs/assets/export-card-xlsx.png" alt="sp.regtable export — Card 1995 OLS + IV table" width="820">
</p>
<p align="center">
  <img src="https://raw.githubusercontent.com/brycewang-stanford/StatsPAI/main/docs/assets/export-lalonde-xlsx.png" alt="sp.regtable export — LaLonde/NSW earnings regressions" width="720">
</p>

The images are the `.xlsx` files written by `tbl.to_excel()`, rendered with
LibreOffice: the Card (1995) table above, and a LaLonde/NSW table regressing
1978 earnings on NSW treatment with a PSID comparison group. The LaLonde table
is also a warning about observational comparisons: the treatment coefficient
moves from `-635` to `+1,551` once pre-treatment earnings and demographics are
controlled for. See the
[export guide](docs/guides/exporting-regression-tables.md) for journal
templates, standard-error formats, and single-model exports.

---

## Interactive Plot Editing

If you miss Stata's Graph Editor, use `sp.interactive(fig)` on any matplotlib
figure returned by StatsPAI. In Jupyter it opens an editing panel next to a
live preview, so beginners can adjust a figure without learning every
matplotlib option first. Requires `pip install ipywidgets`.

What it is for:

- change titles, labels, fonts, colors, markers, line widths, grids, legends
  (including entry names), axis limits, figure size, and export DPI;
- recolor a series together with its error bars and confidence band, or apply
  a palette such as `okabe_ito` (color-blind safe) or `grayscale`;
- switch among StatsPAI's publication themes (`academic`, `aea`, `minimal`,
  `cn_journal`) and the built-in matplotlib and seaborn styles, for this
  figure only;
- keep the data layer locked (`protect_data=True` by default): axis limits
  never hide a point, error bar or band, and data cannot be made invisible;
- export reproducible Python code for the edits. Tests check, pixel for
  pixel, that the code reproduces the edited figure and that undo restores
  the original;
- save journal-ready PDFs with embedded TrueType fonts, and run
  `editor.check()` for text that is too small or series that look alike in
  black and white.

Outside a notebook (scripts, servers, agents) pass the edits as a list:
`sp.interactive(fig, actions=[{"action": "apply_theme", "theme": "aea"}])`.
See the [figure editor guide](docs/guides/figure_editor.md).

```python
import statspai as sp

mp = sp.datasets.mpdta()
gt = sp.callaway_santanna(data=mp, y="lemp", t="year",
                          i="countyreal", g="first_treat")
agg = sp.aggte(gt, type="dynamic", bstrap=False)
fig, ax = sp.ggdid(agg)

editor = sp.interactive(fig)   # edit the plot in Jupyter
print(editor.generate_code())  # copy reproducible matplotlib edits
```

<p align="center">
  <img src="https://raw.githubusercontent.com/brycewang-stanford/StatsPAI/main/docs/assets/StatsPAI-interactive.png" alt="StatsPAI interactive plot editor screenshot" width="820">
</p>

The screenshot above shows the intended workflow: preview on one side, editing
controls on the other, and code export for reproducibility.

---

## Everyday Workflow

```python
import statspai as sp

card = sp.datasets.card_1995()
r1 = sp.regress(
    "lwage ~ educ + exper + expersq + black + south + smsa",
    data=card,
    robust="hc1",
)
r2 = sp.ivreg("lwage ~ (educ ~ nearc4) + exper + expersq + black + south + smsa", data=card)

print(r1.summary())                          # human-readable table
print(r1.tidy().head())                      # broom-style dataframe
print(r1.test("black = south"))              # Wald test, like Stata's `test`
print(r1.lincom("black - south"))            # like Stata's `lincom`
tbl = sp.regtable(r1, r2, model_labels=["OLS", "2SLS"])
tbl.to_word("table.docx")                    # Word table
tbl.to_excel("results.xlsx")                 # Excel table
```

Useful docs:

- [Getting started](docs/getting-started.md) and [Cookbook](docs/cookbook.md)
- Choosing an estimator: [DiD](docs/guides/choosing_did_estimator.md),
  [IV](docs/guides/choosing_iv_estimator.md),
  [RD](docs/guides/choosing_rd_estimator.md),
  [matching](docs/guides/choosing_matching_estimator.md),
  [synthetic control](docs/guides/synth.md)
- Migrating: [from R](docs/guides/migration-from-r.md),
  [Stata/R command translators](docs/guides/translator.md),
  [shared argument grammar](docs/guides/grammar.md)
- [Exporting regression tables](docs/guides/exporting-regression-tables.md)
- Agents: [agent API](docs/guides/agent_api.md),
  [MCP workflow for economists](docs/guides/economist_mcp_workflow.md)
- Evidence: [stability and validation tiers](docs/guides/stability.md),
  [parity matrix](https://brycewang-stanford.github.io/StatsPAI/parity/),
  [tier census](docs/jss_source_audit_dossier.md)

---

## Using StatsPAI From An Agent

To have an agent install and connect StatsPAI in one go, give it the request
under [Ask your coding agent](#ask-your-coding-agent).

The same registry that powers `sp.help()` is exposed three ways.

**In Python** — discover functions and their schemas without reading source:

```python
import statspai as sp

sp.list_functions(core=True)                   # the ~30 everyday verbs, in order
sp.list_functions(category="causal")[:5]      # names
sp.describe_function("rdrobust")               # parameters, aliases, validation
sp.function_schema("rdrobust")                 # JSON schema for tool calling
sp.from_stata("reghdfe y x, absorb(id year) vce(cluster id)")
# {'tool': 'feols', 'python_code': "sp.feols('y ~ x | id + year', data=df, cluster='id')", ...}
sp.stata("regress y x, vce(cluster id)", data=df)   # translate and run
```

**From the shell** — `statspai list`, `statspai describe rdrobust`,
`statspai search "synthetic control"`; and estimation with the same payload an
MCP client gets: `statspai run callaway_santanna --data panel.csv --arg y=lemp
--arg g=first_treat --arg t=year --arg i=countyreal`, or the schema-driven
shortcuts `statspai did --data panel.csv --y lemp --treat treated --time year
--id id`. `statspai route did --answer design=staggered` routes a question to
estimators without data; `statspai mcp` starts the server.

**Over MCP** — the package installs a `statspai-mcp` stdio server (pure Python,
no extra dependencies). By default it lists the hand-curated estimators,
workflow and pipeline tools plus three discovery meta-tools
(`search_functions` → `describe_function` → `call_function`) that reach every
registered function; `statspai-mcp --profile full` advertises every
auto-generated tool as its own entry (several hundred, about 2 MB, more than
a client context window holds; for schema dumps and debugging). Clients that
connect to a URL use `statspai-mcp --transport http` (binds
`127.0.0.1:8765/mcp` by default; any other address needs
`STATSPAI_MCP_HTTP_TOKEN`). It also ships
workflow prompts (for example `audit_did_result`, `stata_command_workflow`)
and resources such as `statspai://catalog`. Tools take a `data_path` (CSV,
Stata `.dta`, and other formats pandas can read) and return structured JSON
with data provenance, captured runtime warnings and any unsupported
arguments. For Claude Code:

```bash
claude mcp add statspai -- statspai-mcp
```

Or install the server, the `statspai-analysis` skill and the estimator checks
of `sp.guard` together as a Claude Code plugin, from the [statspai-plugin](https://github.com/brycewang-stanford/statspai-plugin)
repository, which tracks each release:

```text
/plugin marketplace add brycewang-stanford/statspai-plugin
/plugin install statspai@statspai
```

For other clients, `statspai mcp config --client <name>` prints (or, with
`--write`, merges) the entry for `claude-desktop`, `cursor`, `windsurf`,
`vscode`, `codex`, `gemini` or `workbuddy`, pointing at this interpreter by
absolute path. Any other client that takes an `mcpServers` block (Trae,
Cherry Studio, Cline, ...) can use:

```json
{
  "mcpServers": {
    "statspai": { "command": "statspai-mcp", "args": [] }
  }
}
```

See the [MCP workflow guide](docs/guides/economist_mcp_workflow.md) for data
handoff, result handles, and the recommended detect → estimate → audit loop.

The server's tools and schemas can also be browsed on its Glama listing:

[![brycewang-stanford/StatsPAI MCP server](https://glama.ai/mcp/servers/brycewang-stanford/StatsPAI/badges/score.svg)](https://glama.ai/mcp/servers/brycewang-stanford/StatsPAI)

**As a Claude Code skill** — `statspai skill install` copies the packaged
`statspai-analysis` skill (applied-econ / epidemiology / ML-causal pipelines
with paper-ready exports) into `~/.claude/skills`; `statspai skill validate`
re-checks every API claim in it against the installed package, and with `--run`
executes its pipelines on synthetic data. The installed skill is a copy and does
not follow package upgrades: `statspai skill status` reports whether it is
current, `statspai skill install --force` refreshes it. Agents using the
library start at [`AGENTS.md`](AGENTS.md) and [`llms.txt`](llms.txt).

---

## Validation: What Has Been Checked, And What Has Not

StatsPAI has a large API surface, so validation status matters.

```python
import statspai as sp

print(sp.describe_function("ivreg")["validation_status"])   # 'certified'
print(sp.list_functions(validation_status="certified")[:5])
```

Every registered function carries one of these tiers (counts at the last
release; `sp.list_functions(validation_status=...)` gives the live numbers):

| `validation_status` | Meaning | Functions |
| --- | --- | ---: |
| `certified` | compared with a named external reference implementation (R, Stata, or the method authors' Python package) on identical inputs, within a pre-registered tolerance | 1234 |
| `validated` | known-truth simulation, published-number, coverage, or documented-convention evidence, but not in the main R/Stata harness | 154 |
| `api_stable` | stable public interface; unit tests exist, but **no numerical-validation claim** | 886 |
| `experimental` | method or API may still change | 4 |

In other words, 1,388 of the 2,278 registered functions carry numerical
evidence. Breadth is not the same as validation; check the tier of the
functions you depend on.

The [evidence scorecard](https://brycewang-stanford.github.io/StatsPAI/scorecard/)
puts the four checks a specialist makes on one page, each regenerated from
committed artifacts: agreement with R / Stata on the same data, confidence
interval coverage in Monte Carlo, speed against the reference on the same
task, and the estimators that still have no evidence.

### Cross-language parity, made queryable

The tiers above are derived from an auditable **parity index**: every verified
function records what it was aligned against, to what tolerance, on which test,
and how closely it matched. Each row traces to a committed test artifact (the
pinned StatsPAI ↔ R ↔ Stata harness, version-locked via `renv.lock` + per-run
provenance) — nothing is asserted from memory.

```python
import statspai as sp

s = sp.parity_status("feols")
print(s)
# feols: bit-exact vs fixest::feols [py/R/Stata] (headline rel_est 5.2e-15 within rel_est<=1e-06, rel_se<=1e-06)
s["reference_versions"]          # {'R': 'R version 4.5.2 (2025-10-31)', 'fixest': '0.14.0'}

sp.parity_summary()              # coverage counts, including the unverified gap
sp.parity_matrix(status="bit-exact")
```

Grades: `bit-exact` (headline relative error ≤ 1e-6 against a named R/Stata
reference), `aligned` (a documented, pre-registered looser tolerance),
`analytical-only` (recovers a known DGP truth or closed-form identity),
`external-replication` (reproduces published-paper numbers), and `unverified`
(registered but no parity evidence attached **yet** — the honest gap). The full,
auto-generated matrix is published at
[docs/parity.md](https://brycewang-stanford.github.io/StatsPAI/parity/).

For your own data, `sp.cross_validate` re-runs one estimand through every
independent engine installed locally and reports whether they agree:

```python
card = sp.datasets.card_1995()
cv = sp.cross_validate(card, "iv", y="lwage", endog=["educ"], instruments=["nearc4"],
                       covariates=["exper", "expersq", "black", "south", "smsa"])
print(cv.summary())
```

```text
Engine              Estimate     Std.Err                95% CI    status
------------------------------------------------------------------------
statspai             0.13229     0.04923      [0.0358, 0.2288]        ok
pyfixest             0.13229     0.04923      [0.0358, 0.2288]        ok
linearmodels         0.13229     0.04923      [0.0358, 0.2288]        ok
R::fixest            0.13229     0.04923      [0.0358, 0.2288]        ok
------------------------------------------------------------------------
VERDICT: ✓ AGREE   (4/4 engines ran)
```

Engines that are not installed (pyfixest, or R with `fixest`) are skipped. Every
engine is asked for the same variance estimator (including `cluster=` and
`vcov=`) and the same small-sample convention, so the standard errors are
compared as well as the point estimates.

Beyond point-parity, a Track-B coverage study runs `B=1000` Monte Carlo
replications per estimator and checks that 95% confidence intervals hit their
nominal rate on known-truth DGPs, against a 99% Wilson acceptance band of
`[0.935, 0.967]`. The fifteen materialized nominal rows (twelve known-truth DGPs) — OLS on an RCT (0.952),
a 2×2 DiD (0.955), strong-instrument IV (0.962), Callaway–Sant'Anna staggered
ATT (0.947), Sun–Abraham overall ATT (0.950 under the current and the pre-1.41 defaults), a two-way FE panel through `sp.panel` (0.948) and through `sp.fast.feols` (0.955),
entropy balancing (0.945), a causal-forest AIPW ATE at 2,000 trees (0.959), DML
IRM ATE (0.968), SDID with placebo SEs (0.928), sharp RD with the robust CI
(0.934), and DML PLR (0.949 with the default short stacking, 0.883 with gradient boosting, the default before 1.45) — each also record bias,
Monte Carlo SD and SE calibration. The SDID and RD shortfalls come with
calibrated SEs (RD's intervals equal R `rdrobust`'s draw by draw); the PLR
shortfall under gradient boosting is regularisation bias of the nuisances
(0.95 with the true nuisances); see `tests/coverage_monte_carlo/FINDINGS.md`. The committed artifacts live under
`tests/coverage_monte_carlo/results_b1000/`.

---

## Life Cycle

StatsPAI is in active development (PyPI status "Beta") and uses semantic
versioning. Releases add functions and optional parameters, but a stable
function is never broken without notice.
The old behaviour first warns (`DeprecationWarning`, or `FutureWarning` for
a changing default) for at least one minor release, and every such change
is listed in [MIGRATION.md](MIGRATION.md). A fix that changes returned
numbers is flagged as a correctness fix there and in the changelog. The 32
core entry points (`sp.list_functions(core=True)`) have snapshot-tested
signatures. A function marked `experimental` may change in any minor
release and makes no numerical-validation claim; the tiers above say how
far each function's numbers have been checked. The
[glossary](https://brycewang-stanford.github.io/StatsPAI/guides/glossary/)
defines these terms.

---

## Changelog

Release notes live outside the README:

- [CHANGELOG.md](CHANGELOG.md) for the full version history.
- [MIGRATION.md](MIGRATION.md) for deprecations and correctness fixes that
  change numbers.
- [Docs changelog page](https://brycewang-stanford.github.io/StatsPAI/changelog/)
  for the rendered documentation site.

The README is intentionally focused on first-time users.

---

## Paper

StatsPAI is described in a peer-reviewed paper in the *Journal of Open Source
Software* (2026, 11(125), 10604): <https://doi.org/10.21105/joss.10604>.
The reviewer-facing material prepared for that review remains the quickest
way to audit the package:

- [JOSS reviewer guide](docs/joss_reviewer_guide.md)
- [JOSS validation dossier](docs/joss_validation_dossier.md)
- [Design rationale and FAQ](docs/joss_reviewer_qa.md)
- [Examples](examples/)
- [Contributing](CONTRIBUTING.md)
- [Support](SUPPORT.md)

---

## Citation

If you use StatsPAI in research, cite the JOSS paper (preferred) and the
underlying method papers for each estimator. `sp.citation()` returns the paper
citation, `sp.citation(which="software")` the software entry with the version you have
installed, and
many result objects expose estimator-level citation helpers.

<p align="center">
  <a href="https://doi.org/10.21105/joss.10604"><img src="https://raw.githubusercontent.com/brycewang-stanford/StatsPAI/main/docs/logo/joss-paper-page.jpg" alt="The StatsPAI article page at the Journal of Open Source Software" width="720"></a>
  <br>
  <sub>The JOSS article page, published 3 September 2026</sub>
</p>

```bibtex
@article{wang2026statspaijoss,
  author  = {Wang, Biaoyue and Rozelle, Scott},
  title   = {StatsPAI: A Unified, Agent-Native Python Toolkit for
             Causal Inference and Applied Econometrics},
  journal = {Journal of Open Source Software},
  year    = {2026},
  volume  = {11},
  number  = {125},
  pages   = {10604},
  doi     = {10.21105/joss.10604},
  url     = {https://doi.org/10.21105/joss.10604}
}

@software{wang2026statspai,
  author  = {Wang, Biaoyue and Rozelle, Scott},
  title   = {StatsPAI: A Unified, Agent-Native Python Toolkit for
             Causal Inference and Applied Econometrics},
  year    = {2026},
  doi     = {10.5281/zenodo.19933900},
  url     = {https://doi.org/10.5281/zenodo.19933900},
  license = {MIT}
}
```

<p align="center">
  <a href="https://github.com/brycewang-stanford/StatsPAI"><img src="https://raw.githubusercontent.com/brycewang-stanford/StatsPAI/main/docs/logo/readme-footer.png" alt="StatsPAI - Agent-Native Causal Inference for Python. Scan the QR code to star the repository on GitHub" width="640"></a>
</p>

<!-- BEGIN statspai-ecosystem (generated from brycewang-stanford/ecosystem.json) -->

## StatsPAI ecosystem

- **Library.** [StatsPAI](https://github.com/brycewang-stanford/StatsPAI) (causal inference and econometrics in Python, checked against R and Stata)
- **Tools and evidence.** [stata-code](https://github.com/brycewang-stanford/stata-code) (lets coding agents, Jupyter and VS Code drive Stata) · [statspai-book](https://github.com/brycewang-stanford/statspai-book) (Causal Inference with AI Agents, a free online book in English and Chinese) · [awesome-econometric-books-with-code](https://github.com/brycewang-stanford/awesome-econometric-books-with-code) (econometrics textbooks redone in Python and checked against Stata, number by number) · [p-hacking-lab](https://github.com/brycewang-stanford/p-hacking-lab) (measures specification search by coding agents)
- **Skills and workflows.** [Auto-Empirical-Research-Skills](https://github.com/brycewang-stanford/Auto-Empirical-Research-Skills) (agent skills for empirical research) · [Awesome-Journal-Skills](https://github.com/brycewang-stanford/Awesome-Journal-Skills) (journal-specific skill packs) · [Free-Research-Crew](https://github.com/brycewang-stanford/Free-Research-Crew) (a crew of RA agents, you stay the PI) · [Paper-WorkFlow](https://github.com/brycewang-stanford/Paper-WorkFlow) (staged workflow from idea to draft)

<!-- END statspai-ecosystem -->

---

## License

MIT. See [LICENSE](LICENSE).
