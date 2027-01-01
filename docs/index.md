---
title: Agent-native Python econometrics and causal inference you can check
description: Open-source, agent-native Python toolkit for econometrics and causal inference - DiD, IV, RD, synthetic control, fixed effects, DML. An AI agent runs the analysis, a study protocol records every estimate, and each function is validation-tiered against Stata and R.
---

# StatsPAI

**StatsPAI is an open-source, agent-native Python toolkit for econometrics
and causal inference: an AI agent can run the analysis, and you can check
what it did.** Researchers and agents use the same API. One
`import statspai as sp` covers regression with robust and clustered standard
errors, high-dimensional fixed effects, instrumental variables, staggered
difference-in-differences, regression discontinuity, synthetic control,
matching, double machine learning and more, with tables exported to Word,
Excel and LaTeX. Every function is registered with a machine-readable schema,
and a bundled MCP server exposes the estimators to agent clients such as
Claude Code and Cursor. Each function also carries an evidence grade saying
whether its numbers have been checked against Stata or R on identical data,
against a known truth, or not yet.

```bash
pip install statspai
```

Or let your coding agent do it: paste
[this request](getting-started.md#1-install) into Claude Code, Codex,
WorkBuddy or Cursor and it installs StatsPAI and connects the MCP server.

```python
import statspai as sp

card = sp.datasets.card_1995()            # Card (1995) NLSYM extract, real data
iv = sp.ivreg("lwage ~ (educ ~ nearc4) + exper + expersq + black + south + smsa",
              data=card)
print(iv.summary())                       # educ 0.1323 (0.0492), first-stage F 16.7
sp.parity_status("ivreg")                 # matches R AER::ivreg within 1e-6
```

## Start from your task

| I want to… | Start here |
| --- | --- |
| run a staggered difference-in-differences and event study | [Difference-in-differences](tasks/difference-in-differences.md) |
| compare Python packages on the same data | [Staggered DiD](tasks/staggered-did-python-packages.md) · [fixed effects](tasks/fixed-effects-python-packages.md) · [IV](tasks/iv-python-packages.md) · [RD](tasks/rd-python-packages.md) · [synthetic control](tasks/synthetic-control-python-packages.md) · [double machine learning](tasks/dml-python-packages.md) |
| absorb fixed effects with clustered SEs (`reghdfe`, `fixest`) | [Fixed effects](tasks/fixed-effects.md) |
| run 2SLS and check instrument strength | [IV / 2SLS](tasks/iv-2sls.md) |
| estimate a regression discontinuity | [Regression discontinuity](tasks/regression-discontinuity.md) |
| run synthetic control or synthetic DiD | [Synthetic control](tasks/synthetic-control.md) |
| run double machine learning | [Double machine learning](tasks/double-machine-learning.md) |
| export regression tables (`esttab`, `outreg2`) | [Regression tables](tasks/regression-tables.md) |
| move from Stata | [From Stata to Python](tasks/stata-to-python.md) · [from R](guides/migration-from-r.md) |
| let an AI agent run the analysis | [AI agents and MCP](tasks/ai-agents-mcp.md) |
| fix the analysis in advance and let others check it | [Study protocols](guides/study_protocol.md) |
| compare Python libraries | [Choosing a library](tasks/python-econometrics-libraries.md) |
| learn causal inference from the start, or teach it | the free book [*Causal Inference with AI Agents*](https://brycewang-stanford.github.io/statspai-book/) |

中文读者可以从[中文任务页](zh/tasks/index.md)开始，代码与英文页相同。想系统学习，可以读[中文版教材](https://brycewang-stanford.github.io/statspai-book/zh/)。

## Let an agent run it, and check what it did

A [study protocol](guides/study_protocol.md) is one editable file that names
the primary analysis, its variations, the checks with their thresholds and
the points where a person has to agree. `sp.run_protocol` follows it and
records every estimate. `statspai protocol verify` lets anyone check the
record and run the study again. It shows which estimates were declared in
advance and which were not. It cannot show what was run outside the record,
or whether an identifying assumption is true. Protocols need
StatsPAI 1.56.0 or later.

## When to use something else

At a glance: 2,279 registered functions across 99 submodules (live count:
`python scripts/registry_stats.py`). StatsPAI is broad, and its evidence is
uneven across that breadth. Of the 1,356 estimators, 1,213 have been compared
with R or Stata and 14 only with a Python package or Matlab code; 127 are
checked against known truths or published results only, and 2 have no
numerical evidence (`sp.parity_summary()`, StatsPAI 1.71.0). If you need one
method only, a focused library with a longer track record may suit you better; the
[library comparison](tasks/python-econometrics-libraries.md) says which. What
StatsPAI claims about itself, and how to check each claim, is in
[claims and evidence](claims-and-evidence.md).

**Cite**: Wang and Rozelle (2026), *Journal of Open Source Software* 11(125),
10604, [doi:10.21105/joss.10604](https://doi.org/10.21105/joss.10604)
(`sp.citation()`). The current release and what changed are in the
[changelog](changelog.md).

## What's inside

### Release highlights (early era: v0.9.17 → v1.5.0)

> For everything after v1.5.0 — the P1 agent-native surface
> (`sp.causal_question`, `sp.paper()`, LLM-DAG), cross-engine validation
> (`sp.cross_validate`), the parity index, and the v1.20.0 inference
> correctness batch — see the [changelog](changelog.md).

| Release | Focus | Headline |
| --- | --- | --- |
| **v1.5.0** | Interference / Conformal / Mendelian family consolidation | Three family guides (`interference_family`, `conformal_family`, `mendelian_family`) covering all 36 functions; three unified dispatchers `sp.mr(method=...)` / `sp.conformal(kind=...)` / `sp.interference(design=...)` with 91 aliases in total; two silent-wrong-numbers fixes — `mr_egger` slope t(n−2) parity with `mr_pleiotropy_egger` (anti-conservative CIs at small `n_snps` before fix) and `mr_presso` MC p-value floor at `1/(B+1)` (no more `p = 0`). Breaking: `sp.mr` is now a dispatcher function, not a module alias. Registry coverage fixes for 5 previously-unregistered family functions. |
| **v1.4.2** | Correctness patches + Proximal / QTE / Causal-RL family guides | `sp.dml_model_averaging` √n SE scaling bug (CIs were √n × too wide) + `sp.gardner_did` event-study reference-category contamination (pre-trend bias ~0.3). Three family guides. No breaking changes. |
| **v1.4.1** | v3-frontier Sprint 3 (AKM SE + Claude thinking + test suites + docs) | `sp.shift_share_political_panel(cluster='shock')` — panel-extended Adão-Kolesár-Morales (2019) shock-cluster variance (Park 2026); `sp.causal_llm.anthropic_client(thinking_budget=N)` — Claude 4.5 / Opus 4.7 extended-thinking API; 10-check assimilation parity suite + 11-test MAS integration suite with 3 Claude thinking block-splitter tests; two new MkDocs guides (`shift_share_political_panel`, `causal_mas`). Strictly additive over v1.4.0. |
| **v1.4.0** | v3-frontier Sprint 2 (extensions + LLM SDK + docs) | `shift_share_political_panel` (Park 2026 multi-period); real LLM adapters `openai_client` / `anthropic_client` / `echo_client` for Causal MAS; `particle_filter` backend for `assimilative_causal` (non-Gaussian / nonlinear); three new MkDocs guides (`synth_experimental`, `harvest_did`, `assimilative_ci`); 20 unused-import cleanups; CausalForest parity-test de-flake. |
| **v1.3.0** | v3-frontier sprint (Sprint 1 of 知识地图 v3) | 11 frontier methods: synthetic-control experimental design (released as Abadie-Zhao; attribution corrected in 1.30.0, see CHANGELOG), CJM RBC bootstrap for `rdrobust`, Kwak-Pleasants evidence-without-injustice fairness test, JAMA/BMJ TARGET manuscript renderer, Borusyak harvest-DiD, Zorzetto ordinal / factor-exposure BCF, multi-agent causal discovery (`causal_mas`), Park-Xu political shift-share IV, state-space `causal_kalman`. 35 new tests, 869 registered functions, zero regressions. `tabulate` promoted to core dep. |
| **v1.0.1** | Post-review correctness + NEEDS_VERIFICATION closeout | All Critical / High / Medium findings from the independent code-review-expert pass on v1.0 frontier modules fixed and pinned by regression tests. Abadie κ-weighted complier QTE now implemented for `beyond_average_late`; `bridge.surrogate_pci` path B now a genuine dual-path (arm-specific counterfactual bridge), not OLS-tautology. 2 706+ tests passing. |
| **v1.0.0** | Research-frontier capstone | `sp.bridge` (6 bridging theorems), `sp.fairness`, `sp.surrogate`, `mr_multivariable`/`mr_mediation`/`mr_bma`, PCMCI/LPCMCI/DYNOTEARS, conformal frontiers (debiased/density/fair/multi-DP), proximal frontiers, sequential SDID, BCF longitudinal, LTMLE survival, ML bounds, JAMA/BMJ 2025 TARGET Statement 21-item reporting checklist. |
| **v0.9.17** | Three-school completion | `sp.epi` (OR/RR/MH/standardization/Bradford-Hill/ROC/kappa), `sp.longitudinal` (MSM/g-formula/IPW unified + safe regime DSL), `sp.question` (estimand-first DSL), full MR diagnostic suite, DAG `recommend_estimator()`, unified `result.sensitivity()`, `preregister()` + `load_preregister()`. |
| **v0.9.3** | Frontier + Multilevel + GLMM + Trinity | `sp.frontier` / `sp.xtfrontier` full Stata/R parity; `sp.zisf`, `sp.lcsf`, `sp.malmquist`; `sp.mixed` lme4-grade; GLMMs with AGHQ; `sp.dml(model='pliv')`, `sp.mixlogit`, `sp.ivqreg`; `sp.verify` posterior verification. |
| **v0.9.2** | Decomposition | 18 methods under `sp.decompose(method=...)`. |
| **v0.9.1** | Regression discontinuity | 18+ estimators across 14 modules. |
| **v0.9.0** | Synthetic control | 20 SCM estimators + 6 inference strategies. |

### Methodological coverage

**Regression & panel.** OLS / IV / panel / GLM; fixed-effect high-
dimensional estimation; GMM; quantile regression; instrumental-variable
quantile regression (`sp.ivqreg`); mixed logit (`sp.mixlogit`).

**Difference-in-differences (10+ variants).**
`sp.callaway_santanna` (DR/IPW/REG), `sp.aggte` with Mammen uniform
bands, `sp.sun_abraham`, `sp.bjs` (Borusyak-Jaravel-Spiess imputation),
`sp.did_multiplegt` (de Chaisemartin-D'Haultfoeuille), `sp.etwfe`,
`sp.bacon_decomposition`; sensitivity via `sp.honest_did`, `sp.breakdown_m`;
one-call `sp.cs_report` with Markdown / LaTeX / Excel export.

**Regression discontinuity (18+ estimators).**
`sp.rdrobust` (CCT sharp/fuzzy/kink with bias-corrected robust CI),
`sp.rd2d` (2D/boundary), `sp.rkd`, `sp.rdit`, multi-cutoff and
multi-score designs, `sp.rd_honest` (Armstrong-Kolesar), local
randomization (`sp.rdrandinf`, `sp.rdwinselect`, `sp.rdsensitivity`),
`sp.rddensity`, ML-based CATE (`sp.rd_forest`, `sp.rd_boost`,
`sp.rd_lasso`), Angrist-Rokkanen extrapolation, `sp.rdpower`,
`sp.rdsampsi`, bundled `sp.rdsummary` dashboard.

**Synthetic control (20 estimators).**
Classical SCM, SDID, Augmented SCM (ASCM), Bayesian SCM (MCMC), BSTS
and CausalImpact (Kalman smoother), Penalized SCM (Abadie-L'Hour),
Forward-DID, cluster SCM, sparse (LASSO) SCM, kernel and kernel-ridge
SCM, staggered synthetic control, multi-outcome SCM; research workflow:
`sp.synth_compare`, `sp.synth_recommend`, `sp.synth_power`,
`sp.synth_mde`, `sp.synth_sensitivity`, `sp.synth_report`.

**Decomposition analysis (18 methods).**
Mean: `sp.oaxaca` (5 reference coefficients), `sp.gelbach`,
`sp.fairlie`, `sp.bauer_sinning`, `sp.yun_nonlinear`.
Distributional: `sp.rifreg`, `sp.ffl_decompose`, `sp.dfl_decompose`,
`sp.machado_mata`, `sp.melly_decompose`, `sp.cfm_decompose`.
Inequality: `sp.subgroup_decompose`, `sp.shapley_inequality`,
`sp.source_decompose`.
Demographic: `sp.kitagawa_decompose`, `sp.das_gupta`.
Causal: `sp.gap_closing`, `sp.mediation_decompose`,
`sp.disparity_decompose`. Unified entry: `sp.decompose(method=…)`.

**Stochastic frontier (v0.9.3).**
`sp.frontier` cross-sectional with half-normal / exponential /
truncated-normal, heteroskedastic `usigma` / `vsigma`, Battese-Coelli
(1995) determinants `emean`, Battese-Coelli (1988) TE and JLMS,
Kodde-Palm LR mixed-$\bar\chi^2$ test, bootstrap unit-efficiency CI.
`sp.xtfrontier` panel with Pitt-Lee (1981), BC92 time-decay, BC95, Greene
(2005) TFE/TRE with Dhaene-Jochmans (2015) jackknife. `sp.zisf`,
`sp.lcsf`, `sp.malmquist` (M = EC × TC), `sp.translog_design`.

**Multilevel / mixed-effects (v0.9.3).**
`sp.mixed` linear mixed models with unstructured G default, three-level
nested, BLUP posterior SEs, Nakagawa-Schielzeth $R^2$. GLMMs
(`sp.melogit`, `sp.mepoisson`, `sp.meglm`, `sp.megamma`, `sp.menbreg`,
`sp.meologit`) via Laplace or adaptive Gauss-Hermite quadrature
(`nAGQ>1` matches Stata `intpoints()` and R `lme4::glmer`).
`sp.icc` with delta-method CI; `sp.lrtest` with Self-Liang boundary
correction.

**Modern ML causal.**
Double/debiased ML (`sp.dml` with PLR / IRM / PLIV); causal forests;
meta-learners (S / T / X / R / DR); TMLE and Super Learner; neural
causal (TARNet, CFRNet, DragonNet); causal discovery (NOTEARS, PC,
LiNGAM, GES); policy trees; Bayesian causal forests; matrix
completion; conformal causal inference; dose-response; dynamic-
treatment regimes; interference / spillover.

**Spatial, time-series, survival, survey, bunching, Mendelian.**
Spatial econometrics (weights, ESDA, ML/GMM, GWR/MGWR, spatial panel);
time-series (ARIMA, VAR, BVAR, GARCH, cointegration, local
projections, structural break); survival (Cox, AFT, frailty); survey
calibration and complex-survey regression; bunching; Mendelian
randomization.

**Sensitivity analysis.**
Oster bounds; sensemakr; E-values; Rosenbaum bounds; Manski bounds;
`sp.spec_curve()` specification curve analysis;
`sp.robustness_report()` one-call battery.

### Smart Workflow

```python
# Recommend estimators + run posterior verification
rec  = sp.recommend(df, y='y', treatment='d', verify=True)
rec.summary()                # ranked estimators with verify_score
rec.plot('verify_radar')     # visual stability check
```

### Agent-facing API

Registered functions are discoverable programmatically:

```python
sp.list_functions(category='did')        # enumerate methods
sp.describe_function('rdrobust')         # natural-language description
sp.function_schema('dml')                # JSON schema: args, types, returns
```

## Installation

=== "Ask your coding agent"

    In Claude Code, Codex, WorkBuddy, Cursor, Gemini CLI or any agent that can
    run commands on your computer, paste:

    ```
    --8<-- "docs/assets/agent-install-request.txt"
    ```

    The agent installs StatsPAI into the project's environment, connects the
    MCP server and the analysis skill where its client supports them, and
    reports the version it installed. Web chats (ChatGPT, claude.ai, Doubao
    on the web) cannot run programs on your computer: use a desktop or
    command-line agent, or install it yourself. The same request is at
    [agent-install-request.txt](assets/agent-install-request.txt) for agents
    that fetch it.

=== "Install it yourself"

    ```bash
    pip install statspai                       # core
    pip install 'statspai[plotting]'           # seaborn + plotly (matplotlib is core)
    pip install 'statspai[fixest]'             # pyfixest HDFE
    pip install 'statspai[deepiv]'             # PyTorch (Deep IV, TARNet)
    pip install 'statspai[text]'               # sentence-transformers for sbert
    ```

## Citation

If you use StatsPAI in research, please cite the JOSS paper (preferred) together
with the underlying papers implemented by each estimator — `sp.citation()`
returns the paper entry, `sp.citation(which="software")` the versioned
software entry, and many result objects expose a `.cite()` method for the
estimator-level reference:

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
  version = {1.40.2},
  doi     = {10.5281/zenodo.19933900},
  url     = {https://doi.org/10.5281/zenodo.19933900},
  license = {MIT}
}
```

## Further reading

- [Changelog](changelog.md) — release history, including the critical
  frontier correctness fix in v0.9.3.
- [Choosing a DID estimator](guides/choosing_did_estimator.md) — how
  to pick between TWFE / CS / Sun-Abraham / BJS / multiple-groups DID.
- [Callaway–Sant'Anna staggered DID](guides/callaway_santanna.md) —
  end-to-end tutorial with `cs_report()` and honest sensitivity.
- [Synth guide](guides/synth.md) — synthetic control with inference
  and research workflow.
- [GitHub](https://github.com/brycewang-stanford/StatsPAI) —
  source, issues, and API reference.
