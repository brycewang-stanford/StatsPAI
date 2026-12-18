# The Claude Code plugin and `sp.guard`

When an AI agent writes and runs your regressions, the usual failure is not a
crash. It is a number that comes out fine and should not have been reported.
Missing-value codes may have been left in the outcome. The instrument may be
too weak to bound the effect. A two-way fixed effects event study may have
been run on staggered adoption. The StatsPAI plugin for Claude Code checks
each estimator call on the data it was given, and checks the fitted result,
while the agent's script runs.

## Install

```text
/plugin marketplace add brycewang-stanford/statspai-plugin
/plugin install statspai@statspai
```

The project's Python environment needs StatsPAI with the guard
(`pip install -U statspai`). The hooks run on any `python3` and use only the
standard library. At the start of each session the plugin tells the agent
which Python it found and whether its StatsPAI has the guard.

The plugin also bundles the `statspai-analysis` skill and the StatsPAI MCP
server. The server runs with `uv run --frozen` from a lockfile in the
plugin, which pins the StatsPAI release and every package it needs, so it
needs [uv](https://docs.astral.sh/uv/) and a Python 3.11, 3.12 or 3.13. Its
first start downloads the packages and can take a few minutes; later starts
take about 15 seconds on macOS. The hooks and the skill work without it.
The plugin collects nothing; see [Privacy](../privacy.md).

## What happens on each estimator call

The plugin sets `STATSPAI_GUARD=warn` for every command the agent runs. With
that variable set, `import statspai` switches on `sp.guard`, and each call of
a guarded estimator does three things.

1. **Before the fit**, [`sp.preflight`](agent_api.md) runs on the same data
   and arguments. It checks that the columns exist and that the treatment and
   cohort columns are coded the way the estimator expects. It checks the panel
   periods and the unit identifier, instrument strength, treated and control
   overlap, and sample size. It also flags missing-value codes left as numbers
   and exact duplicate records.
2. **After the fit**, `sp.audit` reads the result. Its verdict comes from
   `result.report()`. It says whether to report the conventional interval,
   report an adjusted one, report with a caveat, or not report a number. It
   also lists the robustness checks the design calls for that have not been
   run.
3. Both are printed to standard error and attached to the result as
   `result.guard`.

The guarded estimators are `sp.regress`, `sp.feols`, `sp.hdfe_ols`,
`sp.panel`, `sp.did`, `sp.did_2x2`, `sp.did_analysis`, `sp.callaway_santanna`,
`sp.sun_abraham`, `sp.did_imputation`, `sp.rdrobust`, `sp.rd`, `sp.ivreg`,
`sp.iv`, `sp.ebalance`, `sp.match`, `sp.sbw`, `sp.dml`, `sp.synth` and
`sp.sdid`.

The guard never changes an estimate. The estimator receives the same
arguments and returns the same numbers, bit for bit, as without the guard.

## Reading the output

A fit with nothing to report prints one line:

```text
[statspai guard] sp.feols | preflight PASS | audit report | checks 3/3
```

Anything else prints a short block. Here the instrument is too weak:

```text
[statspai guard] sp.ivreg | preflight WARN | audit do_not_report | checks 0/2
[statspai guard]   preflight warn first_stage_strength: Very weak first stage for 'd': F = 2.09 < 10 ...
[statspai guard]   audit: the instrument is too weak (first-stage F = 2.1) to bound the effect: the 95% weak-instrument-robust set is unbounded.
[statspai guard]   failed weak_instrument
[statspai guard]   missing anderson_rubin_ci -> sp.anderson_rubin_ci
[statspai guard]   full preflight and audit: result.guard
```

Here the outcome still has missing-value codes in it:

```text
[statspai guard] sp.regress | preflight WARN | data issues 2 | audit no_rule | checks 1/3
[statspai guard]   data: possible missing-value codes left as numbers: wage == -99 (41 rows). Recode them to missing before estimating.
[statspai guard]   data: 14 exact duplicate row(s) (1.8% of the data): ...
```

The header fields are, in order:

| Field | Values |
| --- | --- |
| call | the estimator, as `sp.<name>` |
| preflight | `PASS`, `WARN`, `FAIL`, or `not applicable` when the call names its data in a way preflight does not read |
| data issues | present when the data hygiene checks found something |
| audit | the verdict's action: `report`, `report_adjusted`, `report_with_caveat`, `do_not_report`, `review_failed_checks`, `no_rule` |
| checks | audit checks passed out of those that apply |

A call that raises prints `raised <Exception>` instead of the audit, when its
preflight was not a clean pass, because the preflight often says why. Under
strict mode a refused call prints `refused (strict mode)`.

When a command's output contains a flagged fit, the plugin's `PostToolUse`
hook repeats the flagged header lines to the agent as context it has to act
on before it answers. When one command fits more than ten models, the hook
reminds the agent to report all of the specifications, not only the one it
likes best.

## Modes

| `STATSPAI_GUARD` | Effect |
| --- | --- |
| `warn` (the plugin's default) | Fit every call and report what the checks found. |
| `strict` | Refuse a call whose preflight is `FAIL` before the estimator runs, with `sp.PreflightFailed`. |
| `off` | Switch the guard off. |

A value set in the shell that starts Claude Code is kept by the plugin.

## Using the guard without the plugin

The guard is part of the library. Switch it on in a script or notebook:

```python
import statspai as sp

sp.guard()                 # warn mode, for the rest of the process
sp.guard("strict")         # refuse calls whose preflight fails
sp.guard("off")

with sp.guard("strict"):   # only inside the block
    fit = sp.did(df, y="y", treat="first_treat", time="year", id="unit")

fit.guard["preflight"]["verdict"]
fit.guard["audit"]["verdict"]
```

`sp.guard(quiet=True)` attaches `result.guard` without printing. A Jupyter
kernel does not see a variable set after it started, so call `sp.guard()` in
the notebook.

## Limits

- The guard sees calls made through the `statspai` namespace: `sp.feols(...)`,
  or `from statspai import feols` after the guard is on. A function imported
  from a submodule (`from statspai.fixest import feols`) is not checked.
- When one guarded estimator calls another, only the outer call is checked.
- A preflight or audit that breaks never fails your call. The failure is
  recorded as a `WorkflowDegradedWarning` and the fit is returned.
- Passing the checks does not show that a design is right. The checks catch
  what can be read from the data and from the fit.

## See also

- [Agent-native API](agent_api.md): `sp.preflight`, `sp.audit`, `sp.detect_design`.
- [Study protocols](study_protocol.md): declare the analysis in advance and
  check that the run followed it.
