# StatsPAI plugin for Claude Code

[StatsPAI](https://github.com/brycewang-stanford/StatsPAI) is an MIT-licensed
Python toolkit for econometrics and causal inference. This plugin checks the
regressions Claude runs for you, on your data, while they run.

## What it does

Once the plugin is installed, every Python command Claude runs has the
StatsPAI guard switched on. Each call of a main estimator (`sp.regress`,
`sp.feols`, `sp.panel`, `sp.did`, `sp.callaway_santanna`, `sp.sun_abraham`,
`sp.did_imputation`, `sp.rdrobust`, `sp.rd`, `sp.ivreg`, `sp.iv`, `sp.match`,
`sp.ebalance`, `sp.sbw`, `sp.dml`, `sp.synth`, `sp.sdid`) then does three
things.

1. **Before the fit**, `sp.preflight` checks the call against the data it was
   given. It checks that the columns exist, that the treatment is coded the way
   the estimator expects, that the panel has its periods and units, that
   instruments are not weak, that treated and control groups overlap, and that
   the sample is not too small.
2. **After the fit**, `sp.audit` reads the result. It says whether the
   conventional interval can be reported, should be replaced by a robust one,
   needs a caveat, or should not be reported at all. It also lists the
   robustness checks a referee would ask for that have not been run.
3. Both are printed in the command output as lines starting with
   `[statspai guard]`, and the fitted result keeps them as `result.guard`.

Estimates are never changed. When a fit needs attention, a hook repeats the
guard's lines to Claude before it writes its answer. A session hook tells
Claude how to act on them: fix a failed preflight instead of reporting the
number, follow the audit, and run the missing checks or say they were not run.

```text
[statspai guard] sp.did | preflight PASS | audit report_with_caveat | checks 2/4
[statspai guard]   audit: the pre-trend test has power 0.18 against a linear differential trend ...
[statspai guard]   missing honest_did -> sp.honest_did
[statspai guard]   full preflight and audit: result.guard
```

The plugin also bundles the `statspai-analysis` skill (pipelines for applied
economics, epidemiology and ML-based causal inference, journal-style tables,
Stata and R translation; run it yourself as `/statspai:statspai-analysis`)
and the StatsPAI MCP server.

## Requirements

- StatsPAI with the guard (`pip install -U statspai`) in the Python
  environment your project uses. At the start of each session the plugin
  reports which Python it found and whether its StatsPAI has the guard.
- `python3` on your `PATH` for the hooks. They use only the standard library.
- [uv](https://docs.astral.sh/uv/) for the MCP server, which starts with
  `uvx statspai==<version> mcp`.

## Install

```text
/plugin marketplace add brycewang-stanford/statspai-plugin
/plugin install statspai@statspai
```

## Settings

| Variable | Effect |
| --- | --- |
| `STATSPAI_GUARD=warn` | The default the plugin sets: fit every call and report what the checks found. |
| `STATSPAI_GUARD=strict` | Refuse a call whose preflight fails, before the estimator runs (`sp.PreflightFailed`). |
| `STATSPAI_GUARD=off` | Switch the guard off. |
| `STATSPAI_MCP_DATA_ROOTS` | Directories the MCP server may read data files from. Unset means any readable path. |
| `STATSPAI_MCP_PROFILE` | Size of the MCP tool list: `core`, `curated` (default) or `full`. |

Set `STATSPAI_GUARD` in the shell you start Claude Code from, and the plugin
keeps your value. The variable reaches the commands Claude runs in its shell.
A Jupyter kernel started elsewhere does not see it: call `sp.guard()` (or
`sp.guard("strict")`) after `import statspai as sp`.

## Limits

- The guard sees calls made through the `statspai` namespace (`sp.feols(...)`).
  A function imported from a submodule (`from statspai.fixest import feols`)
  is not checked.
- A passing preflight and audit do not prove a design is right. They catch
  problems that can be read from the data and the fit.

## Data handling

Everything runs locally. The hooks read the output of the commands Claude
runs and send nothing anywhere. The MCP server reads the files you point it
at over stdio.

## Links

- Guide: <https://brycewang-stanford.github.io/StatsPAI/guides/claude_code_plugin/>
- Issues: <https://github.com/brycewang-stanford/StatsPAI/issues>
- License: MIT
