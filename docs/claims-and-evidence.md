---
description: Every public claim StatsPAI makes about itself, the evidence behind it, and the command that re-checks it.
---

# Claims and evidence

This page lists what StatsPAI says about itself on its website, README, PyPI
page, documentation and MCP listing, and how each statement can be checked.
A statement that cannot be checked here should not appear elsewhere. If you
find one, please [open an issue](https://github.com/brycewang-stanford/StatsPAI/issues).

Last reviewed in full: **2026-12-31** (the agent clients were last tested on
the dates given below). Counts are those of StatsPAI 2.0.1 and are regenerated
at each release; the commands give the live values.

## What StatsPAI is

> **StatsPAI is an open-source, agent-native Python toolkit for econometrics
> and causal inference, validation-tiered against Stata and R. An AI agent can
> run the analysis, and you can check what it did.**

| Claim | Evidence | Re-check |
| --- | --- | --- |
| Open source, MIT licence | [`LICENSE`](https://github.com/brycewang-stanford/StatsPAI/blob/main/LICENSE); no GPL / AGPL runtime dependencies (project rule) | `pip show statspai` → `License-Expression: MIT` |
| Python 3.10–3.13 | `requires-python = ">=3.10"`; CI matrix | `python -c "import statspai"` on each version |
| One import covers the API | every public function is `sp.<name>` | `sp.list_functions(kind="function")` |
| 2,278 registered functions, 98 submodules (2.0.1) | the function registry | `python scripts/registry_stats.py` |
| Agent-native: every public function has a machine-readable schema | `schemas/functions.json`, `sp.function_schema(name)` | `sp.function_schema("feols")` |
| Agent-native: an MCP server ships with the package | `statspai-mcp` console script, `server.json` | `statspai-mcp --version`; `statspai mcp doctor` |
| Structured results | every result class has `to_dict`, `violations`, `next_steps`, `result_card`, `cite` | `scripts/result_protocol_audit.py --check` |
| A study can be declared in a file, run, and checked by someone else (from 1.56.0) | [study protocol guide](guides/study_protocol.md); `tests/test_study_protocol.py` edits every file of a finished study and expects the check to fail. Not caught: estimates made outside the record | `statspai protocol verify <folder>` |
| With a true effect of zero, the declared analysis was significant in 5.3% of 1,000 simulated samples and the best of 72 valid regressions in 39.8% | a simulation of one search rule, not a measurement of agents or researchers; seed fixed in the script | `python examples/protocol_vs_search.py --datasets 1000` |
| Peer-reviewed software paper | Wang and Rozelle (2026), *Journal of Open Source Software* 11(125), 10604, [doi:10.21105/joss.10604](https://doi.org/10.21105/joss.10604) | `sp.citation()` |

## Numerical evidence

"Validation-tiered" means each function carries a grade saying what its
numbers have been checked against. The first two rows are comparisons with
other software: R or Stata for 1,212 estimators, only a Python package or
Matlab code for 14. The [parity matrix](parity.md) explains every comparison
looser than 1e-6, and says for each estimator compared with one of R and Stata
what the other one gives.

| Grade | Meaning | Estimators (StatsPAI 2.0.1) |
| --- | --- | ---: |
| `bit-exact` (T2) | matches a named reference on identical data, estimate and SE relative error ≤ 1e-6 | 843 |
| `aligned` | matches within a documented, looser tolerance, or in distribution over seeds for a random estimator | 383 |
| `analytical-only` | recovers a known true value on a deterministic design | 123 |
| `external-replication` | reproduces numbers from a published paper | 4 |
| `unverified` | registered API with no numerical evidence attached yet | 2 |

Re-check with `sp.parity_summary()`, or for one function
`sp.parity_status("feols")` (reference, tolerance, test file). The full table
is the [parity matrix](parity.md); interval coverage and speed, including
failures, are in the [evidence scorecard](scorecard.md).

The README's staggered-DiD table (added 2026-12-17) names ten functions and
the R package each is checked against. Every one of them is graded
`bit-exact`; re-check with `sp.parity_status("<name>")` for each name in the
table.

**The sentence about the whole package** is built by the software, with its
date:

> As of 31 December 2026, 1,212 of the 1,355 estimators in StatsPAI 2.0.1
> have been compared with a run of R or Stata, and each of the other 143 has a
> recorded reason. Every difference above one part in a million is explained.

`sp.parity_summary()["claim"]` returns it from the ledgers. It returns no
sentence while an estimator has neither a comparison nor a recorded reason,
while a difference above 1e-6 has no explanation, or while the other of the
two programs has not been looked at; `claim["open"]` then names the functions.
Two limits belong to it. A comparison covers the data and the options it ran,
not every input. And "no counterpart" rests on a search of SSC, CRAN and the
Stata repositories on GitHub on that date; new packages are looked for every
month (`scripts/parity_catalogue_scan.py`).

**Wording rule.** Say "matches Stata / R" only for a function graded
`bit-exact` or `aligned`, and name the reference. Do not describe the whole
package as "matching Stata and R", and do not say "100% identical". For the
package as a whole, use the sentence above and no other.

## Agent integration

| Claim | Evidence | Re-check |
| --- | --- | --- |
| Works with Claude Code | tested 2026-11-12: tools listed and `ivreg` called from a Claude Code session | [AI agents and MCP](tasks/ai-agents-mcp.md) |
| Works with any stdio MCP client | tested 2026-11-12 against StatsPAI 1.43.0 from PyPI in a fresh environment: `initialize`, `tools/list`, `tools/call` | same page |
| Claude Desktop, Cursor, Windsurf, VS Code, Codex | `statspai mcp config` generates their entries; not re-tested end to end on that date | `statspai mcp config --client <name>` |

## Performance

| Claim | Evidence | Re-check |
| --- | --- | --- |
| HDFE timings relative to `fixest` and `pyfixest` | [performance guide](guides/performance.md), with hardware, versions and load average recorded | `python benchmarks/run_all.py` |

No other speed claim is made. "Fastest" is not claimed.

## Claims we do not make

- "The first" or "the only" agent-native econometrics library: not
  established, so not claimed.
- "Best" Python econometrics library: the
  [library comparison](tasks/python-econometrics-libraries.md) explains where
  other packages are the better choice.
- "Replaces Stata / R" without qualification: StatsPAI offers a replacement
  path for many workflows, with the evidence grades above.
- User counts, ratings or endorsements.
