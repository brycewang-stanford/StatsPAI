---
description: Let Claude Code, Codex, Cursor, Gemini CLI, WorkBuddy or another MCP client run econometrics with StatsPAI - install, register the MCP server, add the skill, verify it, and keep results reproducible. Tested commands and a compatibility table.
---

# Econometrics with AI agents: Claude Code, Codex, Cursor, Gemini CLI, WorkBuddy and MCP

**Short answer.** Install StatsPAI, run `statspai mcp config --client
claude-code` (or `cursor`, `claude-desktop`, `vscode`, `windsurf`, `codex`) to
get the exact registration command for your client, then `statspai mcp doctor`
to confirm the client launches the StatsPAI you just installed. The agent can
then discover estimators, fit models on your local files and read structured
results (estimate, SE, CI, diagnostics, failed assumption checks, suggested
next steps, citations) instead of parsing printed tables. Agents that write
Python can skip MCP and call the same functions directly; `AGENTS.md` and
`llms.txt` describe how.

## 1. Install and register

**Let the agent do it.** Paste this request into the agent you want to use;
it runs the steps in this section itself and tells you what it installed:

```
--8<-- "docs/assets/agent-install-request.txt"
```

The same request is at
[agent-install-request.txt](../assets/agent-install-request.txt) for agents
that fetch it. **By hand**, the steps are:

```bash
pip install statspai
statspai mcp config --client claude-code
```

The second command prints the registration line for this interpreter, e.g.

```bash
claude mcp add --scope user statspai -- /path/to/python3 -m statspai.agent.mcp_server
```

It names the interpreter by absolute path on purpose. A client that starts
the bare `statspai-mcp` command runs whichever environment comes first on its
`PATH`, which can be an old StatsPAI from another project. Then check:

```bash
statspai mcp doctor
```

`doctor` lists every configured client, which StatsPAI version each one
actually imports, and runs a self-test (tool listing plus one regression).
For JSON-config clients, `statspai mcp config --client cursor --write` edits
the file in place and keeps a timestamped backup.

### Gemini CLI, WorkBuddy and other clients

- **Gemini CLI**: `statspai mcp config --client gemini` prints a
  `gemini mcp add --scope user statspai ...` line; `--write` merges the entry
  into `~/.gemini/settings.json` and keeps your other settings.
- **WorkBuddy** (Tencent): `statspai mcp config --client workbuddy --write`
  writes `~/.workbuddy/mcp.json`. Then open WorkBuddy's MCP settings and
  press **Trust** on `statspai`; an untrusted server's tools cannot be called.
  Do not edit `~/.workbuddy/.mcp.json` (leading dot): WorkBuddy regenerates it.
- **Trae, Cherry Studio, Cline and other clients with an `mcpServers` JSON
  block**: paste the block that `statspai mcp config --client cursor` prints
  into the client's MCP settings ("add manually"). These are not tested here.
- **Web chat (ChatGPT, claude.ai, Doubao on the web)**: these accept only
  remote servers and cannot start a program on your computer. Use a desktop
  or command-line client above, or ask the chat for StatsPAI code and run it
  yourself.

### The skill (optional, for clients that read `SKILL.md`)

StatsPAI ships an analysis skill that tells the agent the order of work
(design → estimate → audit → sensitivity → report) and which numbers to
report. Install it where your client looks for skills:

```bash
statspai skill install                                # Claude Code: ~/.claude/skills
statspai skill install --target ~/.workbuddy/skills   # WorkBuddy
statspai skill install --target ~/.gemini/skills      # Gemini CLI
```

### The Claude Code plugin (checks each estimator call)

In Claude Code, the plugin installs the skill and the MCP server, and it
switches on `sp.guard` for every command the agent runs. Each call of a main
estimator is then checked against its data before the fit (`sp.preflight`)
and read after it (`sp.audit`). When a check fails, the agent is told before
it writes its answer. Estimates are not changed.

```console
/plugin marketplace add brycewang-stanford/statspai-plugin
/plugin install statspai@statspai
```

The project's environment needs StatsPAI 1.57.0 or later. See
[The Claude Code plugin and `sp.guard`](../guides/claude_code_plugin.md).

## 2. Verify from the client

Ask the agent something concrete, for example: *"Using the StatsPAI tools, run
2SLS of lwage on educ instrumented by nearc4 with controls exper, expersq,
black, south, smsa on /data/card.csv, and report the first-stage F."* The
agent should call the `ivreg` tool and report an estimate of 0.132 (SE 0.049)
on the Card (1995) data. Restrict the folders the server may read with
`STATSPAI_MCP_DATA_ROOTS` in the client's `env` block; remote URLs stay off
unless you set `STATSPAI_MCP_ALLOW_REMOTE=1`.

## 3. Give the agent a protocol

An agent that may try specifications until one works will find one. Write
the study down first and let the agent run that file:

```bash
statspai protocol init study --design iv --y lwage --treat educ \
    --instruments nearc4 --covariates exper expersq black south smsa \
    --data card.csv --checkpoint
statspai protocol run study --data card.csv
statspai protocol verify study
```

The run stops at the checkpoint until a person answers, records every
estimate, and reports which ones the file did not declare. The MCP server
refuses to answer a checkpoint. See
[Study protocols](../guides/study_protocol.md) for the file and for what the
check cannot show. Protocols need StatsPAI 1.56.0 or later.

## 4. The same thing from Python

Agents that write and run code use the registry directly:

```python
import statspai as sp

hits = sp.search_functions("staggered adoption event study")
print(sorted(h["name"] for h in hits[:3]))
card = sp.describe_function("callaway_santanna")   # assumptions, failure modes, alternatives
print(card["alternatives"][:3])

r = sp.ivreg("lwage ~ (educ ~ nearc4) + exper + expersq + black + south + smsa",
             data=sp.datasets.card_1995())
print({k: v for k, v in r.to_dict(detail="minimal").items() if k == "n_obs"})
```

```text
['callaway_santanna', 'event_study', 'sun_abraham']
['sun_abraham', 'did_imputation', 'sdid']
{'n_obs': 3010}
```

`r.violations()` lists failed assumption checks, `r.next_steps()` suggests
follow-ups, and `r.cite()` returns verified BibTeX. The
[agent API guide](../guides/agent_api.md) and the
[MCP workflow for economists](../guides/economist_mcp_workflow.md) cover the
full loop (detect design → estimate → audit → sensitivity → export).

## Compatibility

| Client | Status on 2026-11-12 | How |
| --- | --- | --- |
| Claude Code (VS Code extension) | **tested**: tools listed and `ivreg` called on a local CSV | `statspai mcp config --client claude-code` |
| Any stdio MCP client (protocol 2025-06-18 handshake) | **tested** with StatsPAI 1.43.0 from PyPI in a fresh environment: `initialize`, `tools/list` (45 tools in the default profile), `tools/call ivreg` → 0.13229 (SE 0.04923) | `statspai-mcp` or `python -m statspai.agent.mcp_server` |
| Claude Desktop, Cursor, Windsurf, VS Code, Codex | configuration generated by `statspai mcp config`; not re-tested end to end on this date | `statspai mcp config --client <name> [--write]` |
| Gemini CLI | registration line checked against gemini-cli's own `gemini mcp add` on 2026-12-16 (it rejects a `--` before the command, so none is printed) | `statspai mcp config --client gemini [--write]` |
| WorkBuddy | file location read from the WorkBuddy app on 2026-12-16; not tested end to end | `statspai mcp config --client workbuddy --write`, then Trust |

The server speaks MCP revisions 2024-11-05 through 2026-07-28
(`statspai-mcp --version` prints them).

## Ground rules for agent-run analyses

- **Data stays local.** The MCP server reads files on your machine; what the
  agent sends to its model provider is the tool output, which you can keep
  small with `detail="minimal"`. Do not point it at data you may not share
  with that provider.
- **Simulated example data is labelled.** Some bundled datasets are
  simulated replicas with real-study names; every frame carries
  `attrs["simulated"]`, and results on them say nothing about the real study.
- **Check the evidence grade.** `sp.parity_status(name)` tells the agent
  whether a function's numbers have been compared with Stata or R. An agent
  should say so when it uses one that has not.
- **Ask for the code.** A good agent answer includes the calls it ran, the
  StatsPAI version and the data hash (`data_provenance` in every MCP result),
  so a person can rerun it.

**Learn the method.** [Chapter 33](https://brycewang-stanford.github.io/statspai-book/chapters/33-directing-agents.html) and [Chapter 34](https://brycewang-stanford.github.io/statspai-book/chapters/34-crews-evaluation.html) of the free book
*Causal Inference with AI Agents*, with code in Python, Stata and R.

---

*Tested on 2026-11-12 (StatsPAI 1.43.0 from PyPI for the MCP checks, 1.43.1
for the Python block, which `tests/test_docs_task_pages.py` runs).
[Report a problem](https://github.com/brycewang-stanford/StatsPAI/issues).*
