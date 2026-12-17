# Agent-native API surface (v1.9.0)

StatsPAI v1.9.0 ships a 12-piece API surface designed for the case
where the **caller is a language-model agent** — Claude Code, Cursor,
Copilot CLI, or a custom workflow that uses StatsPAI through the
[Model Context Protocol](https://modelcontextprotocol.io). The
underlying estimators are unchanged; what's new is everything around
them: shape detection, pre-flight checks, structured exceptions,
token-budgeted serialization, missing-evidence audits, multi-format
citations, deterministic RNG sessions, MCP prompts, and a one-line
dashboard view.

This guide is a quickstart for agent authors. Human researchers can
use these too — they just turn out to be the right primitives for
agents to chain.

---

## Why agent-native?

When an LLM is the caller, three things differ from human use:

1. **The agent can't see the DataFrame.** It needs APIs that report
   structure (panel? RD running variable? cross-section?) without a
   visualisation step.
2. **Token budget matters per call.** A 4 000-character "tidy
   summary" may be useful to a notebook but burns context the agent
   needs for reasoning. We expose every result at three sizes —
   `minimal` / `standard` / `agent` — and an even smaller one-line
   `brief()`.
3. **Errors should be machine-readable.** A free-text "weak
   instrument F=2.1, try LIML" is great for a human but the agent
   has to regex-parse it. v1.9.0's exception envelope ships
   `error_kind` / `recovery_hint` / `diagnostics` /
   `alternative_functions` as discrete fields.

Everything below is additive — no estimator numerical path changed,
default behaviour is byte-identical to v1.8.0.

---

## The 12-piece surface at a glance

```python
import statspai as sp

# Discovery — "what is this data?"
sp.detect_design(df)                       # cross-section / panel / RD
sp.preflight(df, "did", y=..., treat=...)  # cheap pre-estimation check
sp.examples("did")                         # runnable code snippets

# Estimation — unchanged, plus richer envelope
result = sp.did(df, y='y', treat='t', time='post')

# Serialization — pick payload size per call
result.to_dict(detail="minimal")           # ~150 tokens — answer only
result.to_dict(detail="standard")          # ~250 tokens — coefs + diagnostics
result.to_dict(detail="agent")             # ~620 tokens — + violations + next_steps
result.brief()                             # ~95 chars — dashboard view

# Reviewer-grade follow-up
sp.audit(result)                           # what robustness checks are missing?
result.cite(format="apa")                  # APA / BibTeX / JSON citations
sp.bib_for(result)                         # structured citation dict

# Reproducibility
with sp.session(seed=42):
    result_a = sp.did(df, ...)             # deterministic across runs
    result_b = sp.bayes_did(df, ...)
```

---

## End-to-end agent workflow

Concrete example: an agent receives an unfamiliar CSV and is asked
"is there a treatment effect?". Five calls, each with a clear
purpose:

```python
import statspai as sp
import pandas as pd

df = pd.read_csv("/path/to/dataset.csv")

# 1. Identify the study design.
design = sp.detect_design(df)
# {'design': 'panel', 'confidence': 1.0,
#  'identified': {'unit': 'firm_id', 'time': 'year'}, ...}

# 2. Pre-flight a candidate estimator before paying for it.
report = sp.preflight(df, 'did',
                      y='sales', treat='treated', time='year')
if report['verdict'] == 'FAIL':
    # The verdict carries structured failure info — agent can
    # decide whether to fix args, switch method, or stop.
    for c in report['checks']:
        if c['status'] == 'failed':
            print(f"  blocked by {c['name']}: {c['message']}")
    raise SystemExit
elif report['verdict'] == 'WARN':
    print("warnings present but proceeding")

# 3. Run the estimator. If it raises a structured StatsPAIError,
#    the MCP layer surfaces error_kind + alternative_functions.
result = sp.did(df, y='sales', treat='treated', time='year')

# 4. One-line dashboard summary for logs / multi-result loops.
print(result.brief())
# [Difference-in-Differences (2x2)]  estimand=ATT  est=0.412
# (se=0.087)  95% CI [0.241, 0.583]  ***  N=2,000

# 5. Reviewer checklist — which robustness checks are still
#    MISSING from the result's evidence base?
audit_card = sp.audit(result)
for c in audit_card['checks']:
    if c['status'] == 'missing' and c['importance'] == 'high':
        print(f"  follow-up: {c['suggest_function']}  ({c['name']})")
# follow-up: sp.pretrends_test  (parallel_trends)
# follow-up: sp.honest_did       (rambachan_roth)
```

The agent now has enough structured information to plan its next
call — no prose parsing, no "did you remember to test parallel
trends?" loops.

---

## Token-budget control

Every fitted result exposes the same payload at three sizes. Agents
choose per call:

| level       | shape                                             | typical size |
| ----------- | ------------------------------------------------- | -----------: |
| `brief()`   | one-line string (`[METHOD] estimand= est=… ci ⚠`) |     ~95 char |
| `"minimal"` | dict: method / estimand / estimate / SE / CI / N  |  ~150 tokens |
| `"standard"`| `"minimal"` + scalar diagnostics + detail rows    |  ~250 tokens |
| `"agent"`   | `"standard"` + violations + next_steps            |  ~620 tokens |

```python
result.to_dict()                       # = "standard" (legacy default)
result.to_dict(detail="minimal")       # cheap sub-step
result.to_dict(detail="agent")         # full agent envelope
```

Through MCP, the same control is exposed as a `detail` argument on
every `tools/call`:

```json
{
  "method": "tools/call",
  "params": {
    "name": "did",
    "arguments": {
      "data_path": "/abs/path.csv",
      "y": "sales", "treat": "treated", "time": "year",
      "detail": "minimal"
    }
  }
}
```

---

## `result.report()` — what to report

`violations()` lists what is wrong with a fit. `report()` goes one step
further and answers the question an agent actually has: which estimate and
interval should be reported.

```python
r = sp.ivreg("y ~ x1 + (d ~ z)", data=df, robust="hc1")
rep = r.report()
rep["status"]        # 'conventional' | 'adjusted' | 'caution' | 'refuse'
rep["estimate"], rep["ci"], rep["ci_method"]
rep["basis"]         # the diagnostics behind the choice, as sentences
rep["conventional"]  # the fit's own estimate, SE and interval, unchanged
rep["alternatives"]  # every robust quantity computed on the way
```

| Design | Diagnostic that fires | Reported instead |
| --- | --- | --- |
| IV, one instrument | first-stage F below 104.7 | Anderson-Rubin set (tF interval under weights or clustering); refusal if unbounded |
| IV, several instruments | effective F below the 10% worst-case-bias critical value | LIML with the Anderson-Rubin set |
| Event-study DiD | pre-trend test rejects, or has under 80% power against the trend that would break the conventional interval | smoothness interval with M = 0 (the pre-period trend continues linearly) |
| RD | density test rejects | caution at 5%, refusal at 1% |
| Clustered regression | fewer than 30 clusters | inverted wild cluster bootstrap interval |
| AIPW / IPW / DML | more than 5% of propensities at the overlap bound | caution, with the effect on the overlap region as a labelled alternative |

The fit's own `estimate`, `se` and `ci` never change. `summary()` prints
the report at its foot when it differs from the fit, and
`to_dict(detail="agent")`, the MCP estimator replies and `sp.audit`
(`verdict`) carry it. Reports that resample the data (the wild bootstrap,
the overlap refit) find the frame the fit was called with; pass
`r.report(data=df)` when that frame is gone.

## `sp.audit(result)` — the missing-evidence view

`sp.audit()` is intentionally distinct from three neighbours:

| function                                | answers                                                                |
| --------------------------------------- | ---------------------------------------------------------------------- |
| `result.violations()`                   | "what evidence is **on the result and failing**?"                       |
| `result.next_steps()`                   | "what should the user **do next** to publish this result?"             |
| `sp.assumption_audit(result, data)`     | "given the data, do the assumptions actually hold?" (re-runs tests)     |
| `sp.audit(result)`                      | "what reviewer-grade evidence is **still missing** from this result?"   |

`audit` is read-only and runs in microseconds: it inspects
`result.model_info` for the diagnostics each method family
expects, and reports each as `passed` / `failed` / `missing`. Each
`missing` check carries a `suggest_function` so the agent knows
exactly what to call next.

```python
{
    "method": "did_2x2",
    "method_family": "did",
    "checks": [
        {
            "name": "parallel_trends",
            "question": "Are pre-treatment trends statistically parallel?",
            "status": "missing",
            "severity": "warning",
            "importance": "high",
            "suggest_function": "sp.pretrends_test",
            "rationale": "DID identification rests on parallel trends; "
                         "without a pre-trend test the design is "
                         "unfalsifiable.",
            ...
        },
        ...
    ],
    "summary": {"passed": 0, "failed": 0, "missing": 5, "n_total": 5},
    "coverage": 0.0,
}
```

`coverage` is `passed / n_total` — agents can sort multiple
results by reviewer-readiness.

---

## Citations: zero-hallucination, three formats

`result.cite(format=...)` and `sp.bib_for(result)` parse the
canonical BibTeX entry stored on the result class and reformat it.
Bibliographic facts come **only** from the parsed BibTeX — the
formatter never invents authors, years, journals, or publishers
(per [CLAUDE.md §10](https://github.com/brycewang-stanford/StatsPAI/blob/main/CLAUDE.md)).

```python
r = sp.callaway_santanna(df, ...)

r.cite()                              # default — BibTeX
# @article{callaway2021difference, ...}

r.cite(format="apa")
# Callaway, B., & Sant'Anna, P. H. C. (2021). Difference-in-
# differences with multiple time periods. Journal of Econometrics,
# 225(2), 200–230.

sp.bib_for(r)                         # structured dict
# {'type': 'article', 'key': 'callaway2021difference',
#  'authors': [{'last': 'Callaway', 'first': 'Brantly'}, ...],
#  'year': '2021', 'title': '...', 'journal': '...', ...}
```

Methods that cite **multiple** papers (e.g.
`twfe_decomposition` cites both Goodman-Bacon 2021 and
de Chaisemartin & D'Haultfœuille 2020) round-trip every author —
the parser walks every `@type{...}` head in the source string.

---

## Finding the function

```python
sp.search_functions("staggered adoption with heterogeneous effects")
sp.search_functions("我有面板数据，政策分批实施")   # same ranking as the English wording
sp.list_functions(kind="function")                # callables only; "class" for result classes
sp.describe_function("callaway_santana")          # KeyError: ... did you mean 'callaway_santanna'?
```

The full set of schemas is far larger than a context window, so search is
the way in. A query may be a design name, an estimand, or a description of
the data, in English or Chinese. A name that is not registered raises
`KeyError` with the closest registered names in the message and on
`err.suggestions`.

Selector arguments (`method=`, `kernel=`, `family=` and the like) carry an
`enum` wherever the accepted set is closed. Where an argument is a grammar
(`vce="cluster firm"`, a lavaan model string, ETS letter codes) there is no
`enum` and the description states the form.

Each card says where its statements come from (`provenance`): `curated`,
`family`, `baseline`, `docstring`, or `source`. A `source` failure mode
quotes a typed error the function raises and the recovery hint written
next to it in the code.

---

## `sp.session(seed=42)` — reproducible blocks

A standard frustration: an agent reruns `sp.bootstrap(...)`
twice and gets different intervals because Python `random` and
NumPy's legacy global drifted between calls. `sp.session` snapshots
both, applies the seed for the duration of the block, and restores
prior state on exit (even when an exception is raised inside):

```python
with sp.session(seed=42):
    boot = sp.bootstrap(df, statistic=lambda d: d['y'].mean(), n_boot=1000)
    perm = sp.ri_test(df, y='y', treat='d', n_perms=1000)
# state outside the block is byte-identical to before the with
```

Through the tool layer (MCP, `execute_tool`) the same problem is handled
per call: an unset `seed=` / `random_state=` is filled, and the response
says which argument and which value under `seed_injected`. The note is
reported only when the call seeded a generator with the filled value: a
fit that draws nothing (a 2x2 DiD, an analytic Callaway-Sant'Anna fit)
carries neither the note nor a seed in its replay line.

What's covered: Python `random`, NumPy legacy global (`np.random.randn`,
`np.random.choice`, …). Lazy interop with PyTorch / JAX (only seeded
if those libraries are already imported — never auto-installed).

What's **not** covered: `np.random.default_rng()` instances. Those
have no process-global state; pass `state.seed` explicitly if you
need them deterministic:

```python
with sp.session(seed=42) as state:
    rng = np.random.default_rng(state.seed)   # explicit seed
    x = rng.normal(size=5)
```

Not thread-safe — for parallel workloads, use one
`np.random.default_rng(seed)` per thread.

---

## Shell: `statspai run`

A shell agent gets the same payload an MCP client gets, without a
server:

```bash
statspai run callaway_santanna --data panel.csv \
    --arg y=lemp --arg g=first_treat --arg t=year --arg i=countyreal
statspai did --data panel.csv --y lemp --treat treated --time year --id id \
    --covariates '["pop"]' --format summary
statspai route rd --answer assignment=sharp --answer running=continuous
statspai mcp --profile curated
```

`run` takes any registered function and `--arg key=value` pairs (values
parse as JSON when they can — numbers, booleans, lists, quoted strings);
the family shortcuts (`did`, `callaway_santanna`, `event_study`,
`regress`, `feols`, `ivreg`, `rdrobust`, `synth`, `dml`, `match`, `ipw`,
`aipw`) build their `--flags` from the registry schema, so they cannot
drift from the signature. `--data` accepts every format the MCP loader
reads (`--columns` / `--sample` for large files). Output is the agent
payload (`--detail minimal|standard|agent`, `--out file.json`), or
`--format summary` for the result's text summary. Arguments the function
cannot bind are reported under `_unsupported_args`; estimator errors are
the structured `StatsPAIError` payload on stderr; the exit code follows
`error_kind`: 2 usage, 4 input errors (`column_not_found`,
`missing_arguments`, `unknown_argument`), 5 `missing_dependency`, 3 any
other estimator error. Stdout is strict JSON and carries
`runtime_warnings`.

## MCP server: drop-in for Claude Desktop / Cursor

`pip install statspai` exposes a `statspai-mcp` console script. The
safest way to register it is to let StatsPAI write the entry:

```bash
statspai mcp config --client claude-desktop --write
statspai mcp doctor
```

`config` uses this interpreter by absolute path, so the client runs the
environment you ran the command from rather than whatever `statspai-mcp`
its `PATH` finds first. `doctor` resolves every configured StatsPAI entry
(Claude Code, Claude Desktop, Cursor, Windsurf, VS Code, Codex) to the
interpreter it runs, reports the StatsPAI version each one imports, and
runs an in-process round trip. It exits 1 when a client runs a different
version or the round trip fails.

To wire it by hand, add to the client's config:

**Claude Desktop** (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "statspai": {
      "command": "statspai-mcp"
    }
  }
}
```

**Cursor** / generic stdio MCP client:

```bash
statspai-mcp     # speaks JSON-RPC 2.0 over stdio
```

**Over HTTP** (clients that connect to a URL instead of spawning a
process, or several clients sharing one server):

```bash
statspai-mcp --transport http              # http://127.0.0.1:8765/mcp
STATSPAI_MCP_HTTP_TOKEN=... statspai-mcp --transport http --host 0.0.0.0
```

This is the MCP Streamable HTTP transport on one endpoint: `POST` a
JSON-RPC message and get JSON back, or an SSE stream of progress
notifications followed by the result when the call carries a
`progressToken` and the client accepts `text/event-stream`. `initialize`
returns an `Mcp-Session-Id`; `DELETE` ends the session. The server binds
`127.0.0.1` by default, validates `Origin` (and `Host` on a loopback
bind), and refuses to bind any other address without
`STATSPAI_MCP_HTTP_TOKEN`, which clients then send as
`Authorization: Bearer <token>`. There is no TLS: put a reverse proxy in
front before exposing it beyond the machine. Three things differ from
stdio. `data_path` reads files on the *server*, so set
`STATSPAI_MCP_DATA_ROOTS` on a shared deployment. Handles are
process-wide, so every authenticated client that knows a `data_id` or
`result_id` can use it. And there is no server-to-client request
channel, so `sampling` is off.

What the server exposes:

- **`tools/list`** — typed tools with JSON-Schema inputs. The shape
  depends on the profile: `curated` (the default, for the CLI and for
  in-process `handle_request` alike) lists the hand-curated estimator /
  workflow / pipeline tools plus three discovery meta-tools —
  `search_functions`, `describe_function`, `call_function` — through
  which every registered function stays reachable; `--profile core`
  trims that to a smaller set; `--profile full` advertises every
  auto-generated tool (several hundred entries, megabytes of schema —
  larger than any client context window, so only for schema dumps and
  debugging; the server prints a warning when started with it). `tools/call` accepts any tool name under
  every profile, and `statspai://functions` always indexes all of them.
- **`tools/call`** — runs the estimator. Data arrives as `data_path`
  (CSV, Parquet, Stata, … read server-side), `data_id` (a handle from
  `load_data` / `transform_data` — no re-upload, lineage recorded),
  `data_records` or `data_csv` (a small inline table); plus the
  estimator's own kwargs, `detail` to control payload depth and
  `max_output_bytes` to cap its size. These shared arguments appear in
  every tool schema with one clause each; the full reference is the
  `statspai://arguments` resource. `data_columns` and `data_sample_n`
  are accepted by every tool but listed only on the data tools and
  `call_function`. Payloads carry `data_provenance`,
  `runtime_warnings`, `_unsupported_args` and `replay` (the
  `sp.<fn>(data=data, ...)` call that reproduces the fit).
- **`ping`** answers `{}`; `notifications/progress` is sent when the
  call carries `_meta.progressToken`, and `notifications/cancelled`
  stops a running call at its next progress checkpoint (no response is
  sent for it). Calls run on a worker pool (`STATSPAI_MCP_WORKERS`,
  default 1), so the server keeps answering `ping` / `tools/list` /
  resources while an estimator runs.
- **Data handles** — `load_data` → `data_id`; `transform_data(data_id,
  operations=[...])` derives a new handle (query / select / rename /
  dropna / assign / winsor / reshape / mice / any DataFrame-returning
  `sp.<fn>`) and records the chain; `describe_data` profiles one.
- **Routing without data** — `route_estimator(family, answers)` turns
  answers to a family's decision questions (did / iv / rd / matching /
  ml_causal / qte / dynamic_panel) into registered calls with example,
  reason, added assumptions and the guide section; the same tables back
  `sp.route` / `sp.decision_guide` in Python.
- **`resources/list`** — `statspai://catalog` (Markdown index) and
  `statspai://functions` (JSON `[{name, description}]`).
- **`resources/templates/list`** — `statspai://function/{name}` →
  per-function rich agent card (description, signature,
  assumptions, failure_modes, alternatives, `typical_n_min`,
  example); `statspai://guide/{family}` → the full "choosing an
  estimator" guide; `statspai://data/{id}` → a dataset handle with its
  lineage; `statspai://result/{id}` → a fitted result.
- **`prompts/list` / `prompts/get`** — curated workflow templates
  (`audit_did_result`, `design_then_estimate`, `robustness_followup`,
  `stata_command_workflow`, `r_command_workflow`, …) MCP clients
  surface as direct action buttons.

When an estimator raises a structured `StatsPAIError`, the
`tools/call` response carries the full payload alongside legacy
fields:

```json
{
  "error": "MethodIncompatibility: treatment has 3 unique values...",
  "error_kind": "method_incompatibility",
  "error_payload": {
    "code": "method_incompatibility",
    "message": "...",
    "recovery_hint": "Use sp.callaway_santanna or sp.multi_treatment.",
    "diagnostics": {"n_unique_values": 3, "expected": 2},
    "alternative_functions": ["sp.callaway_santanna",
                               "sp.multi_treatment"]
  },
  "tool": "did", "arguments": {...}, "remediation": {...}
}
```

Agents branch on `error_kind` (typed) instead of regex-parsing
`error` (free text).

Every failure that happens while executing a call is a normal result
with `isError: true` — not a JSON-RPC error, which many clients never
show to the model. Besides estimator errors that covers a missing or
expired handle (`missing_data_handle` / `missing_result_handle`, with
`miss_reason` and `hint`), data-loading failures (`file_not_found`,
`data_load_error`, `path_not_allowed`, `remote_disabled`), bad argument
values (`invalid_arguments`), timeouts (`timeout`, with
`worker_may_still_be_running`) and unexpected dispatch failures
(`internal_error`). JSON-RPC errors are reserved for protocol faults:
malformed requests, unknown methods or tool names, and `params` /
`arguments` that are not JSON objects.

Result shaping:

- The `text` block is the compact JSON of `structuredContent` (the
  MCP spec asks for both); nothing is pretty-printed twice.
- `max_output_bytes` (default `STATSPAI_MCP_MAX_OUTPUT_BYTES`, 256 KiB,
  `0` disables) cuts the longest lists / tables first and records each
  cut under `truncated: [{path, total, shown}]`; headline numbers
  (estimate, SE, CI, p-value) are never cut.
- Risk lists (`violations`, `runtime_warnings`, `degradations`,
  `warnings`) are cut only when nothing else is left to cut. When they
  are, the result carries `risk_details_complete: false` and a
  `risk_summary` with `total` / `shown` / `omitted`, `by_severity` and
  `categories` per field, so a shortened list cannot be read as a clean
  result. `runtime_warnings` keeps at most 20 distinct warnings and
  reports the rest the same way.
- `replay_completeness` says what re-running `replay` needs. `level` is
  `standalone` (a new process can re-run it given the file in `needs`),
  `session_replayable` (it depends on a `data_id` or `result_id` held by
  this server) or `call_only` (inline or remote data, or an argument with
  no literal form). The replay line alone is not a reproduction script
  unless the level is `standalone`.
- `replay_completeness.bundle_uri` (when the call used `as_handle=true`)
  names a resource, `statspai://result/<id>/bundle`, that returns the data
  file and its SHA-256, the `transform_data` steps, the call, the headline
  numbers and a script that re-runs and checks them in a new process.
  Read it before the session ends; handles do not survive a restart.
- `result_card.assumptions.checks` lists every diagnostic the estimator
  family expects with status `passed` / `failed` / `not_run` /
  `not_applicable`. An empty `violations` list with `not_run` entries
  means nothing was found because nothing looked.
- `output_budget` is present whenever the result did not fit untouched:
  `status` is `truncated` (cut to fit, `actual_bytes <= max_bytes`) or
  `unavoidable_overflow` (the never-cut fields alone exceed the budget;
  `oversized_fields` names them). The budget covers `structuredContent`
  only. The `text` block repeats that object and an image block is sent
  on top, so the full response is larger.
- NaN / ±Inf are sent as `null` and listed under
  `_nonfinite: [{path, value}]`.

Operator settings (environment of the server process):

| Variable | Effect |
| --- | --- |
| `STATSPAI_MCP_DATA_ROOTS` | `os.pathsep`-separated directories `data_path` may read (real paths, symlinks resolved); unset = no restriction |
| `STATSPAI_MCP_ALLOW_REMOTE` | `1` enables `s3://` / `gs://` / `http(s)://` data URLs (off by default); tools then advertise `openWorldHint: true` |
| `STATSPAI_MCP_MAX_DATA_BYTES` | byte cap for local *and* remote loads (default 2 GiB) |
| `STATSPAI_MCP_MAX_OUTPUT_BYTES` | default result byte budget (256 KiB) |
| `STATSPAI_MCP_TOOL_TIMEOUT_SECONDS` | per-call timeout (default 600; `0` disables) |
| `STATSPAI_MCP_WORKERS` | `tools/call` worker pool size (default 1 keeps estimators serialised) |
| `STATSPAI_MCP_MAX_QUEUED_CALLS` | `tools/call` requests allowed to wait behind the running ones (default 32; `0` = unlimited); beyond it a call is answered at once with `error_kind: server_busy` |
| `STATSPAI_MCP_MAX_ORPHANED_CALLS` | timed-out or cancelled computations that may still be running before new calls are refused with `server_busy` (default 4; `0` = unlimited). A thread cannot be killed, so a timeout does not free the CPU |
| `STATSPAI_MCP_MAX_QUEUE_SECONDS` | longest a `tools/call` may wait in the queue before it starts (default 900; `0` = unlimited); past it the call is answered `server_busy` instead of being run |
| `STATSPAI_MCP_ISOLATION` | `process` runs every self-contained call (no `result_id`, `data_id` or `as_handle`) in a child process that is killed on timeout or cancel, so nothing is left running; each such call pays a fresh interpreter start. Default `thread` |
| `STATSPAI_MCP_DEFAULT_SEED` | seed given to a tool call that leaves a `seed=` / `random_state=` argument unset (default `42`); `off` disables the fill. The response reports it as `seed_injected` when the call seeded a generator with it |
| `STATSPAI_MCP_MAX_REQUEST_BYTES` | largest accepted request line (default 64 MiB; `0` = unlimited); larger lines get `-32600` unparsed |
| `STATSPAI_MCP_DATA_CACHE_SIZE` / `STATSPAI_MCP_DATA_CACHE_BYTES` | data-handle cache bounds (16 frames / 2 GiB) |
| `STATSPAI_MCP_PROFILE` | default `tools/list` profile |
| `STATSPAI_MCP_STATE_DIR` | directory that keeps a copy of every result and data handle, so handles resolve after a restart and after LRU eviction (unset = memory only). Must belong to the server's user and not be writable by group or others: the files are pickles |
| `STATSPAI_MCP_STATE_MAX_BYTES` | disk budget per handle kind (default 4 GiB; `0` = unlimited); least recently used files go first |
| `STATSPAI_MCP_HTTP_TOKEN` | bearer token for `--transport http`; required to bind a non-loopback address |
| `STATSPAI_MCP_HTTP_ALLOWED_ORIGINS` | comma-separated extra `Origin` values the HTTP transport accepts (loopback origins always are) |
| `STATSPAI_LEDGER` | path of a `.jsonl` file that receives one line per estimation call (off when unset); see "Specification ledger" below |
| `STATSPAI_LEDGER_MODEL` | model id written as `actor.model` in ledger records; the server cannot see which model is calling it |
| `STATSPAI_LEDGER_SEAL_ON_EXIT` | `1` appends a seal to the ledger when the server shuts down normally, if it recorded a call since the last seal (off when unset) |

### Handles across restarts

Result and data handles live in two in-process LRU caches (32 results,
16 frames). Without `STATSPAI_MCP_STATE_DIR` a restarted server answers
`missing_result_handle` / `missing_data_handle` for every old id and the
agent re-fits. With it, each entry is also written to disk and read back
on a memory miss, with its provenance, lineage and replay string. A TTL
(`STATSPAI_MCP_RESULT_CACHE_TTL`) still counts from the fit, and an
entry written by another StatsPAI version is discarded on read. A result
that cannot be pickled stays memory-only.

### Specification ledger

A results table shows the specification that was reported. It does not
show the others that were run. The specification ledger is an opt-in,
append-only file that keeps them. It is off by default. Set
`STATSPAI_LEDGER` to the path of a `.jsonl` file in the server's
environment to switch it on.

```json
{"mcpServers": {"statspai": {"command": "statspai-mcp",
  "env": {"STATSPAI_LEDGER": "/path/to/project/specification-history.jsonl",
          "STATSPAI_LEDGER_MODEL": "the-model-id"}}}}
```

The server then appends one JSON object, on one line, for every
estimation call it answers. A call that failed and a call that was
refused are lines too. The hand-maintained estimator tools are always
recorded. A function reached through `call_function` is recorded when it
returns a fitted result. Discovery, data, plotting, citation, `pipeline_*`
and `*_from_result` tools write nothing.

What a record contains.

| Block | Content |
| --- | --- |
| `seq`, `record_id`, `timestamp` | line number, a UUID, UTC time the call finished |
| `actor` | `type` (`agent`), `id` (client name and version from `initialize`), `session`, and `model` when `STATSPAI_LEDGER_MODEL` is set |
| `engine` | `statspai`, its version, the Python runtime |
| `call` | the replay line as `code`, the `entrypoint`, the `seed` |
| `spec`, `spec_key` | the specification in a fixed vocabulary and a short hash of it |
| `data` | SHA-256, row and column counts, and the base name of the file |
| `sample` | `n_obs`, `n_clusters` |
| `result` | `status` (`ok`, `failed`, `refused`), `estimate`, `std_error`, `ci`, `p_value`, the `inference` rule (variance, distribution, degrees of freedom), the tool's `reporting` advice, or the `error` kind and message |
| `ext.statspai` | the tool name, the method label, notes |

`spec` and `spec_key` are written for nearly every estimation call. For
`regress`, `feols`, `iv`, `ivreg`, `did`, `did_workflow`,
`callaway_santanna`, `sun_abraham` and `rdrobust` the arguments are put
into a common vocabulary. For any other estimator the spec is
`x-<function>` with its arguments as given. The key is
`sk1:` plus 16 hex digits of the SHA-256 of a one-line label such as
`est=ols | y=lemp:level | d=treat:level | x=lpop | fe=county+year | iv=none | vce=cluster/county | w=none | s=full | o=none`.
Two calls that ran the same specification get the same key, whichever
tool ran them. `regress` and `feols` on one formula match. So do
`did(method="cs")` and `callaway_santanna`. In a formula the first
right-hand-side term is taken as the treatment and the rest as controls.
Equal keys mean the same declared specification. They do not mean the
same numbers. A call whose arguments cannot be restated, such as a
formula that asks for several regressions at once, gets a record without
`spec` and a note that says why.

Privacy defaults. A record holds no data value, no row and no summary
statistic of a variable. The data file is named by its hash, its shape
and its base name. No directory is written. The comment that names the
data source is cut from the replay line, and error messages are cut to
500 characters. Variable names do appear, in `call.code` and `spec`, so
treat the file with the same care as the analysis code.

A write never changes a tool's result and never fails a call. When the
file cannot be written, the reply carries an entry in `degradations`
with `section: "specification ledger"` and the reason, and the server
prints one line to stderr. Several servers may append to one file. Each
line is written whole.

What the file can show. Which estimation calls this server answered, in
what order, on which data file, with what result. It gives a reported
estimate its siblings.

What it cannot show. It cannot show that no analysis happened outside
it. A script, another tool or another session leaves no line. It does
not judge identification. A recorded specification is not a valid one.
It does not adjust inference for the search. The format is a draft
(`schema_version` `0.3`) and field names may change. Files written as
`0.2` still verify.

#### A plan, a seal and a check

Three more functions work on the same file. They are ordinary library
calls, made by the analyst and not by the agent. The MCP server refuses
`ledger_plan`, `ledger_seal` and `approve_step`, also through
`call_function`.

If the study has a [protocol](study_protocol.md), that file is the plan.
`sp.run_protocol` registers it, records the estimates and seals the file,
and you need none of the calls below. A preregistration written with
`sp.preregister(..., protocol=...)` is a plan too.

```python
import statspai as sp

ledger = "specification-history.jsonl"
sp.ledger_plan(ledger, "analysis-plan.json")   # before the agent starts
# ... the agent works, the server appends one line per estimation call ...
seal = sp.ledger_seal(ledger, note="before submission")
print(seal["seal"]["digest"])                  # keep this somewhere else
sp.ledger_verify(ledger, "analysis-plan.json")
sp.ledger_summary(ledger)
```

`sp.ledger_plan` writes one `plan` record with the SHA-256 of the plan
file. The plan is JSON (or YAML when PyYAML is installed) and states the
primary specification in the vocabulary of the `spec` block, plus the
variations that count as planned.

```json
{"primary": {"term": "treat",
             "spec": {"estimator": "ols", "outcome": "lemp", "treatment": "treat",
                      "fixed_effects": ["county", "year"],
                      "vce": {"type": "cluster", "cluster": ["county"]}}},
 "variations": [{"id": "V1", "set": {"controls": ["lpop"]}}],
 "grid": {"axes": {"vce": [{"type": "hc1"}, {"type": "hc3"}]}}}
```

Each entry of `variations` is the primary specification with the fields
in `set` replaced. `grid.axes` declares the full Cartesian product of its
levels. From then on every record that has a `spec` carries a `plan`
block with the plan's hash and a `relation`.

| `relation` | The call's `spec_key` is |
| --- | --- |
| `primary` | the key of the primary specification |
| `declared_variation` | the key of a declared variation or grid cell (`variation_id` names it) |
| `deviation` | none of these |

A deviation is not a fault. Running a specification nobody planned is
normal research, and the record makes it visible. The server is given no
reason for it, so it writes `reason: "not stated"`. A script gives one
with `sp.ledger_record(path, reason="referee 2")`. A call that is
written like a step of a study protocol but ran on other rows, or gave
other numbers, is a deviation as well, and `ext.statspai.plan_note` says
what differed. `sp.ledger_summary` counts the ones without a reason as
`n_unexplained_deviations`. Keep the
plan file beside the ledger and do not edit it. The server finds it
there by name, and once its bytes stop matching the registered hash the
records say so (`ext.statspai.plan_note`) and carry no plan link. To
change the plan, edit it and register it again with `reason=`. The new
record names the hash it supersedes. `parent` is set when a call read
the result (`result_id`) that an earlier record produced.

`sp.ledger_seal` appends a `seal` record holding the SHA-256 of every
byte before it. `sp.ledger_verify` recomputes each seal and also checks
that every line parses, that `seq` equals the line number, that record
ids are unique, and that each plan link names the plan in force at that
line. With the plan file it recomputes every relation as well. Its
`level` is 1 for well-formed records, 2 when every estimate is linked to
a registered plan, and 3 when in addition the file ends with a matching
seal and every successful estimate names its data by hash.

What a seal is worth. After a seal, changing a byte, deleting a line or
reordering lines fails the check. Someone who rewrites the whole file
can also rewrite its seals, and that file passes. A seal is therefore
evidence only against a copy of its digest that the author cannot
change afterwards, such as a commit message, a registry entry or a
journal's submission system. Lines appended after the last seal are not
covered until the next one.

#### Calls made outside the server

A script or a notebook that calls `sp.feols(...)` never reaches the
server, so it leaves no line. `sp.ledger_record` records those calls in
the same file and the same format.

```python
with sp.ledger_record("specification-history.jsonl") as rec:
    fit = sp.feols("lemp ~ treat | county + year", data=df, vcov="hetero")
    alt = sp.regress("lemp ~ treat + lpop", data=df, cluster="county")
print(rec.n_written)   # 2
```

Inside the block every estimation call spelled `sp.<function>(...)` is
one `estimate` record, with `actor.type` `script` (pass `actor=` to say
otherwise) and a link to the registered plan. The same specification
gets the same `spec_key` whether the server or a script ran it. In a
notebook, `rec = sp.ledger_record(path).start()` and later `rec.stop()`
do the same. Outside the block nothing is recorded and no library code
runs differently.

What to know before relying on it.

- Only calls through the `sp.` namespace are seen. A name bound earlier
  with `from statspai import feols` is not, and neither are methods of
  result objects.
- One public call is one record. When a recorded function calls another
  public function, the outer call is the record.
- A call that raises is recorded as failed, and the exception is raised
  again unchanged.
- A table in memory has no file to hash. `data` holds its shape and
  `hash_status: not_hashed`, so a file with such records stops at
  verification level 2.
- Arguments are written by value when they are plain scalars, lists of
  names, or lists of up to 10 other scalars (quantiles, cut-offs). A
  longer list of numbers counts as data and is written as its type and
  length (`<list len=30>`). An array, a frame or a function is written
  as its type and shape, for example `<ndarray shape=(2500,)>`.
- Recording never changes a result and never fails a call. A record
  that cannot be written raises a `WorkflowDegradedWarning` and is
  counted in `rec.n_failed`.
- The switch is process-wide, one recording at a time.

#### From the command line, and at server exit

```bash
statspai ledger plan    specification-history.jsonl analysis-plan.json
statspai ledger seal    specification-history.jsonl --note "before submission"
statspai ledger verify  specification-history.jsonl analysis-plan.json
statspai ledger summary specification-history.jsonl
```

Each prints the JSON the library function returns. `verify` exits with
code 1 when a check fails, so it can gate a build.

With `STATSPAI_LEDGER_SEAL_ON_EXIT=1` the server appends one seal when
it shuts down normally, if it recorded at least one call since the
file's last seal. A server that is killed leaves no seal, and the seal
is still only as good as the copy of its digest kept elsewhere.

### Protocol revisions

The server is dual-era. A request whose `_meta` names a protocol version
(`io.modelcontextprotocol/protocolVersion`, revision `2026-07-28`), or a
`server/discover` probe, is served without a handshake. Such results
carry `resultType`, the server identity in `_meta`, and `ttlMs` /
`cacheScope` caching hints on list and read results. An unknown version
is `-32022` with the supported list. Over HTTP these requests need no
session, and the `MCP-Protocol-Version`, `Mcp-Method` and `Mcp-Name`
headers must match the body (`-32020` otherwise). `subscriptions/listen`
is acknowledged with an empty set, since the tool, prompt and resource
lists never change while a server runs. An `initialize` request still
selects the handshake revisions (`2025-11-25` back to `2024-11-05`).

### The skill over MCP

The server implements the Skills extension (`io.modelcontextprotocol/skills`,
declared in `server/discover`). `skills/list` returns the packaged
`statspai-analysis` skill with its frontmatter and a manifest of every
file (URI, SHA-256, size); the files are read with `resources/read` under
`skill://statspai-analysis/`. A host that supports the extension can load
the skill straight from the server, so it never goes stale the way an
installed copy does after `pip install -U`.

### Lost handles

`statspai://handles` lists the data and result handles the server still
holds, newest first, with shape, source, producing tool and replay call.
An agent whose context was compacted can recover its `data_id` /
`result_id` there instead of reloading the file or refitting.

### Completion

`completion/complete` suggests values for resource-template variables
(function names for `statspai://function/{name}`, families for
`statspai://guide/{family}`, live handles for `statspai://data/{id}` and
`statspai://result/{id}`) and for the `result_id` argument of prompts.
MCP has no completion for tool arguments, so column names are not
offered.

Tools that can write a file (report / export builders, and any tool
whose schema has an output-path parameter such as `output` / `path` /
`save_to`) carry `readOnlyHint: false`.

---

## Deciding which API to call when

Quick decision tree for agents:

```
unfamiliar data?      → sp.detect_design(df)
known data, want method advice?  → sp.recommend(df, outcome=…, treatment=…)
chosen method, before fitting?   → sp.preflight(df, method, **args)
fitting succeeded, want a quick view?     → result.brief()
fitting succeeded, want structured agent payload?  → result.to_dict(detail="agent")
fitting succeeded, want to find missing evidence?  → sp.audit(result)
need to cite the method?                   → result.cite(format="apa")
running multiple estimators, want determinism?  → with sp.session(seed=42): …
need a code snippet?                       → sp.examples(name)
```

---

## See also

- [`CHANGELOG.md`](https://github.com/brycewang-stanford/StatsPAI/blob/main/CHANGELOG.md#190--agent-native-api-surface-12-modules-across-4-phases)
  — full v1.9.0 release notes.
- [`MIGRATION.md` v1.8.0 → v1.9.0](https://github.com/brycewang-stanford/StatsPAI/blob/main/MIGRATION.md#v180--v190--agent-native-api-surface-no-breaking-changes)
  — backward-compatibility invariants pinned by the test suite.
- [`agent/mcp_server.py`](https://github.com/brycewang-stanford/StatsPAI/blob/main/src/statspai/agent/mcp_server.py)
  — the JSON-RPC 2.0 stdio MCP server source.
- [`smart/audit.py`](https://github.com/brycewang-stanford/StatsPAI/blob/main/src/statspai/smart/audit.py),
  [`smart/preflight.py`](https://github.com/brycewang-stanford/StatsPAI/blob/main/src/statspai/smart/preflight.py),
  [`smart/detect_design.py`](https://github.com/brycewang-stanford/StatsPAI/blob/main/src/statspai/smart/detect_design.py),
  [`smart/citations.py`](https://github.com/brycewang-stanford/StatsPAI/blob/main/src/statspai/smart/citations.py),
  [`smart/examples.py`](https://github.com/brycewang-stanford/StatsPAI/blob/main/src/statspai/smart/examples.py),
  [`smart/session.py`](https://github.com/brycewang-stanford/StatsPAI/blob/main/src/statspai/smart/session.py),
  [`smart/brief.py`](https://github.com/brycewang-stanford/StatsPAI/blob/main/src/statspai/smart/brief.py)
  — the seven new `sp.smart` modules.
