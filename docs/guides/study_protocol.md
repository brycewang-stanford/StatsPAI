---
description: Write an empirical study down as one editable file, let a person or an AI agent run it, and let anyone check the result with one command. Covers the protocol file, gates, human checkpoints, the record of every estimate, and what the check cannot show.
---

# Study protocols: declare, run, check

An AI agent can run a hundred regressions before lunch. The table it hands
back shows one. A reader needs to know three things about that one. Was it
chosen before the others were seen? Which rules decided whether to go on?
Does the number come out again?

A study protocol answers these in one file. It names the primary
analysis, the variations that will be reported beside it, the checks with
their thresholds, and the points where a person has to agree.
`sp.run_protocol` follows it and keeps a record of every estimate.
`statspai protocol verify` lets someone else check the record and run the
study again.

It adds no estimator. Every step is a call to a public `sp` function that
you could make yourself, and the numbers are the same.

!!! note "Availability"
    Study protocols need StatsPAI 1.56.0 or later
    (`pip install -U statspai`). A protocol saved as YAML also needs PyYAML
    to be read (`pip install pyyaml`), on the reader's machine too. Without it
    StatsPAI writes `protocol.json`, which needs nothing more.

**Learn the method.** [Chapter 31](https://brycewang-stanford.github.io/statspai-book/chapters/31-forking-paths.html) of the free book
*Causal Inference with AI Agents*, with code in Python, Stata and R.

## A first study

The template for a design is a draft. Save it into a folder and read it.

```python
import statspai as sp

df = sp.datasets.mpdta()               # simulated replica of the minimum-wage panel
df.to_csv("counties.csv", index=False)

p = sp.analysis_protocol(
    "did", y="lemp", id="countyreal", time="year", cohort="first_treat",
    data="counties.csv",               # fixes the file by its SHA-256
    checkpoint=True,                   # ask a person before the main estimate
    title="Minimum wages and teen employment",
)
p.save("study")                        # writes study/protocol.yaml
```

Then run it.

```python
run = sp.run_protocol("study", "counties.csv")
run.status                             # 'waiting'
```

The run stops before the main estimate and prints the question it is
waiting on, *Is the comparison group credible, and is the treatment date
right?* Someone answers, and the run goes on.

```python
sp.approve_step("study", "main", by="PI",
                note="never-treated counties face the same national cycle")
run = sp.run_protocol("study")
print(run)
```

```text
Study protocol: Minimum wages and teen employment
status complete, verdict caution

step                    role       call                  status  estimate  se        95% CI                p          gate
main                    primary    sp.did_workflow       done    -0.03298  0.007765  [-0.04819, -0.01776]  2.166e-05  CAUTION
other_comparison_group  variation  sp.callaway_santanna  done    -0.0323   0.007293  [-0.0466, -0.01801]   9.448e-06  -
sun_abraham             variation  sp.sun_abraham        done    -0.03298  0.007772  [-0.04825, -0.01771]  2.632e-05  -
imputation              variation  sp.did_imputation     done    -0.03511  0.006899  [-0.04863, -0.02159]  3.598e-07  -

! main: caution: steps.sensitivity.status = caution (rule: not_in ['fail', 'caution']; sign survives a violation as large as the largest pre-treatment one (Rambachan and Roth 2023))

4 estimation call(s) in the ledger: 1 primary, 3 declared variation(s), 0 not declared.
seal <64 hex digits>
```

The estimate is there and so is the warning. The sign does not survive a
violation of parallel trends as large as the largest one before treatment
[@rambachan2023more]. The verdict is `caution` because the protocol said,
before the run, that this would matter.

The same study from a shell:

```bash
statspai protocol init study --design did --y lemp --id countyreal \
    --time year --cohort first_treat --data counties.csv --checkpoint
statspai protocol run study --data counties.csv     # exit code 3: waiting
statspai protocol approve study main --by "PI" --note "..."
statspai protocol run study                         # exit code 0: complete
statspai protocol verify study                      # exit code 1 if it fails
```

## A check that matters: a weak instrument

Returns to schooling with college proximity as the instrument, on the
Card (1995) extract.

```python
p = sp.analysis_protocol(
    "iv", y="lwage", treat="educ", instruments=["nearc4"],
    covariates=["exper", "expersq", "black", "south", "smsa"],
)
iv = sp.run_protocol(p, sp.datasets.card_1995(), folder="schooling")
print(iv)
```

```text
first_stage     diagnostic  sp.effective_f_test     done    -         -         -                   -          CAUTION
main            primary     sp.ivreg                done    0.1323    0.04858   [0.03704, 0.2275]   0.006502   -
...
weak_iv_robust: ar_stat = 6.881, ar_df = [1, 3003], ar_pvalue = 0.008755, ar_ci = [0.0384, 0.2612], ...

! first_stage: caution: F_eff = 17.51 (rule: >= 23.11; Olea-Pflueger critical value for a worst-case bias of 10%; below it, read the Anderson-Rubin interval)
```

The effective F is below the critical value of Montiel Olea and Pflueger
[@olea2013robust], so the interval to report is [0.038, 0.261] and not the
one beside the estimate. The protocol had the weak-instrument interval as a
step from the start, so nobody had to remember it.

## What is in the folder

| File | Content |
| --- | --- |
| `protocol.yaml` | the plan, as you wrote it (`protocol.json` without PyYAML) |
| `specification-history.jsonl` | one line for the protocol, for each estimate, for each decision, and a closing seal |
| `run.json` | the results, for programs |
| `report.md` | the results, for people |
| `data.csv` | only if you passed a DataFrame instead of a file |

`run.pack("study.zip")` puts all of it in one archive with the frozen
environment. `sp.verify_replication_pack("study.zip")` unpacks it and runs
the study again. With `include_data=False` restricted data stay out, and
the archive says which file, by hash, has to be supplied.

## Changing the procedure

The protocol is a text file and yours to edit. Here is one step of the
draft above.

```yaml
- id: main
  role: primary
  call: did_workflow
  args:
    y: lemp
    id: countyreal
    time: year
    cohort: first_treat
    control_group: nevertreated
  gate:
  - metric: steps.pretrends.status
    op: not_in
    value: [fail, caution]
    on_fail: caution
    because: pre-trend test and the trend it could have missed (Roth 2022)
  checkpoint: Is the comparison group credible, and is the treatment date right?
```

| Field | Meaning |
| --- | --- |
| `role` | `primary` for exactly one step, otherwise `variation` or `diagnostic` |
| `call`, `args` | a public estimator or test and its arguments, without the data |
| `sample` | rows to keep, for example `[{column: year, op: "<=", value: 2006}]` |
| `gate` | a number from the result, a rule, what happens if it is not met (`caution` or `stop`), and why that threshold |
| `checkpoint` | a question a person has to answer before the step runs |

Python does the same in a chain. Each method returns a new protocol and
leaves the old one alone.

```python
p = (
    sp.analysis_protocol("rd", y="vote", running="margin", cutoff=0)
    .without("quadratic")
    .with_step("donut", call="rdrobust", role="variation",
               args={"y": "vote", "x": "margin", "c": 0, "donut": 0.5})
)
```

There are templates for `did`, `iv`, `rd` and `regression`. For any other
design, pass `steps=[...]`. Three things are refused: a second primary
step, a gate without a `because`, and a step that reads or writes files.
The thresholds in the templates are conventions from the literature, each
named in `because`. Your field may use others, so change them. A
number the result does not have counts as not met, since a check that
could not be read has not been passed.

A preregistration can carry its protocol.
`sp.preregister(question, "pap.yaml", protocol=p)` writes one file with the
question and the procedure, and `sp.run_protocol("pap.yaml", data)` runs
it.

## Changing your mind after the run

That is allowed, and it shows. Edit the file and run it again:

```python
sp.run_protocol("study", reason="referee asked for not-yet-treated controls")
```

Without `reason=` the run is refused. With it, the old version stays in
the folder, the report lists both versions with the number of estimates
that already existed when each was registered, and the verdict is at best
`caution`. Approvals do not carry over to the new version.

For an analysis beside the protocol, record it in the same ledger:

```python
with sp.ledger_record("study/specification-history.jsonl", reason="referee 2"):
    sp.feols("lemp ~ treat | countyreal + year", data=df)
sp.run_protocol("study")               # writes the report again, with this in it
```

It is counted as *not declared*, with its reason. Nothing about it is
wrong. The reader just sees that it came later. A declared call on
other rows, or one that gives other numbers than the protocol's own step,
is not declared either.

Running an unchanged protocol again adds nothing to the ledger. The
steps are computed again and compared with the recorded numbers.

## Does it matter? Zero effect, 72 valid regressions

`examples/protocol_vs_search.py` draws samples in which a training
programme is assigned at random and does nothing. Three versions of the
outcome, four sets of controls and six samples make 72 regressions. Each
is a valid analysis on its own.

| 1,000 simulated samples, true effect zero | Reported p < 0.05 |
| --- | --- |
| the analysis declared before the data | 5.3% (95% interval 4.1% to 6.9%) |
| the one with the smallest p after running all 72 | 39.8% (95% interval 36.8% to 42.9%) |

Taken one at a time, 4.8% of the regressions are significant, as they
should be. The error comes from the choosing. This is a simulation of a
search rule and not a measurement of how any agent or researcher behaves.

The second half of the script takes one sample and tries to pass a
searched result off as a planned one.

| Attempt | What the check says |
| --- | --- |
| search in the same ledger, report the planned result | verified; 74 estimates, 70 of them not declared |
| search, then make the winner the protocol | verdict `caution`; *registered when the ledger already held 74 estimate(s)* |
| change a number in the report | **failed** |
| search outside the ledger, then start a clean study | **verified. Not caught** |

## What the check shows, and what it does not

`statspai protocol verify` confirms that the ledger is intact, that the
protocol, `run.json` and the report agree with it, that the data file is
the one that was used, and that a rerun gives the same numbers and the same
decisions. If the data are not available it says `not_rerun`.

It does not show:

- **what happened outside the ledger.** The last row of the table above is
  the case that matters. No file the analyst controls can rule it out.
- **whether the data had been seen before the protocol was written.**
- **who approved a checkpoint.** `by=` is a statement. Nothing checks it.
- **whether the identifying assumption holds.** A verified study can have a
  bad instrument.
- **a corrected p-value.** The record makes a search visible. It does not
  adjust inference for it.

Two habits close part of the gap. Lodge the protocol, or its SHA-256, with
someone else before the data are available (a registry, a supervisor, a
data provider). And keep the seal digest that the run prints somewhere you
cannot edit later, such as a commit message or the journal's submission
system, then check with `--digest`. Someone who rewrites a whole folder
can rewrite its seals too, and only a digest kept elsewhere tells the two
apart.

## With an AI agent

Give the agent the folder and let it run the protocol. It can draft one
(`sp.analysis_protocol`), run it (`sp.run_protocol`) and check it
(`sp.verify_protocol`), from Python, a shell, or the MCP server through
`call_function`. The MCP server refuses `approve_step`, `ledger_plan` and
`ledger_seal`, because these record what the analyst decided. An agent
that also has a shell could still run the command. If that matters, give
the approval on a machine the agent does not use.

To record what the agent estimates outside the protocol as well, start
the MCP server with `STATSPAI_LEDGER` set to the study's
`specification-history.jsonl`. Its other calls are then in the same count.
See [the specification ledger](agent_api.md#specification-ledger).

```text
Read study/protocol.yaml. Do not change it. Run it with
`statspai protocol run study --data counties.csv`. If it waits at a
checkpoint, show me the question and stop. When it is complete, give me the
primary estimate with its interval, every check that was not met, and the
number of estimates that were not declared.
```

## See also

- [The DiD protocol in nine steps](did_workflow.md), the primary step of the
  `did` template
- [The specification ledger](agent_api.md#specification-ledger), the file
  format
- [Replication workflow](replication_workflow.md)
