# Are two analyses the same? Compute it

Two descriptions of an analysis can use different words for one
computation. One set of words can also cover two computations. This
matters whenever somebody counts analyses: how many distinct
specifications lie behind a result, whether a replication ran the
original model, or how often an AI agent that is run again selects the
same analysis.

`sp.match_analyses` settles the question by running the analyses.
`sp.replay_correction` uses the answer to correct a p-value for an
agent's search, with the method of Gunsilius, Van Dijcke and Wüthrich
[@gunsilius2026inference].

## Match analyses by computation

```python
import numpy as np
import pandas as pd
import statspai as sp

# A store survey. Closed stores have an outcome of zero, refusals have none.
rng = np.random.default_rng(1)
df = pd.DataFrame({"t": rng.integers(0, 2, 400), "x": rng.normal(size=400)})
df["status"] = rng.choice(["interviewed", "closed", "refused"], 400, p=[0.9, 0.04, 0.06])
df["y"] = 20 + df["t"] + 2 * df["x"] + rng.normal(size=400)
df.loc[df["status"] == "closed", "y"] = 0.0
df.loc[df["status"] == "refused", "y"] = np.nan

m = sp.match_analyses(
    {
        "complete cases": "sp.regress('y ~ t + x', data=df)",
        "interviewed or closed": lambda d: sp.regress(
            "y ~ t + x", data=d[d["status"].isin(["interviewed", "closed"])]
        ),
        "interviewed only": lambda d: sp.regress(
            "y ~ t + x", data=d[d["status"] == "interviewed"]
        ),
        "no control": "sp.feols('y ~ t', data=df)",
    },
    df,
    reference="complete cases",
    term="t",
)
print(m.summary())
m.table          # group, estimate, se, p-value and status per analysis
m.matches        # same as the reference, per analysis
```

The first two sample rules read differently and select the same stores, so
they are one analysis. The third is another.

Each analysis runs on the full data and on five random subsets. Two
analyses belong to one group when their estimates agree on all six.

An analysis is either a function of the table or a call written as text.
Text is parsed and never evaluated: one public `sp` function with literal
arguments and `df` for the table. That is also the form in which the
[specification ledger](agent_api.md) stores each call, so the calls of a
session can be passed on directly:

```python
import json

with open("specification-history.jsonl", encoding="utf-8") as fh:
    records = [json.loads(line) for line in fh]
calls = {
    str(r["seq"]): r["call"]["code"]
    for r in records
    if r["record_type"] == "estimate" and r["result"]["status"] == "ok"
}
sp.match_analyses(calls, df, term="t").n_groups   # distinct analyses
```

Options worth knowing:

- `up_to="sign"` (the default) treats a contrast and its reverse as one
  analysis. `"scale"` also ignores a constant factor, such as dollars
  against thousands of dollars. `"nothing"` ignores neither.
- `cluster="id"` draws whole units of a panel.
- `tol` is a relative difference. `m.separation` is the gap between the
  two closest groups. When it is far above `tol`, the grouping does not
  hinge on the tolerance.

### What it does not show

- Agreement on a few data sets is strong evidence of one computation. It
  is not a proof.
- It is a statement about these data. "Complete cases" and "interviewed
  or permanently closed" can select the same rows here and different rows
  elsewhere.
- Only estimates are compared. `same_inference` says whether the standard
  error and the p-value agree as well. Two analyses with one estimate can
  still rest on different assumptions.
- An analysis that fails on a subset, or gives another number on a second
  run, is reported and matched to nothing.

Functions run in this process without a sandbox. Do not pass code from a
source you would not run yourself.

### Score a judge who reads descriptions

When a person or a model has already labelled the pairs, `recognition`
compares those labels with the computation:

```python
labels = {
    "interviewed or closed": False,   # rejected for its wording
    "interviewed only": False,
    "no control": False,
}
m.recognition(labels)
```

## Correct a p-value for an agent's search

An agent that tries many analyses and reports one gives a p-value that
ignores the search. The agent can be reset and run again on subsamples.
Call a subsample *tail* when the original analysis gives a p-value there
that is no larger than the reported one, and *body* otherwise. If tail
replays select the original analysis more often than body replays, the
reported p-value is too small.

```python
r = sp.replay_correction(
    0.02516931664290065,
    tail_matches=143, tail_replays=1135,
    body_matches=133, body_replays=1850,
)
print(r.summary())
```

```text
Replay-corrected p-value
  uncorrected        0.0252
  tail replays       143 of 1135 select the analysis
  body replays       133 of 1850 select the analysis
  corrected          0.0433  (multiplier 1.72, estimated)
  95% upper bound    0.0521  (does not reject at 0.05)
  tipping ratio      1.16
```

These are the counts of the minimum-wage application in the paper. The
estimate and the interval equal those of the authors' R code.

### The judge matters

The counts depend on who decides that a replay selected the original
analysis. Suppose that judge recognizes a true match with probability
`s1` in the tail and `s0` in the body, and accepts no false match. The
odds of the measured p-value are then the odds of the true one times
`s1 / s0`. Equal rates cancel and cost only precision. Unequal rates bias
the result, and more replays do not help.

- `r.tipping_ratio` is the factor by which recognition in the body would
  have to exceed recognition in the tail for the corrected p-value to be
  `alpha`. Here 16 percent is enough.
- `r.with_recognition(ratio)` undoes a known difference, for example one
  measured with `m.recognition(labels, strata)`.

If the replays left programs, match them with `sp.match_analyses` and the
question does not arise.

The correction needs real replays of the same agent, reset each time. A
list of the specifications one agent tried is not a substitute.
