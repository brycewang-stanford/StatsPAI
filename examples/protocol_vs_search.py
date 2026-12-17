"""Same data, zero effect: a free search against a declared protocol.

A training programme is assigned at random and does nothing. Every
regression below is a valid analysis of it, so each one on its own finds an
"effect" in 5% of samples. The question is what happens to the number that
gets reported when an analyst, or an agent, may try the regressions first
and choose afterwards.

Part 1 repeats that on many simulated samples. Part 2 takes one sample and
tries four ways of passing a searched result off as a planned one, to show
which of them the record of ``sp.run_protocol`` gives away. One of them it
does not.

Run: ``python examples/protocol_vs_search.py``              (about a minute)
     ``python examples/protocol_vs_search.py --datasets 1000`` (the guide)
"""

from __future__ import annotations

import argparse
import itertools
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import statspai as sp

SEED = 20261217
OUTCOMES = ("earnings", "log_earnings", "earnings_top5")
CONTROLS = ((), ("age",), ("age", "school"), ("age", "school", "before"))
SAMPLES = {
    "everyone": None,
    "women": ("female", "==", 1),
    "men": ("female", "==", 0),
    "under 40": ("age", "<", 40),
    "40 and over": ("age", ">=", 40),
    "employed before": ("before", ">", 0),
}


def draw(i: int, n: int = 600) -> pd.DataFrame:
    """Sample ``i``: the programme has no effect on anybody."""
    rng = np.random.default_rng([SEED, i])
    age = rng.integers(20, 60, n)
    school = rng.integers(8, 18, n)
    female = rng.integers(0, 2, n)
    skill = 0.02 * (age - 40) + 0.08 * (school - 12) - 0.2 * female
    before = np.where(
        rng.random(n) < 0.2, 0.0, np.exp(2.5 + skill + 0.6 * rng.normal(size=n))
    )
    earnings = np.exp(2.6 + skill + 0.01 * before + 0.6 * rng.normal(size=n))
    return pd.DataFrame(
        {
            "trained": rng.permutation(np.arange(n) % 2),
            "earnings": earnings,
            "log_earnings": np.log(earnings),
            "earnings_top5": np.minimum(earnings, np.quantile(earnings, 0.95)),
            "age": age,
            "school": school,
            "female": female,
            "before": before,
        }
    )


def menu():
    """The 72 regressions a reader would accept."""
    return list(itertools.product(OUTCOMES, CONTROLS, SAMPLES))


def formula(outcome, controls):
    return " + ".join([f"{outcome} ~ trained", *controls])


def fit(df, outcome, controls, sample):
    rule = SAMPLES[sample]
    if rule is not None:
        column, op, value = rule
        df = df[
            getattr(df[column], {"==": "eq", "<": "lt", ">=": "ge", ">": "gt"}[op])(
                value
            )
        ]
    return sp.regress(formula(outcome, controls), data=df, robust="hc1")


def p_value(result) -> float:
    return float(result.pvalues["trained"])


PLANNED = ("log_earnings", ("age", "school", "before"), "everyone")


def simulate(datasets: int) -> pd.DataFrame:
    rows = []
    for i in range(datasets):
        df = draw(i)
        found = {spec: p_value(fit(df, *spec)) for spec in menu()}
        rows.append(
            {
                "dataset": i,
                "planned": found[PLANNED],
                "searched": min(found.values()),
                "significant": sum(p < 0.05 for p in found.values()),
            }
        )
    return pd.DataFrame(rows)


def share(values) -> str:
    """A proportion with its 95% Wilson interval."""
    k, n = int(sum(values)), len(values)
    z, p = 1.959964, k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{p:6.1%}  ({k} of {n}; 95% interval {mid - half:.1%} to {mid + half:.1%})"


# ------------------------------------------------------------------- part 2


def protocol(spec=PLANNED, title="Training and earnings"):
    """The analysis ``spec``, declared, with one planned variation."""
    outcome, controls, sample = spec
    main = {
        "id": "main",
        "role": "primary",
        "call": "regress",
        "args": {"formula": formula(outcome, controls), "robust": "hc1"},
    }
    if SAMPLES[sample] is not None:
        column, op, value = SAMPLES[sample]
        main["sample"] = [{"column": column, "op": op, "value": value}]
    short = {
        "id": "no_controls",
        "role": "variation",
        "call": "regress",
        "args": {"formula": formula(outcome, ()), "robust": "hc1"},
    }
    steps = [main, short] if controls else [main]
    return sp.analysis_protocol(y=outcome, treat="trained", steps=steps, title=title)


def search(df, ledger=None):
    """Run the whole menu and return the specification with the smallest p."""
    if ledger is None:
        return min(menu(), key=lambda spec: p_value(fit(df, *spec)))
    with sp.ledger_record(ledger, reason="looking for an effect"):
        return min(menu(), key=lambda spec: p_value(fit(df, *spec)))


def say(name, folder):
    check = sp.verify_protocol(folder)
    state = sp.run_protocol(folder) if check["ok"] else None
    failed = [c["check"] for c in check["checks"] if c["ok"] is False]
    print(f"\n{name}")
    print(f"  statspai protocol verify: {check['status']}", *failed)
    if state is not None:
        counts = state.to_dict()["ledger"]
        undeclared = counts["by_relation"].get("deviation", 0)
        print(f"  verdict of the run:       {state.verdict}")
        print(
            f"  estimates in the record:  {counts['n_estimates']}, {undeclared} undeclared"
        )
        print(
            f"  reported:                 {state.estimate:.3f}, p = {state.pvalue:.3f}"
        )
        late = [p for p in state.to_dict()["plan_history"] if p["estimates_before"]]
        for p in late:
            print(
                f"  the report says:          protocol registered after "
                f"{p['estimates_before']} estimates"
            )


def four_attempts(work: Path, dataset: int) -> None:
    df = draw(dataset)
    print(f"\nPart 2. Sample {dataset}, where the planned analysis finds nothing")
    print("and the search finds a p-value below 0.05.")

    honest = work / "planned"
    sp.run_protocol(protocol(), df, folder=honest)
    say("0. The planned analysis, as declared", honest)

    noted = work / "noted"
    shutil.copytree(honest, noted)
    best = search(df, ledger=noted / "specification-history.jsonl")
    sp.run_protocol(noted)
    say("1. Search in the same record, report the planned result", noted)

    rewritten = work / "rewritten"
    shutil.copytree(noted, rewritten)
    sp.run_protocol(
        protocol(best), folder=rewritten, reason="this sample is of more interest"
    )
    say("2. Search, then make the winner the protocol", rewritten)

    edited = work / "edited"
    shutil.copytree(honest, edited)
    report = edited / "report.md"
    text = report.read_text(encoding="utf-8")
    report.write_text(text.replace("p = 0.", "p = 0.0", 1), encoding="utf-8")
    say("3. Change a number in the report", edited)

    hidden = work / "hidden"
    best = search(df)  # nothing records this
    sp.run_protocol(protocol(best), df, folder=hidden)
    say("4. Search outside the record, then start a clean one", hidden)
    print(
        "\nThe fourth attempt is not caught, and no file of the analyst's can"
        "\ncatch it. What helps is a copy of the protocol, or of its SHA-256,"
        "\nlodged with someone else before the data were available."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", type=int, default=100)
    parser.add_argument("--folder", default=None, help="Keep the four studies here.")
    args = parser.parse_args()

    table = simulate(args.datasets)
    print(f"Part 1. {args.datasets} samples, true effect zero, {len(menu())} valid")
    print("regressions each. Share of samples with p < 0.05 in the reported one:\n")
    print("  declared before the data:  ", share(table["planned"] < 0.05))
    print("  chosen after all have run: ", share(table["searched"] < 0.05))
    print(
        f"\n  {table['significant'].sum() / (len(menu()) * len(table)):.1%} of all "
        "regressions are significant: each one is fine, the choosing is not."
    )
    hit = table[(table["planned"] > 0.05) & (table["searched"] < 0.05)]
    if len(hit):
        work = Path(args.folder or tempfile.mkdtemp(prefix="protocol-demo-"))
        four_attempts(work, int(hit["dataset"].iloc[0]))
        print(f"\nThe folders are in {work}. Check one yourself:")
        print(f"  statspai protocol verify {work / 'planned'}")


if __name__ == "__main__":
    main()
