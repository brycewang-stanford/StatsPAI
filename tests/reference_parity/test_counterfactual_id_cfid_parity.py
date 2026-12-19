"""``sp.identify_counterfactual`` against R ``cfid`` 0.2.0 (ID* / IDC*).

``cfid`` (Tikka; GitHub ``santikka/cfid``, commit ``15d7e40``) is the
reference implementation of counterfactual identification. It is GPL and
was run as a black box (``_fixtures/_generate_counterfactual_id_cfid.R``)
on the 1,200 random queries of ``counterfactual_id_queries.json``: graphs
of three or four binary variables with random arcs and bidirected edges,
one or two counterfactual events, zero to two conditioning events.

What is compared is the answer of the algorithm, which is discrete:

* **the verdict**, on every query cfid accepts (1,184): identifiable from
  the interventional distributions (964), not identifiable (196), or
  undefined because the conditioning event is inconsistent (24), where
  StatsPAI raises ``AssumptionViolation``. All 1,184 are equal;
* **the degenerate answers**: of the 964 identified queries cfid's formula
  is ``0`` on 187 and ``1`` on 77, and StatsPAI's estimand is ``0`` and
  ``1`` on exactly those.

The other 16 queries name one variable in one world with two values
(``V1 = 1`` and ``V1 = 0``). cfid refuses to build such a conjunction;
StatsPAI answers them (probability zero, or an undefined conditional).
The test pins that these are the only queries left out.

Not compared here: the non-degenerate formulas as expressions (the two
packages print them in different notations). Their values are checked
against enumeration of the exogenous variables in random structural
models in ``tests/test_counterfactual_identification.py``; an identified
query has one value, so a sound formula cannot differ from another sound
formula.

Version matters. CRAN cfid 0.1.8, run on the same 1,200 queries, answers
109 of them differently from 0.2.0 (among them the probability of
necessity on ``X -> Y``, which it gives as the formula ``0``). An earlier
comparison with 0.1.8 and 0.1.9 on other random queries agreed on 92% and
95% (``docs/dev/2026-10-06-ness-causal-ai-review.md``) and was left
unarbitrated; with 0.2.0 nothing is left to arbitrate on this sample.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

import statspai as sp

_FIX = Path(__file__).parent / "_fixtures"
QUERIES = json.loads(
    (_FIX / "counterfactual_id_queries.json").read_text(encoding="utf-8")
)
REF = json.loads((_FIX / "counterfactual_id_cfid_R.json").read_text(encoding="utf-8"))


def _answer(q):
    spec = "; ".join(
        [f"{a} -> {b}" for a, b in q["directed"]]
        + [f"{a} <-> {b}" for a, b in q["bidirected"]]
        + q["nodes"]
    )
    event = [tuple(e) for e in q["event"]]
    given = [tuple(e) for e in q["given"]]
    try:
        res = sp.identify_counterfactual(sp.dag(spec), event, given=given or None)
    except sp.AssumptionViolation:
        return "undefined", None
    return ("identified" if res.identifiable else "not identified"), res.estimand


@pytest.fixture(scope="module")
def answers():
    return [_answer(q) for q in QUERIES]


def _theirs(r):
    if r["identifiable"] is None:
        return "refused"
    if r["undefined"]:
        return "undefined"
    return "identified" if r["identifiable"] else "not identified"


def test_fixture():
    assert REF["cfid"] == "0.2.0" and REF["cfid_sha"].startswith("15d7e40")
    assert len(QUERIES) == len(REF["results"]) == 1200
    assert [r["id"] for r in REF["results"]] == [q["id"] for q in QUERIES]
    assert Counter(_theirs(r) for r in REF["results"]) == {
        "identified": 964,
        "not identified": 196,
        "undefined": 24,
        "refused": 16,
    }


def test_verdict_equals_cfid_on_every_query_it_accepts(answers):
    wrong = [
        (q["id"], mine, _theirs(r))
        for q, r, (mine, _) in zip(QUERIES, REF["results"], answers)
        if _theirs(r) != "refused" and mine != _theirs(r)
    ]
    assert wrong == []


def test_degenerate_formulas_are_the_same_queries(answers):
    for value, count in (("0", 187), ("1", 77)):
        theirs = {
            r["id"]
            for r in REF["results"]
            if r["identifiable"] is True and r["formula"].strip() == value
        }
        mine = {
            q["id"]
            for q, r, (verdict, estimand) in zip(QUERIES, REF["results"], answers)
            if r["identifiable"] is True
            and verdict == "identified"
            and estimand.strip() == value
        }
        assert mine == theirs and len(mine) == count


def test_the_queries_cfid_refuses_contradict_themselves(answers):
    """cfid rejects a conjunction that gives one variable two values in one
    world. Those are the only queries without a reference answer, and
    StatsPAI's answer to each is the degenerate one."""
    for q, r, (verdict, estimand) in zip(QUERIES, REF["results"], answers):
        if _theirs(r) != "refused":
            continue
        seen = {}
        clash = False
        for v, x, do in q["event"] + q["given"]:
            key = (v, tuple(sorted(do.items())))
            clash |= seen.setdefault(key, x) != x
        assert clash, q["id"]
        assert verdict == "undefined" or estimand.strip() == "0", q["id"]
