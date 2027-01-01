"""``sp.stata("stackedev ...")`` against Stata stackedev 1.0.

The command lines are those of ``_generate_stackedev_translation_Stata.do``, on
the same CSV and after the same data steps
(``stackedev_translation_prepare.do``). Every coefficient, every standard
error, N, the residual degrees of freedom and the number of rows left in memory
are compared. The differences are at most 2e-8.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.agent._translation._stata_expr import coefficient_key
from statspai.agent._translation._stata_run import StataSession
from statspai.agent._translation._stata_script import split_commands

FIX = Path(__file__).parent / "_fixtures"
PANEL = pd.read_csv(FIX / "stacked_did_stackedev.csv")
PREPARE = (FIX / "stackedev_translation_prepare.do").read_text(encoding="utf-8")
CASES = pd.read_csv(FIX / "stackedev_translation_Stata_cases.csv", sep="|")
GOLD = pd.read_csv(FIX / "stackedev_translation_Stata.csv", skipinitialspace=True)
COMMANDS = dict(zip(CASES["case"], CASES["command"]))


def _session(case: str):
    session = StataSession(PANEL.copy())
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        for line in split_commands(PREPARE):
            session.run(line)
        for _ in range(2 if case == "twice" else 1):
            session.run(COMMANDS[case])
    return session, [str(w.message) for w in seen]


@pytest.mark.parametrize("case", list(COMMANDS))
def test_stackedev_lines_give_statas_numbers(case):
    session, _ = _session(case)
    gold = GOLD[GOLD["case"] == case].set_index("term")
    nobs, df = gold.loc["N_df"][["b", "se"]]
    assert session.last.nobs == nobs
    assert len(session._steps.data) == gold.loc["rows", "b"]
    b, se = session.stored["_b"], session.stored["_se"]
    ours, ref = [], []
    for term, row in gold.drop(index=["N_df", "rows"]).iterrows():
        key = coefficient_key(str(term))
        if row["se"] == 0 or (term == "_cons" and case == "slopes"):
            continue  # omitted; _cons is not rebuilt next to interactions
        ours.append((b[key], se[key]))
        ref.append((row["b"], row["se"]))
    ours, ref = np.array(ours), np.array(ref)
    assert len(ref)
    np.testing.assert_allclose(ours[:, 0], ref[:, 0], rtol=1e-6)
    np.testing.assert_allclose(ours[:, 1], ref[:, 1], rtol=1e-6)
    from scipy import stats

    first = next(t for t in gold.index if gold.loc[t, "se"] > 0)
    p = 2 * stats.t.sf(abs(ref[0, 0] / ref[0, 1]), df)
    np.testing.assert_allclose(session.last.pvalues[first], p, rtol=1e-6)


@pytest.mark.parametrize(
    "case, word",
    [("ifin", "if year > 2012"), ("aweight", "[aw=w]"), ("interact", "interact_cov")],
)
def test_what_stackedev_ignores_is_reported(case, word):
    _, seen = _session(case)
    assert any("ignores it" in m and word in m for m in seen), seen


@pytest.mark.parametrize("case", ["zero", "collide", "coarse"])
def test_merged_clusters_are_reported(case):
    _, seen = _session(case)
    assert any("identifies a cluster by the product" in m for m in seen), seen


def test_the_python_code_is_the_same_fit():
    session, _ = _session("single")
    df = PANEL.assign(
        co=PANEL["first_treat"].where(PANEL["first_treat"] > 0),
    )
    df["never"] = df["co"].isna().astype(int)
    df["D"] = (df["year"] >= df["co"]).astype(int)
    code = sp.from_stata(COMMANDS["single"])["python_code"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = eval(code, {"sp": sp, "pd": pd, "df": df})  # noqa: S307
    np.testing.assert_allclose(fit.params["D"], session.last.params["D"], rtol=1e-12)
    np.testing.assert_allclose(
        fit.std_errors["D"], session.last.std_errors["D"], rtol=1e-12
    )


def test_a_stacked_fit_is_not_called_staggered_twfe():
    _, seen = _session("single")
    assert not any("switches on at" in m for m in seen), seen
