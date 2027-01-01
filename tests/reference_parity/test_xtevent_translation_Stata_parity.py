"""``sp.stata("xtevent ...")`` and ``sp.xtevent(subset=)`` vs Stata xtevent 3.1.0.

Two sets of command lines are run as written. The first are the lines of the
existing ``sp.xtevent`` fixtures (``_generate_xtevent*_Stata.do``). The second
(``xtevent_translation_Stata_cases.csv``) cover what those leave out: ``if``
and ``in``, missing outcomes and policies, ``pre()`` / ``post()`` windows,
``addabsorb()`` and the lead that ``proxyiv(select)`` picks on a restricted
sample. Every event-time coefficient, its standard error and N are compared.
"""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.agent._translation._stata_run import StataSession
from statspai.exceptions import MethodIncompatibility

FIX = Path(__file__).parent / "_fixtures"
CASES = pd.read_csv(
    FIX / "xtevent_translation_Stata_cases.csv", sep="|", keep_default_na=False
).set_index("case")
GOLD = pd.read_csv(FIX / "xtevent_translation_Stata.csv", skipinitialspace=True)


def _run(data: pd.DataFrame, *lines: str) -> StataSession:
    session = StataSession(data.copy())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for line in ("xtset id t", *lines):
            if line:
                session.run(line)
    return session


def _data(name: str) -> pd.DataFrame:
    return pd.read_csv(FIX / f"xtevent_{name}.csv")


def _compare(session: StataSession, terms, b, se, nobs, *, se_too: bool = True):
    ours_b, ours_se = session.stored["_b"], session.stored["_se"]
    kept = [i for i, s in enumerate(se) if s > 0 and terms[i] in ours_b]
    assert len(kept) == sum(
        1
        for t, s in zip(terms, se)
        if s > 0 and t.startswith(("_k_eq", "x", "z", "_tt"))
    )
    assert session.last.model_info["n_obs"] == nobs
    names = [terms[i] for i in kept]
    ref_b = [b[i] for i in kept]
    # trend() fixes one coefficient at 0; ours is 0 up to rounding (3e-17)
    np.testing.assert_allclose(
        [ours_b[t] for t in names], ref_b, rtol=1e-6, atol=1e-12 * np.abs(ref_b).max()
    )
    if se_too:
        np.testing.assert_allclose(
            [ours_se[t] for t in names], [se[i] for i in kept], rtol=1e-6
        )


def _existing_lines():
    """(fixture, key, data file, command) of the lines in the older do-files."""
    out = []
    for stem in ("xtevent", "xtevent_extensions", "xtevent_omitted"):
        text = (FIX / f"_generate_{stem}_Stata.do").read_text(encoding="utf-8")
        data = command = ""
        for line in text.splitlines():
            if m := re.search(
                r'import delimited using "[^"]*/xtevent_(\w+)\.csv"', line
            ):
                data = m.group(1)
            elif m := re.match(r"\s*qui (xtevent .*)", line):
                command = m.group(1)
            elif m := re.match(r"\s*_dump `fh' (\w+)", line):
                out.append((stem, m.group(1), data, command))
    return out


LINES = _existing_lines()


def test_the_older_do_files_are_read():
    assert len(LINES) == 19


@pytest.mark.parametrize(
    "stem, key, data, command", LINES, ids=[f"{s}-{k}" for s, k, *_ in LINES]
)
def test_existing_lines_give_statas_numbers(stem, key, data, command):
    ref = json.loads((FIX / f"{stem}_Stata.json").read_text(encoding="utf-8"))[key]
    session = _run(_data(data), command)
    # trend(-2) in window(3): xtevent's own standard errors, see
    # test_xtevent_extensions_Stata_parity.py
    _compare(
        session,
        ref["names"].split(),
        ref["b"],
        ref["se"],
        ref["N"],
        se_too=key != "cont_trend2_gmm_cluster",
    )


@pytest.mark.parametrize("case", list(CASES.index))
def test_new_lines_give_statas_numbers(case):
    spec, gold = CASES.loc[case], GOLD[GOLD["case"] == case].set_index("term")
    assert gold.loc["rc", "b"] == 0
    session = _run(_data(spec["data"]), spec["prepare"], spec["command"])
    rows = gold.drop(index=["rc", "N"])
    assert len(rows)
    _compare(
        session, list(rows.index), list(rows["b"]), list(rows["se"]), gold.loc["N", "b"]
    )


def test_if_is_not_a_filter():
    """Filtering first loses the rows whose leads lie outside the sample."""
    d = _data("continuous")
    kw = dict(y="y", policy="z", panel="id", time="t", covariates=["x"], window=2)
    inside = d["t"] <= 12
    gold = GOLD[GOLD["case"] == "if_early"].set_index("term")
    right = sp.xtevent(d, subset=inside, **kw)
    assert right.model_info["n_obs"] == gold.loc["N", "b"] == 720
    assert sp.xtevent(d[inside], **kw).model_info["n_obs"] == 560
    by_name = sp.xtevent(d.assign(early=inside), subset="early", **kw)
    assert by_name.estimate == right.estimate and by_name.se == right.se


def test_units_whose_adoption_is_hidden_are_named():
    d = _data("binary")
    with pytest.warns(UserWarning, match="event time is ambiguous"):
        r = sp.xtevent(
            d, y="y", policy="z", panel="id", time="t", window=2, subset=d["t"] != 7
        )
    adopts_at_7 = d[(d["z"] == 1)].groupby("id")["t"].min().loc[lambda s: s == 7]
    assert r.model_info["untimed_units"] == list(adopts_at_7.index)


def test_an_ols_trend_needs_the_adoption_periods():
    """xtevent gives a unit that adopts after the sample trend 0, although
    its lead indicators use the true period. The combination is refused."""
    d = _data("binary")
    with pytest.raises(MethodIncompatibility, match="adoption period of 8 unit"):
        sp.xtevent(
            d,
            y="y",
            policy="z",
            panel="id",
            time="t",
            window=3,
            trend=-3,
            trend_method="ols",
            subset=d["t"] <= 11,
        )


@pytest.mark.parametrize(
    "subset", [[True, False], "x", np.full(1440, np.nan), np.arange(1440)]
)
def test_a_subset_that_is_no_mask_is_refused(subset):
    d = _data("binary")
    with pytest.raises(MethodIncompatibility, match="subset must be a boolean"):
        sp.xtevent(d, y="y", policy="z", panel="id", time="t", window=2, subset=subset)


def test_lincom_reads_the_event_times():
    session = _run(
        _data("continuous"),
        "xtevent y x, policyvar(z) window(2) vce(cluster cl)",
        "scalar gap = _b[_k_eq_p1] - _b[_k_eq_p0]",
    )
    es = session.last.model_info["event_study"].set_index("relative_time")
    gap = es.loc[1, "estimate"] - es.loc[0, "estimate"]
    assert session.stored["scalars"]["gap"] == pytest.approx(gap, rel=1e-12)
