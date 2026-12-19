"""Malformed or very long Stata commands are read in linear time.

Each command below took from several seconds to hours when its parser
rescanned the rest of the text from every position (CWE-1333). They now take
milliseconds, so the bound is loose enough for a slow CI machine.
"""

import time

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.agent._translation._stata import _tokenise_head
from statspai.agent._translation._stata_expr import StataExprError
from statspai.agent._translation._stata_run import _declared_delta

SIZE = 65536
BOUND = 5.0  # seconds
PROGRAM = "program define p, rclass\n regress y x\n return scalar b=_b[x]\nend\n"


@pytest.fixture
def data():
    t = np.arange(20.0)
    return pd.DataFrame({"y": t, "x": np.sqrt(t), "id": t // 10, "t": t})


def _fill(unit):
    return (unit * SIZE)[:SIZE]


@pytest.mark.parametrize(
    "command",
    [
        "nestreg: regress y " + _fill("( "),
        PROGRAM + "simulate " + _fill("a=( ") + ", reps(2): p",
        "statsby " + _fill("a=( ") + ", by(id) clear: regress y x",
        "frame create f " + _fill("g( "),
    ],
    ids=["nestreg", "simulate", "statsby", "frame-create"],
)
def test_unclosed_parentheses_are_refused_quickly(data, command):
    start = time.perf_counter()
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="is not closed"):
        sp.stata(command, data=data)
    assert time.perf_counter() - start < BOUND


def test_statsby_long_word_is_linear(data):
    start = time.perf_counter()
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="named results"):
        sp.stata(f"statsby {'a' * SIZE}, by(id) clear: regress y x", data=data)
    assert time.perf_counter() - start < BOUND


@pytest.mark.parametrize("unit", [",delta(", "delta( ", "delta(" + " " * 100])
def test_unclosed_delta_is_linear(unit):
    start = time.perf_counter()
    assert _declared_delta("tsset t, " + _fill(unit)) == 1.0
    assert time.perf_counter() - start < BOUND


def test_head_tokeniser_is_linear():
    start = time.perf_counter()
    assert _tokenise_head(_fill("( ")) == ["("] * (SIZE // 2)
    assert time.perf_counter() - start < BOUND


@pytest.mark.parametrize(
    "line, delta",
    [
        ("tsset t", 1.0),
        ("xtset id t, delta(2)", 2.0),
        ("xtset id t, yearly del( 0.5 )", 0.5),
        ("tsset t, DELT(7) daily", 7.0),
    ],
)
def test_declared_delta_values(line, delta):
    assert _declared_delta(line) == delta


def test_declared_delta_refuses_units():
    with pytest.raises(StataExprError, match=r"delta\(1 day\)"):
        _declared_delta("tsset t, delta(1 day)")


def test_closed_parentheses_still_run(data):
    """The slopes statsby collects are those of the group regressions."""
    out = sp.stata(
        "statsby b=_b[x] twice=(2*_b[x]), by(id) clear: regress y x",
        data=data,
        return_data=True,
    )
    frame = out[1] if isinstance(out, tuple) else out
    slopes = [np.polyfit(g["x"], g["y"], 1)[0] for _, g in data.groupby("id")]
    np.testing.assert_allclose(frame["b"], slopes, rtol=1e-9)
    np.testing.assert_allclose(frame["twice"], 2 * np.array(slopes), rtol=1e-9)
