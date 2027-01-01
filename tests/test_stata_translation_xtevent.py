"""``sp.from_stata`` for ``xtevent``: the grammar of the command.

The numbers are compared with Stata in
``tests/reference_parity/test_xtevent_translation_Stata_parity.py``.
"""

from __future__ import annotations

import pytest

import statspai as sp

ID = "pol(z) p(id) t(t)"


@pytest.mark.parametrize(
    "options, expected",
    [
        ("w(3)", {"window": 3}),
        ("w(-3 4) norm(-2) cl(c)", {"window": (-3, 4), "norm": -2, "cluster": "c"}),
        (
            "pre(1) post(2) overidpre(2) overidpost(2)",
            {"window": (-3, 3), "norm": -2},
        ),
        (
            "w(3) tr(-3, method(ols) saveov)",
            {"window": 3, "trend": -3, "trend_method": "ols"},
        ),
        (
            "w(3) proxy(a b) proxyiv(1/2 w)",
            {"window": 3, "proxy": ["a", "b"], "proxy_iv": [1, 2, "w"]},
        ),
        (
            "st reghdfe addabsorb(r i.s#i.u) vce(r) level(90)",
            {
                "static": True,
                "engine": "reghdfe",
                "absorb": "r + s^u",
                "vce": "robust",
                "alpha": 0.1,
            },
        ),
        ("w(2) plot diffavg", {"window": 2}),
    ],
)
def test_options_become_arguments(options, expected):
    out = sp.from_stata(f"xtevent y, {ID} {options}")
    base = {"y": "y", "policy": "z", "panel": "id", "time": "t"}
    assert out["complete"] and out["arguments"] == {**base, **expected}


@pytest.mark.parametrize(
    "options, lost",
    [
        ("w(3) imp(stag)", ["impute"]),
        ("w(3) nofe", ["nofe"]),
        ("w(3) note", ["note"]),
        ("w(3) sunab", ["sunabraham"]),
        ("w(3) rep", ["repeatedcs"]),
        ("w(3) sav(k)", ["savek"]),
        ("w(3) reghdfe cluster(a b)", ["cluster"]),
        ("w(3) vce(hc3)", ["vce"]),
        ("w(3) tr(-3) diffavg", ["diffavg"]),
    ],
)
def test_what_is_not_carried_over_is_reported(options, lost):
    out = sp.from_stata(f"xtevent y, {ID} {options}")
    assert out["untranslated_options"] == lost and not out["complete"]


@pytest.mark.parametrize(
    "line, word",
    [
        ("xtevent y, p(id) t(t) w(3)", "policyvar"),
        (f"xtevent y, {ID}", "window() is required"),
        (f"xtevent y, {ID} w(max) imp(stag)", "window(max)"),
        (f"xtevent y, {ID} w(3) pre(1)", "not allowed with pre()"),
        (f"xtevent y, {ID} w(3) static", "static is not allowed"),
        (f"xtevent y, {ID} w(3) addabsorb(r)", "only allowed with reghdfe"),
        (f"xtevent y, {ID} w(3) proxyiv(1)", "needs proxy()"),
        (f"xtevent y, {ID} w(3) proxy(x) trend(-3)", "not allowed together"),
        (f"xtevent y, {ID} w(3) proxy(x) reghdfe", "ivreghdfe"),
        (f"xtevent y i.g, {ID} w(3)", "not a plain variable name"),
        (f"xtevent y [aw=w], {ID} w(3)", "no weights"),
    ],
)
def test_lines_that_cannot_be_translated_are_refused(line, word):
    out = sp.from_stata(line)
    assert not out["ok"] and word in out["error"]


def test_the_note_on_if_points_to_subset():
    out = sp.from_stata(f"xtevent y if t < 9, {ID} w(3)")
    assert out["unapplied_sample"] and not out["complete"]
    assert any("subset=" in s for s in out["semantics"])
