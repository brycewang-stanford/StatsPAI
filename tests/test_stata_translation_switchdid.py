"""``sp.from_stata`` / ``sp.stata`` for StataNow's ``xtswitchdid``.

The numbers behind the mapping are checked against the manual's printed
output in ``tests/external_parity/test_xtswitchdid_manual.py``.
"""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

BASE = {
    "y": "y",
    "group": "g",
    "time": "t",
    "treatment": "d",
    "dynamic": 2,
    "se_method": "analytic",
    "aggregation": "switchers",
}


@pytest.mark.parametrize(
    "line, extra",
    [
        ("xtswitchdid (y) (d), group(g) neffects(3)", {"normalized": True}),
        ("xtswitchdid (y) (d), group(g) neffects(3) raw", {}),
        (
            "xtswitchdid (y x1 x2) (d), group(g) neffects(3) vce(cluster s)",
            {"normalized": True, "controls": ["x1", "x2"], "cluster": "s"},
        ),
        (
            "xtswitchdid (y) (d), group(g) neffects(3) raw switchgroup(in) "
            "controlgroup(never) supergroup(r) commonswitchers vce(robust)",
            {
                "switchers": "in",
                "control": "never_treated",
                "trends_nonparam": ["r"],
                "same_switchers": True,
            },
        ),
        (
            "xtswitchdid (y) (d), group(g) neffects(3) raw switchgroup(all) "
            "controlgroup(all) vce(cluster g) level(90) showsupergroups",
            {"alpha": 0.1},
        ),
    ],
)
def test_options_go_into_the_call(line, extra):
    out = sp.from_stata(line + " i(g) t(t)")
    assert out["ok"], out
    assert out["untranslated_options"] == []
    assert out["tool"] == "did_multiplegt_dyn"
    assert out["arguments"] == {**BASE, **extra}


@pytest.mark.parametrize(
    "option, lost",
    [
        ("path(0 1 1)", "path"),
        ("nolistwise", "nolistwise"),
        ("vce(jackknife)", "vce"),
        ("supergroup(r)", "supergroup"),
    ],
)
def test_options_without_a_counterpart_are_reported(option, lost):
    out = sp.from_stata(
        f"xtswitchdid (y x) (d), group(g) neffects(3) {option} i(g) t(t)"
    )
    assert out["ok"]
    assert out["untranslated_options"] == [lost]


@pytest.mark.parametrize(
    "line, match",
    [
        ("xtswitchdid (y) (d), group(g)", "neffects"),
        ("xtswitchdid (y) (d), neffects(3)", "group"),
        ("xtswitchdid (y) (d), group(g) neffects(0)", "positive integer"),
        ("xtswitchdid y d, group(g) neffects(3)", "expected"),
        ("xtswitchdid (y) (d e), group(g) neffects(3)", "one treatment"),
        ("xtswitchdid (y i.x) (d), group(g) neffects(3)", "plain variable"),
        ("xtswitchdid (y) (d), group(g) neffects(3) switchgroup(up)", "switchgroup"),
        ("xtswitchdid (y) (d), group(s) neffects(3) i(g) t(t)", "coarser"),
        ("xtswitchdid (y) (d) [iw=w], group(g) neffects(3)", "importance"),
    ],
)
def test_refusals(line, match):
    out = sp.from_stata(line)
    assert not out["ok"]
    assert match in out["error"]


def _panel() -> pd.DataFrame:
    """Effect of k periods of exposure is exactly k; no noise."""
    rows = []
    for g in range(30):
        start = {0: 99, 1: 4, 2: 6}[g % 3]
        for t in range(1, 10):
            rows.append((g, g % 5, t, int(t >= start), g + t + max(t - start + 1, 0)))
    return pd.DataFrame(rows, columns=["g", "s", "t", "d", "y"])


def test_sp_stata_runs_it_with_the_xtset_panel():
    df = _panel()
    raw = sp.stata("xtset g t\nxtswitchdid (y) (d), group(g) neffects(3) raw", data=df)
    norm = sp.stata("xtset g t\nxtswitchdid (y) (d), group(g) neffects(3)", data=df)
    # Dose after k periods is k, so the normalized effect is 1 throughout.
    np.testing.assert_allclose(raw.detail["delta_l"], [1.0, 2.0, 3.0], atol=1e-10)
    np.testing.assert_allclose(norm.detail["delta_l"], [1.0, 1.0, 1.0], atol=1e-10)


def test_sp_stata_refuses_a_group_coarser_than_the_panel():
    with pytest.raises(MethodIncompatibility, match="coarser"):
        sp.stata("xtset g t\nxtswitchdid (y) (d), group(s) neffects(3)", data=_panel())
