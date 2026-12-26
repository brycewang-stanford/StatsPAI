"""Notes that name the program whose default gives another number.

A note is only as good as its claim, so each one is checked: the argument it
names must give the number of the program it names (pinned in the reference
tests cited here), and it must not appear where the choice changes nothing.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

import statspai as sp


def _notes(fit) -> str:
    return " ".join(fit.model_info.get("convention_notes") or [])


@pytest.fixture(scope="module")
def surv() -> pd.DataFrame:
    # Freireich et al. (1963): Efron -1.5721, Breslow -1.5092
    drug = "6 6 6 6+ 7 9+ 10 10+ 11+ 13 16 17+ 19+ 20+ 22 23 25+ 32+ 32+ 34+ 35+"
    plac = "1 1 2 2 3 4 4 5 5 8 8 8 8 11 11 12 12 15 17 22 23"
    obs = (drug + " " + plac).split()
    return pd.DataFrame(
        {
            "t": [float(o.rstrip("+")) for o in obs],
            "e": [int(not o.endswith("+")) for o in obs],
            "x": [1] * 21 + [0] * 21,
            "g": np.arange(42) % 14,
        }
    )


def _cox(df, **kw):
    return sp.cox(data=df, duration="t", event="e", x=["x"], **kw)


def test_tied_failures_name_the_other_default(surv):
    fit = _cox(surv)
    assert "ties='breslow'" in _notes(fit)
    text = " ".join(fit.summary().split())
    assert "Stata's stcox defaults to Breslow's: ties='breslow'." in text
    # stcox six_mp: -1.5092; coxph: -1.5721
    np.testing.assert_allclose(fit.params["x"], -1.5721251, rtol=1e-7)
    np.testing.assert_allclose(
        _cox(surv, ties="breslow").params["x"], -1.5091914, rtol=1e-7
    )


def test_no_note_without_ties_or_after_a_choice(surv):
    untied = surv.assign(t=np.arange(42) + 1.0)
    assert _notes(_cox(untied)) == ""
    for ties in ("breslow", "exact", "exactm"):
        assert _notes(_cox(surv, ties=ties)) == ""


def test_cox_variance_factors(surv):
    """The factors are pinned in reference_parity/test_survival_weighted_parity.py."""
    clustered = _cox(surv, cluster="g")
    assert "ssc='r'" in _notes(clustered)
    ratio = clustered.std_errors["x"] / _cox(surv, cluster="g", ssc="r").std_errors["x"]
    np.testing.assert_allclose(ratio, np.sqrt(14 / 13), rtol=1e-12)
    robust = _cox(surv, robust="hc0")
    assert "ssc='stata'" in _notes(robust)
    ratio = (
        _cox(surv, robust="hc0", ssc="stata").std_errors["x"] / robust.std_errors["x"]
    )
    np.testing.assert_allclose(ratio, np.sqrt(42 / 41), rtol=1e-12)
    assert "ssc=" not in _notes(_cox(surv, cluster="g", ssc="stata"))


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    rng = np.random.default_rng(2)
    df = pd.DataFrame(
        {"id": np.repeat(np.arange(60), 5), "t": np.tile(np.arange(5), 60)}
    )
    df["x"] = rng.normal(size=300)
    df["y"] = 0.5 * df["x"] + rng.normal(size=60)[df["id"]] + rng.normal(size=300)
    return df


def test_nested_fixed_effects_name_areg_and_its_ratio(panel):
    """areg is pinned in the reference tests of ``sp.ssc``."""
    fit = sp.feols("y ~ x | id", panel, vcov={"CRV1": "id"})
    note = _notes(fit)
    assert "ssc=sp.ssc('areg')" in note
    areg = sp.feols("y ~ x | id", panel, vcov={"CRV1": "id"}, ssc=sp.ssc("areg"))
    stated = float(re.search(r"are ([\d.]+) times", note).group(1))
    assert stated == round(float(areg.std_errors["x"] / fit.std_errors["x"]), 2)
    assert _notes(areg) == ""


def test_no_areg_note_when_nothing_is_nested(panel):
    for fml, vcov in (
        ("y ~ x | t", {"CRV1": "id"}),
        ("y ~ x | id", "hetero"),
        ("y ~ x", {"CRV1": "id"}),
    ):
        assert _notes(sp.feols(fml, panel, vcov=vcov)) == ""
