"""``sp.panel_lm_test`` against plm and Stata ``xttest0`` / ``xttest1``.

Fixtures: ``_fixtures/_generate_panel_ec_R.R`` (plm 2.6.7) and
``_fixtures/_generate_panel_ec_stata.do`` (Stata 18, xttest1 st0143), both on
``_fixtures/panel_ec_data.csv``.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).with_name("_fixtures")
R = json.loads((FIX / "panel_ec_R.json").read_text(encoding="utf-8"))


def _sample(name):
    d = pd.read_csv(FIX / "panel_ec_data.csv")
    if name == "unbalanced":
        return d[d.keep == 1]
    if name == "holes":
        return d[d.holes == 1]
    return d


def _run(d, time="t", **kw):
    return sp.panel_lm_test(d, "y ~ x1 + x2 + w", id="id", time=time, **kw)


@pytest.mark.parametrize("sample", ["balanced", "unbalanced", "holes"])
def test_plmtest(sample):
    ref, res = R[sample]["lm"], _run(_sample(sample))
    for test in ("bp", "honda", "kw"):
        for effect in ("individual", "time", "twoways"):
            row = res.get(test, effect)
            stat, p = ref[f"{test}_{effect}"]
            assert row["statistic"] == pytest.approx(stat, rel=1e-10)
            assert row["pvalue"] == pytest.approx(p, rel=1e-9)
    row = res.get("ghm")
    assert row["statistic"] == pytest.approx(ref["ghm_twoways"][0], rel=1e-10)
    assert row["pvalue"] == pytest.approx(ref["ghm_twoways"][1], rel=1e-9)


@pytest.mark.parametrize("sample", ["balanced", "unbalanced"])
def test_pbsytest(sample):
    ref, res = R[sample]["lm"], _run(_sample(sample), test="alm", convention="xttest1")
    for key, mine in (
        ("pbsy_ar", ("alm", "ar1")),
        ("pbsy_re1", ("alm_onesided", "individual")),
        ("pbsy_re2", ("alm", "individual")),
        ("pbsy_j", ("joint", "individual+ar1")),
    ):
        row = res.get(*mine)
        assert row["statistic"] == pytest.approx(ref[key][0], rel=1e-10)
        assert row["pvalue"] == pytest.approx(ref[key][1], rel=1e-8)


def test_pbltest_balanced():
    """plm takes the variance components from nlme::lme, whose optimiser
    stops about 1e-6 from the maximum; here they are at the maximum."""
    t = _run(_sample("balanced"), test="baltagi_li").table
    two, one = R["balanced"]["lm"]["pbl_twosided"], R["balanced"]["lm"]["pbl_onesided"]
    np.testing.assert_allclose(t["statistic"], [two[0], one[0]], rtol=1e-6)
    np.testing.assert_allclose(t["pvalue"], [two[1], one[1]], rtol=2e-5)


@pytest.mark.parametrize("sample", ["balanced", "unbalanced"])
def test_xttest0_and_xttest1(sample):
    st = {}
    text = (FIX / "panel_ec_stata.txt").read_text(encoding="utf-8")
    for line in text.splitlines()[1:]:
        *key, value = line.split()
        st[tuple(key)] = float(value)
    res = _run(_sample(sample), convention="xttest1")
    # xttest0 is double precision; xttest1 stores the OLS residuals as float,
    # which moves the statistics by up to 1e-7 of their value
    assert res.get("bp", "individual")["statistic"] == pytest.approx(
        st[(sample, "xttest0")], rel=1e-10
    )
    for key, mine in (
        ("rets_lm", ("lm", "individual")),
        ("rets_alm", ("alm", "individual")),
        ("reos_lm", ("honda", "individual")),
        ("reos_alm", ("alm_onesided", "individual")),
        ("sc_lm", ("lm", "ar1")),
        ("sc_alm", ("alm", "ar1")),
        ("jt_lm", ("joint", "individual+ar1")),
    ):
        assert res.get(*mine)["statistic"] == pytest.approx(
            st[(sample, key)], rel=1e-7
        ), key
