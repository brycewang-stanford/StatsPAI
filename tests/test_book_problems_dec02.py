"""Fixes from the textbook-replication reports of 2026-11-29.

Each test pins a number from Stata 18 MP, an identity, or a refusal; the
report each item comes from is named in the test's docstring.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp


@pytest.fixture()
def collinear_panel():
    rng = np.random.default_rng(0)
    d = pd.DataFrame(
        {
            "id": np.repeat(np.arange(20), 5),
            "year": np.tile(np.arange(5), 20),
            "x": rng.normal(size=100),
        }
    )
    d["x2"] = 2 * d.x
    d["y"] = d.x + rng.normal(size=100)
    return d


# --------------------------------------------------- Wooldridge / Mixtape
def test_feols_records_the_collinear_column_it_drops(collinear_panel):
    """C16. Stata: reghdfe y x x2, a(id) -> x = 1.0164081685691002
    (SE 0.11272639608779988), x2 omitted."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.feols("y ~ x + x2 | id", data=collinear_panel)
    assert r.model_info["omitted"] == ["x2"]
    assert r.params["x"] == pytest.approx(1.0164081685691002, rel=1e-9)
    assert r.std_errors["x"] == pytest.approx(0.11272639608779988, rel=1e-8)


def test_panel_hdfe_translates_robust(collinear_panel):
    """C13. robust=True under method='hdfe' is the HC1 of sp.feols."""
    kw = dict(entity="id", time="year", method="hdfe")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = sp.panel(collinear_panel, "y ~ x", robust=True, **kw)
        ref = sp.feols("y ~ x | id + year", data=collinear_panel, vcov="hetero")
        plain = sp.panel(collinear_panel, "y ~ x", **kw)
        off = sp.panel(collinear_panel, "y ~ x", robust="nonrobust", **kw)
    assert got.std_errors["x"] == pytest.approx(ref.std_errors["x"], rel=1e-10)
    assert off.std_errors["x"] == plain.std_errors["x"]
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="not both"):
        sp.panel(collinear_panel, "y ~ x", robust=True, vce="hc0", **kw)


def test_ksmirnov_exact_matches_stata():
    """C15. Mixtape ks.do shape: 20 against 20 with D = 0.45. Stata 18
    ``ksmirnov y, by(g) exact``: r(p) = 0.0348445650069707,
    r(p_exact) = 0.0335416594061412."""
    y = np.r_[np.arange(20.0), np.arange(8, 19) + 0.5, 50 + np.arange(9)]
    d = pd.DataFrame({"y": y, "g": [0] * 20 + [1] * 20})
    asym = sp.ksmirnov(d, "y", by="g")
    exact = sp.ksmirnov(d, "y", by="g", exact=True)
    assert asym.statistic == pytest.approx(0.45)
    assert asym.pvalue == pytest.approx(0.0348445650069707, rel=1e-9)
    assert exact.pvalue == pytest.approx(0.0335416594061412, rel=1e-9)
    assert exact.estimates["p_asymptotic"] == asym.pvalue
    assert exact.table.loc["combined", "p_exact"] == exact.pvalue


def test_bacon_by_type_is_the_summary_table():
    """C14. ``b['by_type']`` is the table ``b['summary']`` holds, under a
    key that is not also a method name."""
    df = sp.dgp_did(n_units=60, n_periods=6, staggered=True, seed=1)
    b = sp.bacon_decomposition(df, y="y", treat="treated", time="time", id="unit")
    pd.testing.assert_frame_equal(b["by_type"], b["summary"])
    assert float((b["by_type"]["weight"]).sum()) == pytest.approx(1.0)
    text = b.summary()
    assert "\nsummary:" in text and "\nby_type:" not in text
