"""Croissant & Millo B1 / B2: heterogeneous panels and cross-sectional dependence.

New ``sp.xtrc``, ``sp.xtmg``, ``sp.cips``, ``sp.pcdtest``, ``sp.cortab``.
The plm / Stata parity of the numbers is in
``tests/reference_parity/test_xtmg_xtrc_parity.py`` and
``test_pcdtest_cips_parity.py``; this file checks identities and edge cases.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility

from ._book_dec05r2_panel_het_data import het_panel, swamy_panel

F = "y ~ x1 + x2"


def test_xtrc_matches_stata_on_het_panel():
    # Stata 18: xtrc y x1 x2 on het_panel() (plm's S - mean(V) is not PSD
    # here, so plm and Stata agree): x1 .72352566286471665 (.177891853375238),
    # chi2(33) = 474.72526834795809
    r = sp.xtrc(het_panel(), F, id="id", time="t")
    np.testing.assert_allclose(r.params["x1"], 0.72352566286471665, rtol=1e-9)
    np.testing.assert_allclose(r.std_errors["x1"], 0.177891853375238, rtol=1e-9)
    np.testing.assert_allclose(
        r.model_info["chi2_constancy"], 474.72526834795809, rtol=1e-9
    )
    assert r.model_info["df_constancy"] == 33


def test_xtrc_swamy_falls_back_with_warning():
    with pytest.warns(UserWarning, match="not positive semi-definite"):
        r = sp.xtrc(het_panel(), F, id="id", time="t", delta="swamy")
    assert r.model_info["delta_used"] == "xtrc"
    base = sp.xtrc(het_panel(), F, id="id", time="t")
    np.testing.assert_allclose(r.params, base.params, rtol=1e-12)  # same Delta


def test_xtrc_identical_slopes_reduce_to_gls_of_identical_units():
    # Identity: if every unit has exactly the same data, b_i are equal, the
    # dispersion S is zero and beta is the common OLS estimate.
    rng = np.random.default_rng(0)
    x = rng.normal(size=20)
    y = 1 + 2 * x + rng.normal(size=20)
    df = pd.DataFrame(
        {
            "id": np.repeat([1, 2, 3], 20),
            "t": np.tile(np.arange(20), 3),
            "x": np.tile(x, 3),
            "y": np.tile(y, 3),
        }
    )
    ols = np.polyfit(x, y, 1)
    r = sp.xtrc(df, "y ~ x", id="id", time="t")
    np.testing.assert_allclose(r.params[["x", "Intercept"]], ols, rtol=1e-10)
    assert r.model_info["chi2_constancy"] == pytest.approx(0.0, abs=1e-12)


def test_xtmg_mg_is_mean_of_unit_ols():
    d = swamy_panel()
    r = sp.xtmg(d, "y ~ x", id="id", time="t")
    slopes = [np.polyfit(g["x"], g["y"], 1)[0] for _, g in d.groupby("id")]
    np.testing.assert_allclose(r.params["x"], np.mean(slopes), rtol=1e-12)
    np.testing.assert_allclose(
        r.std_errors["x"], np.std(slopes, ddof=1) / np.sqrt(len(slopes)), rtol=1e-12
    )
    assert r.model_info["unit_coefs"].shape == (10, 2)


def test_xtmg_cce_slopes_equal_cce_pooled_unit_slopes_mean():
    # FWL: the CCE mean-group slopes are the means of the unit slopes after
    # projecting off the period means and a constant (pcce(model = "mg")).
    d = het_panel()
    cce = sp.xtmg(d, F, id="id", time="t", method="cce")
    pooled = sp.xtmg(d, F, id="id", time="t", method="cce_pooled")
    np.testing.assert_allclose(
        cce.params[["x1", "x2"]].to_numpy(),
        pooled.model_info["unit_coefs"].mean().to_numpy(),
        rtol=1e-10,
    )


def test_pcdtest_independent_noise_not_rejected_and_lm_identity():
    rng = np.random.default_rng(3)
    df = pd.DataFrame(
        {"id": np.repeat(np.arange(8), 40), "t": np.tile(np.arange(40), 8)}
    )
    df["e"] = rng.normal(size=len(df))
    lm = sp.pcdtest(df, "e", id="id", time="t", test="lm")
    sclm = sp.pcdtest(df, "e", id="id", time="t", test="sclm")
    # identity: scaled LM = (LM - P) / sqrt(2 P) on a balanced panel
    P = lm.n_pairs
    np.testing.assert_allclose(
        sclm.statistic, (lm.statistic - P) / np.sqrt(2 * P), rtol=1e-12
    )
    assert lm.df == P == 28


def test_pcdtest_argument_errors():
    d = het_panel()
    with pytest.raises(MethodIncompatibility, match="exactly one of"):
        sp.pcdtest(d, id="id", time="t")
    with pytest.raises(MethodIncompatibility, match="test must be one of"):
        sp.pcdtest(d, "y", id="id", time="t", test="nope")
    with pytest.raises(MethodIncompatibility, match="w has shape"):
        sp.pcdtest(d, "y", id="id", time="t", w=np.eye(3))
    with pytest.raises(MethodIncompatibility, match="bias correction"):
        sp.pcdtest(d, "y", id="id", time="t", test="bcsclm", w=np.ones((12, 12)))


def test_pcdtest_weights_dataframe_matches_array():
    d = het_panel()
    W = np.zeros((12, 12))
    W[0, 1] = W[1, 0] = W[4, 7] = 1.0
    Wdf = pd.DataFrame(W, index=range(1, 13), columns=range(1, 13))
    a = sp.pcdtest(d, "y", id="id", time="t", w=W)
    b = sp.pcdtest(d, "y", id="id", time="t", w=Wdf.iloc[::-1, ::-1])
    assert a.n_pairs == b.n_pairs == 2
    np.testing.assert_allclose(a.statistic, b.statistic, rtol=1e-14)


def test_pcdtest_short_pair_dropped_with_warning():
    df = pd.DataFrame(
        {
            "id": [1, 1, 1, 2, 2, 2, 3],
            "t": [1, 2, 3, 1, 2, 3, 3],
            "e": [0.1, 0.5, -0.2, 0.3, -0.1, 0.4, 1.0],
        }
    )
    with pytest.warns(UserWarning, match="fewer than two common periods"):
        r = sp.pcdtest(df, "e", id="id", time="t")
    assert r.n_pairs == 1


def test_cortab_group_must_be_constant_within_unit():
    d = het_panel()
    d.loc[d.index[0], "region"] = "z"
    with pytest.raises(MethodIncompatibility, match="changes within a unit"):
        sp.cortab(d, "y", id="id", time="t", group="region")


def test_cips_rejects_stationary_and_not_random_walks():
    rng = np.random.default_rng(4)
    n, t = 12, 40
    df = pd.DataFrame({"id": np.repeat(np.arange(n), t), "t": np.tile(np.arange(t), n)})
    df["stat"] = rng.normal(size=n * t)
    df["walk"] = np.cumsum(rng.normal(size=(n, t)), axis=1).ravel()
    s = sp.cips(df, "stat", id="id", time="t", type="drift", lags=1, reps=200)
    w = sp.cips(df, "walk", id="id", time="t", type="drift", lags=1, reps=200)
    assert s.p_value < 0.01
    assert w.p_value > 0.05
    assert s.details["critical_values"]["1%"] < s.details["critical_values"]["10%"]


def test_cips_and_xtmg_errors():
    d = het_panel()
    with pytest.raises(DataInsufficient, match="CADF regression could not be run"):
        sp.cips(d.groupby("id").head(5), "y", id="id", time="t", lags=2, reps=0)
    with pytest.raises(MethodIncompatibility, match="type must be"):
        sp.cips(d, "y", id="id", time="t", type="const")
    with pytest.raises(MethodIncompatibility, match="method must be one of"):
        sp.xtmg(d, F, id="id", time="t", method="amg")
    with pytest.raises(DataInsufficient, match="no more periods"):
        sp.xtmg(d.groupby("id").head(3), F, id="id", time="t")
    with pytest.raises(MethodIncompatibility, match="repeated index labels"):
        sp.xtrc(pd.concat([d, d.iloc[:1]]), F, id="id", time="t")
    dup = pd.concat([d, d.iloc[:1]], ignore_index=True)
    with pytest.raises(MethodIncompatibility, match="repeat a"):
        sp.xtrc(dup, F, id="id", time="t")
    with pytest.raises(MethodIncompatibility, match="delta must be"):
        sp.xtrc(d, F, id="id", time="t", delta="plm")
