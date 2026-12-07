"""``sp.pcdtest``, ``sp.cortab`` and ``sp.cips`` against R plm 2.6.7 / Stata 18.

Data: ``tests/_book_dec05r2_panel_het_data`` (written with
``to_csv(float_format="%.17g")``). R: ``p <- pdata.frame(d, index =
c("id", "t"))``. Tolerance 1e-9 relative: the same correlations and small
regressions in double precision on both sides.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp

from .._book_dec05r2_panel_het_data import (
    het_panel,
    het_panel_unbalanced,
    random_walk_panel,
    ring_weights,
)

RTOL = 1e-9  # same double-precision arithmetic on both sides


@pytest.mark.parametrize(
    "test, stat, pvalue",
    [
        # R: pcdtest(y ~ x1 + x2, data = pu, test = ...)  (unit-by-unit OLS)
        ("cd", 11.808141603116448, 3.5430595050586148e-32),
        ("lm", 194.40951057002809, 1.3823843783995647e-14),
        ("sclm", 11.176613301224448, 5.3077036962860267e-29),
        ("rho", 0.39706810084018507, None),
        ("absrho", 0.42914270103193519, None),
    ],
)
def test_pcdtest_formula_unbalanced(test, stat, pvalue):
    r = sp.pcdtest(
        het_panel_unbalanced(), id="id", time="t", formula="y ~ x1 + x2", test=test
    )
    np.testing.assert_allclose(r.statistic, stat, rtol=RTOL)
    if pvalue is None:
        assert r.pvalue is None
    else:
        np.testing.assert_allclose(r.pvalue, pvalue, rtol=1e-6)  # tail areas
    assert r.n_pairs == 66


@pytest.mark.parametrize(
    "test, stat",
    [
        # R: pcdtest(p$y, test = ...)
        ("cd", 9.0110833570305093),
        ("lm", 176.75996134416758),
        ("sclm", 9.6404172222681979),
        ("bcsclm", 9.211845793696769),
        ("rho", 0.28639102898340585),
        ("absrho", 0.36203371887633351),
    ],
)
def test_pcdtest_series(test, stat):
    r = sp.pcdtest(het_panel(), "y", id="id", time="t", test=test)
    np.testing.assert_allclose(r.statistic, stat, rtol=RTOL)


@pytest.mark.parametrize(
    "test, stat, pvalue",
    [
        # R: pcdtest(p$y, test = ..., w = W), W = ring_weights(12)
        ("cd", 2.3356131051527238, 0.019511414947086879),
        ("lm", 19.230414763147969, 0.083117528751275593),
        ("sclm", 1.4759022331999179, 0.13997013991792689),
        ("rho", 0.17408632240869515, None),
    ],
)
def test_pcdtest_local(test, stat, pvalue):
    r = sp.pcdtest(het_panel(), "y", id="id", time="t", test=test, w=ring_weights(12))
    np.testing.assert_allclose(r.statistic, stat, rtol=RTOL)
    if pvalue is not None:
        np.testing.assert_allclose(r.pvalue, pvalue, rtol=1e-9)
    assert r.local and r.n_pairs == 12


def test_pcdtest_on_xtmg_residuals():
    # R: cm <- pmg(y ~ x1 + x2, data = p, model = "cmg"); pcdtest(resid(cm))
    d = het_panel()
    cm = sp.xtmg(d, "y ~ x1 + x2", id="id", time="t", method="cce")
    r = sp.pcdtest(d, cm.model_info["resid"], id="id", time="t")
    np.testing.assert_allclose(r.statistic, -0.75674183712899057, rtol=1e-8)


def test_cortab_matches_plm():
    # R: cortab(p$y, grouping = p$region)
    tab = sp.cortab(het_panel(), "y", id="id", time="t", group="region")
    expected = pd.DataFrame(
        [
            [0.15462412368244680, 0.34894714265241478, 0.25990495463360475],
            [0.34894714265241478, 0.49632084852982006, 0.23013610763803358],
            [0.25990495463360475, 0.23013610763803358, 0.26205446680772221],
        ],
        index=["a", "b", "c"],
        columns=["a", "b", "c"],
    )
    np.testing.assert_allclose(tab.to_numpy(), expected.to_numpy(), rtol=RTOL)


@pytest.mark.parametrize(
    "kind, lags, stat",
    [
        # R: cipstest(p$x, type = ..., lags = ...); Stata pescadf x, lags(2)
        # [trend] gives -1.9353035776388499 / -2.689594290170843
        ("none", 2, -0.8321738980142962),
        ("drift", 2, -1.9353035776388452),
        ("trend", 2, -2.6895942901708634),
        ("drift", 1, -1.9077082976583348),
    ],
)
def test_cips_statistic(kind, lags, stat):
    r = sp.cips(
        random_walk_panel(), "x", id="id", time="t", type=kind, lags=lags, reps=0
    )
    np.testing.assert_allclose(r.statistic, stat, rtol=RTOL)


def test_cips_on_cce_residuals():
    # R: cipstest(resid(pmg(y ~ x1 + x2, data = p, model = "cmg")),
    #             type = "none", lags = 1)
    d = het_panel()
    cm = sp.xtmg(d, "y ~ x1 + x2", id="id", time="t", method="cce")
    r = sp.cips(
        d, cm.model_info["resid"], id="id", time="t", type="none", lags=1, reps=0
    )
    np.testing.assert_allclose(r.statistic, -3.5506156267984283, rtol=1e-8)


def test_cips_simulated_critical_values_match_pesaran_table():
    # Pesaran's (2007) table as printed by Stata 18 `pescadf lp, lags(2)` on
    # pder::HousePricesUS (N, T = 49, 29; table row N = 50, T = 30, constant):
    # cv1 -2.23, cv5 -2.11, cv10 -2.04. The table has no lagged differences,
    # so the simulation uses lags = 0 and 30 regression rows (31 periods).
    # Tolerance 0.03: two-decimal table plus Monte Carlo error of 1500 draws.
    rng = np.random.default_rng(5)
    n, t = 50, 31
    df = pd.DataFrame({"id": np.repeat(np.arange(n), t), "t": np.tile(np.arange(t), n)})
    df["x"] = rng.normal(size=n * t)
    r = sp.cips(df, "x", id="id", time="t", type="drift", lags=0, reps=1500, seed=2)
    cv = r.details["critical_values"]
    np.testing.assert_allclose(
        [cv["1%"], cv["5%"], cv["10%"]], [-2.23, -2.11, -2.04], atol=0.03
    )
