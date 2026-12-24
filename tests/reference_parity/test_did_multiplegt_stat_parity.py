"""``sp.did_multiplegt_stat`` against Stata ``did_multiplegt_stat``.

Stata 18 MP, ``did_multiplegt_stat`` from SSC, used as a black box.

Panel: :func:`_panel` (80 units, 6 periods, treatment in {0, 1, 2}, 5 % of
rows missing), written with ``to_csv`` and read with ``import delimited
..., asdouble``. Commands:

    did_multiplegt_stat y g t d, estimator(as was) placebo(1) exact_match ///
        graph_off
    did_multiplegt_stat y g t d, estimator(as was) placebo(1) exact_match ///
        graph_off switchers(up)

and the second one with ``switchers(down)``. Numbers are ``e(AS)``,
``e(WAS)``, ``e(Placebo_1_AS)`` and ``e(Placebo_1_WAS)`` (estimate, SE; pooled
row then periods 2-6, or 3-6 for the placebo) in
``_fixtures/did_double_Stata.csv`` (``_generate_did_double_Stata.do``, run
under ``set type double``). Observed 3e-14, held to 1e-10. The first version
let Stata keep its intermediate variables in single precision and was up to
1.8e-6 away. Switcher and stayer counts agree exactly.

The ``tiny`` panel below is checked the same way with ``estimator(as)``
and ``placebo(1)``.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = pathlib.Path(__file__).parent / "_fixtures"
_ATOL = 5e-7  # the tiny panel, run on data stored as float


def _panel() -> pd.DataFrame:
    rng = np.random.default_rng(2024)
    G, T = 80, 6
    rows = []
    for g in range(G):
        d = int(rng.integers(0, 3))
        a = rng.normal()
        for t in range(1, T + 1):
            if t > 1 and rng.uniform() < 0.25:
                d = int(np.clip(d + rng.choice([-1, 1, 2]), 0, 2))
            y = a + 0.3 * t + 0.5 * d + rng.normal()
            rows.append((g, t, d, round(y, 4)))
    df = pd.DataFrame(rows, columns=["g", "t", "d", "y"])
    drop = rng.uniform(size=len(df)) < 0.05
    return df.loc[~drop].reset_index(drop=True)


def _stata() -> dict:
    """(switchers, estimator, placebo) -> rows of (estimate, se, switchers,
    stayers), the pooled row first."""
    d = pd.read_csv(
        _FIX / "did_double_Stata.csv", na_values=".", skipinitialspace=True
    ).dropna(subset=["estimate", "n1"])
    out = {}
    for block, est, lag in (
        ("AS", "AS", 0),
        ("WAS", "WAS", 0),
        ("Placebo_1_AS", "AS", 1),
        ("Placebo_1_WAS", "WAS", 1),
    ):
        for spec, sw in (("all", None), ("up", "up"), ("down", "down")):
            rows = d[(d.block == block) & (d.spec == spec)]
            out[(sw, est, lag)] = rows[["estimate", "se", "n1", "n2"]].to_numpy(float)
    return out


_STATA = _stata()


def test_fixture_panel_is_the_panel_below() -> None:
    pd.testing.assert_frame_equal(
        pd.read_csv(_FIX / "did_multiplegt_stat_panel.csv"), _panel(), check_exact=True
    )


@pytest.fixture(scope="module")
def results() -> dict:
    df = _panel()
    return {
        sw: sp.did_multiplegt_stat(
            df, "y", "g", "t", "d", placebo=1, switchers=sw
        ).detail
        for sw in (None, "up", "down")
    }


@pytest.mark.parametrize("key", list(_STATA), ids=lambda k: f"{k[0]}-{k[1]}-pl{k[2]}")
def test_matches_stata(results, key) -> None:
    sw, est, lag = key
    det = results[sw]
    rows = det[(det.estimator == est) & (det.placebo == lag)]
    rows = rows[rows.estimate.notna()]
    ref = _STATA[key]
    assert len(ref) >= 5
    np.testing.assert_allclose(
        rows[["estimate", "se"]].to_numpy(), ref[:, :2], rtol=1e-10
    )
    np.testing.assert_array_equal(
        rows[["n_switchers", "n_stayers"]].to_numpy(), ref[:, 2:]
    )


def test_tiny_panel_matches_stata() -> None:
    # 10 units x 3 periods; Stata: did_multiplegt_stat y g t d,
    # estimator(as) placebo(1) exact_match graph_off
    y = [
        -0.802,
        -2.126,
        -1.974,
        1.136,
        1.246,
        1.093,
        0.749,
        2.384,
        3.057,
        -0.958,
        0.642,
        0.845,
        -0.084,
        -1.247,
        -1.876,
        -0.713,
        -0.16,
        -0.223,
        0.41,
        1.24,
        -0.403,
        -0.981,
        -1.154,
        -2.443,
        -0.038,
        -0.342,
        -1.39,
        -1.091,
        -2.446,
        -2.221,
    ]
    d = [0, 1, 1] * 3 + [0, 0, 1] * 3 + [0, 0, 0] * 4
    df = pd.DataFrame(
        {"g": np.repeat(np.arange(10), 3), "t": np.tile([1, 2, 3], 10), "d": d, "y": y}
    )
    det = sp.did_multiplegt_stat(
        df, "y", "g", "t", "d", estimator="as", placebo=1
    ).detail
    eff = det[det.placebo == 0]
    # e(AS): pooled .458898790180683 (V .152629043818271), as_2 SE
    # .834462517961171, as_3 SE .6252225499631
    assert eff.estimate.iloc[0] == pytest.approx(0.458898790180683, abs=_ATOL)
    assert eff.se.iloc[0] == pytest.approx(np.sqrt(0.152629043818271), abs=_ATOL)
    np.testing.assert_allclose(
        eff.se.iloc[1:], [0.834462517961171, 0.6252225499631], atol=_ATOL
    )
    pl = det[(det.placebo == 1) & (det.level == "aggregate")].iloc[0]
    # e(Placebo_1_AS): .58049996693929, V 1.3861321015113
    assert pl.estimate == pytest.approx(0.58049996693929, abs=_ATOL)
    assert pl.se == pytest.approx(np.sqrt(1.3861321015113), abs=_ATOL)
