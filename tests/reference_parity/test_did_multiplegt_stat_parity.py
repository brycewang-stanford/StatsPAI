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
row then periods 2-6, or 3-6 for the placebo) read at full precision. Stata
keeps intermediate variables in single precision (relative 6e-8), so the
measured gap is up to 1.6e-7 in absolute terms (1.8e-6 relative on the
smallest estimate); the tolerance is 5e-7 absolute. Switcher and stayer counts
agree exactly.

The ``tiny`` panel below is checked the same way with ``estimator(as)``
and ``placebo(1)``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_ATOL = 5e-7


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


# (switchers, estimator, placebo) -> [(estimate, se, n_switchers, n_stayers)]
_STATA = {
    (None, "AS", 0): [
        (0.013645562851293525, 0.20826300777151333, 55, 294),
        (0.22904740273952484, 0.7067088934409276, 8, 58),
        (0.03319535337181555, 0.5201679187732206, 18, 49),
        (-0.09064351518948872, 0.673353926707889, 9, 62),
        (0.0836026668548584, 0.40601503682229984, 13, 58),
        (-0.27863323688507075, 0.5569115938723532, 7, 67),
    ],
    (None, "WAS", 0): [
        (0.07692125348013734, 0.20408373532590404, 55, 294),
        (0.22904740273952484, 0.7067089058192016, 8, 58),
        (0.13100301012904808, 0.48436449148043326, 18, 49),
        (-0.005105707049369829, 0.6298172140794492, 9, 62),
        (0.15852585860661098, 0.404078782493278, 13, 58),
        (-0.26420408487319946, 0.4914713603302123, 7, 67),
    ],
    (None, "AS", 1): [
        (0.4096902435825717, 0.35181961628654446, 31, 185),
        (0.1943547470229013, 0.5529296095375213, 14, 41),
        (1.2720399796962738, 1.837300853212739, 3, 43),
        (-0.017322883009910583, 0.763843055920685, 10, 48),
        (1.5841349959373476, 1.1051026436691913, 4, 53),
    ],
    (None, "WAS", 1): [
        (0.2933850989148424, 0.3384897883943474, 31, 185),
        (0.09389480286174352, 0.5536071452518385, 14, 41),
        (0.870979979634285, 1.6939710067895013, 3, 43),
        (-0.05957433581352231, 0.7150068454540703, 10, 48),
        (1.5841349959373474, 1.1051026995710682, 4, 53),
    ],
    ("up", "AS", 0): [
        (-0.05090703903330092, 0.33238241286898085, 33, 150),
        (-0.012490785121917725, 1.6874921962269918, 5, 36),
        (0.046304695308208466, 0.8458530197020468, 12, 26),
        (-0.2893642783164978, 1.792980388483852, 6, 32),
        (0.16995936632156372, 1.0280449102806386, 6, 26),
        (-0.39415276050567627, 0.7673079957246065, 4, 30),
    ],
    ("up", "WAS", 0): [
        (0.059754287803799516, 0.32906543587786663, 33, 150),
        (-0.012490785121917725, 1.6874922648226975, 5, 36),
        (0.17751288786530495, 0.8173048074703011, 12, 26),
        (-0.13877872909818376, 1.6193294788396373, 6, 32),
        (0.3074690784726824, 1.0225199635908298, 6, 26),
        (-0.34796221256256105, 0.6634201373068503, 4, 30),
    ],
    ("up", "AS", 1): [
        (0.5137218713821053, 0.7425490471319307, 19, 90),
        (0.05355341566933526, 1.2215258761762815, 9, 23),
        (1.7076499611139297, 4.601685256222335, 2, 23),
        (0.43893113136291506, 1.398486604553475, 5, 22),
        (1.285723050435384, 3.0732799485493016, 3, 22),
    ],
    ("up", "WAS", 1): [
        (0.31619775230392444, 0.6931120459656875, 19, 90),
        (-0.042221481983478255, 1.1313064061884475, 9, 23),
        (1.0276999672253926, 4.090900657062901, 2, 23),
        (0.2854277988274892, 1.4218688884425819, 5, 22),
        (1.285723050435384, 3.07327980047456, 3, 22),
    ],
    ("down", "AS", 0): [
        (0.11740420004986, 0.351898199781756, 22, 210),
        (0.631611051693405, 0.810374175577176, 3, 39),
        (0.00697661835748791, 1.28719058803483, 6, 38),
        (0.306798011695906, 0.492245966631838, 3, 49),
        (0.00958264880952383, 0.738609016733384, 7, 47),
        (-0.124607207207207, 1.95223478834995, 3, 37),
    ],
    ("down", "AS", 1): [
        (0.232229403617197, 0.526677158960728, 12, 121),
        (0.44779717948718, 0.797158149410295, 5, 31),
        (0.40082, 1.08119719610728, 1, 20),
        (-0.473576923076923, 1.45891734626533, 5, 39),
        (2.47937096774194, 0.607254250204435, 1, 31),
    ],
    ("down", "WAS", 0): [
        (0.11740420004986, 0.351898199781756, 22, 210),
        (0.631611051693405, 0.810374175577176, 3, 39),
        (0.00697661835748791, 1.28719058803483, 6, 38),
        (0.306798011695906, 0.492245966631838, 3, 49),
        (0.00958264880952383, 0.738609016733384, 7, 47),
        (-0.124607207207207, 1.95223478834995, 3, 37),
    ],
    ("down", "WAS", 1): [
        (0.232229403617197, 0.526677158960728, 12, 121),
        (0.44779717948718, 0.797158149410295, 5, 31),
        (0.40082, 1.08119719610728, 1, 20),
        (-0.473576923076923, 1.45891734626533, 5, 39),
        (2.47937096774194, 0.607254250204435, 1, 31),
    ],
}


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
    ref = np.array(_STATA[key], dtype=float)
    np.testing.assert_allclose(
        rows[["estimate", "se"]].to_numpy(), ref[:, :2], atol=_ATOL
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
