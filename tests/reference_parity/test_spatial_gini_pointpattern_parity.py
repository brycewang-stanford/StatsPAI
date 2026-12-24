"""Parity of ``sp.spatial_gini`` and the point-pattern functions with PySAL.

Reference: PySAL ``inequality`` 1.2.0 (``Gini_Spatial``), ``pointpats``
2.6.0 and ``libpysal`` 4.15.1 (all BSD-3), run in a separate Python 3.12
environment on the data generated below (the generators are reproduced
here, so no data file is needed). Every number pinned is deterministic in
PySAL; permutation and CSR-simulation draws differ by construction
(another generator) and are not pinned.

Commands (PySAL side)::

    w = libpysal.weights.lat2W(6, 6, rook=True)
    gs = inequality.gini.Gini_Spatial(y, w, permutations=999)
    centrography.mean_center / manhattan_median / std_distance / ellipse
    QStatistic(xy, nx=3, ny=3).chi2, .chi2_pvalue
    distance_statistics.g(xy, support=30); .k(xy, support=sup); .l(...)
"""

from __future__ import annotations

import numpy as np
import pytest

import statspai as sp

RTOL = 1e-10  # deterministic sums of a few thousand terms in both libraries


def _lattice_income() -> tuple:
    rng = np.random.default_rng(42)
    grid = np.add.outer(np.arange(6), np.arange(6)).ravel().astype(float)
    y = np.round(20 + 3 * grid + rng.gamma(2.0, 2.0, 36), 4)
    nb = {}
    for r in range(6):
        for c in range(6):
            i = r * 6 + c
            nb[i] = [
                rr * 6 + cc
                for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1))
                if 0 <= rr < 6 and 0 <= cc < 6
            ]
    return y, sp.W(nb)


def test_spatial_gini_matches_pysal_gini_spatial() -> None:
    y, w = _lattice_income()
    res = sp.spatial_gini(y, w, permutations=999, seed=1)
    assert res.gini == pytest.approx(0.09987318502918942, rel=RTOL)  # gs.g
    assert res.wg == pytest.approx(373.9676, rel=RTOL)  # gs.wg
    assert res.wcg == pytest.approx(9637.530999999988, rel=RTOL)  # gs.wcg
    assert res.wcg_share == pytest.approx(0.0961425412163119, rel=RTOL)
    assert res.polarization == pytest.approx(2.7127402143084582, rel=RTOL)
    # PySAL p_sim = 0.001 and polarization_p_sim = 0.001 with 999
    # permutations: the observed wcg exceeds every permuted one, so the
    # value does not depend on the generator
    assert res.p_sim == pytest.approx(0.001)
    assert res.polarization_p_sim == pytest.approx(0.001)


def _pattern() -> np.ndarray:
    rng = np.random.default_rng(2026)
    cent = rng.uniform(0, 1000, (6, 2))
    blobs = [cc + rng.normal(0, 40, (25, 2)) for cc in cent]
    return np.vstack(blobs + [rng.uniform(0, 1000, (50, 2))]).round(3)


def test_centrography_matches_pointpats() -> None:
    xy = _pattern()
    c = sp.centrography(xy)
    np.testing.assert_allclose(
        c.mean_center, [564.5789350000001, 527.215155], rtol=RTOL
    )
    np.testing.assert_allclose(c.manhattan_median, [525.746, 520.622], rtol=RTOL)
    assert c.std_distance == pytest.approx(404.67516823551426, rel=RTOL)
    assert c.ellipse_major == pytest.approx(435.47702950654576, rel=RTOL)
    assert c.ellipse_minor == pytest.approx(375.7553238630577, rel=RTOL)
    assert c.ellipse_rotation == pytest.approx(-0.5147106951366316, rel=RTOL)
    # pointpats' BFGS stops at its default tolerance: its Euclidean median
    # (538.0704713, 465.7666304) has a total distance 2e-7 larger than ours;
    # Newton steps from there give ours (test_reference_stopping_points.py)
    dist = lambda z: np.linalg.norm(xy - z, axis=1).sum()  # noqa: E731
    assert dist(c.euclidean_median) <= dist(
        np.array([538.0704713453382, 465.7666303986371])
    )
    np.testing.assert_allclose(
        c.euclidean_median, [538.0704713, 465.7666304], atol=2e-3
    )


def test_weighted_centrography_matches_pointpats() -> None:
    xy = _pattern()
    # regenerate exactly the weights of the reference run
    rng = np.random.default_rng(2026)
    rng.uniform(0, 1000, (6, 2))
    for _ in range(6):
        rng.normal(0, 40, (25, 2))
    rng.uniform(0, 1000, (50, 2))
    w = np.round(rng.uniform(0.5, 2, len(xy)), 3)
    c = sp.centrography(xy, weights=w)
    np.testing.assert_allclose(
        c.mean_center, [575.9918916525878, 519.3336574933738], rtol=RTOL
    )
    assert c.ellipse_major == pytest.approx(434.5060677067584, rel=RTOL)
    assert c.ellipse_minor == pytest.approx(384.78157814557954, rel=RTOL)
    assert c.ellipse_rotation == pytest.approx(-0.5251652900960513, rel=RTOL)


@pytest.mark.parametrize(
    "nx, ny, chi2, pvalue, counts",
    [
        (3, 3, 55.6, 3.3747671229232727e-09, [3, 39, 32, 35, 20, 8, 20, 14, 29]),
        (4, 2, 45.76, 9.734124512104886e-08, [4, 34, 33, 31, 34, 30, 5, 29]),
    ],
)
def test_quadrat_matches_pointpats(
    nx: int, ny: int, chi2: float, pvalue: float, counts: list
) -> None:
    q = sp.quadrat_test(_pattern(), nx=nx, ny=ny)
    assert q.chi2 == pytest.approx(chi2, rel=RTOL)
    assert q.pvalue == pytest.approx(pvalue, rel=1e-8)  # chi2 survival function
    # pointpats numbers cells row by row from the bottom-left
    assert q.counts.ravel().tolist() == counts


def test_ripley_g_k_l_match_pointpats() -> None:
    xy = _pattern()
    g = sp.ripley(xy, "G", support=30, n_simulations=0)
    idx = [3, 7, 12, 20]
    np.testing.assert_allclose(
        g.support[idx],
        [16.503959127106548, 38.509237963248616, 66.01583650842619, 110.02639418071033],
        rtol=RTOL,
    )
    np.testing.assert_allclose(g.statistic[idx], [0.44, 0.805, 0.925, 0.985], rtol=RTOL)
    sup = np.linspace(0, 117.3, 24)
    k = sp.ripley(xy, "K", support=sup, n_simulations=0)
    np.testing.assert_allclose(
        k.statistic[idx],
        [3152.2637158188, 17043.5953448508, 46322.2481629644, 92537.63992878242],
        rtol=RTOL,
    )
    lf = sp.ripley(xy, "L", support=sup, n_simulations=0)
    np.testing.assert_allclose(
        lf.statistic[idx],
        [31.676437688028862, 73.65558291387045, 121.42828970437863, 171.62647124918504],
        rtol=RTOL,
    )
