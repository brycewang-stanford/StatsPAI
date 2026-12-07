"""R parity: sp.read_gal / sp.read_gwt / sp.spatial_correlogram against
spdep 1.4.2 (``read.gal``, ``read.gwt2nb``, ``nblag``, ``sp.correlogram``).

Evidence tier T2 (same data, deterministic statistics). Data: a 7 x 8
rook lattice and ``np.random.default_rng(20261208)`` draws, written to CSV
and read by R; the R commands are quoted next to each reference.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import statspai as sp


def _lattice_nb(r: int = 7, c: int = 8) -> dict:
    nb = {}
    for i in range(r):
        for j in range(c):
            nb[i * c + j] = [
                ii * c + jj
                for ii, jj in ((i - 1, j), (i, j - 1), (i, j + 1), (i + 1, j))
                if 0 <= ii < r and 0 <= jj < c
            ]
    return nb


def _y(nb: dict) -> np.ndarray:
    n = len(nb)
    Wr = np.zeros((n, n))
    for i, v in nb.items():
        Wr[i, v] = 1.0 / len(v)
    rng = np.random.default_rng(20261208)
    x1 = rng.normal(size=n)
    x2 = rng.uniform(size=n)
    u = np.linalg.solve(np.eye(n) - 0.4 * Wr, rng.normal(size=n))
    return np.linalg.solve(
        np.eye(n) - 0.3 * Wr, 1 + 0.8 * x1 - 0.5 * x2 + 0.4 * Wr @ x1 + u
    )


@pytest.fixture(scope="module")
def gal_w(tmp_path_factory):
    nb = _lattice_nb()
    # The file spdep::write.nb.gal(nb, "lat.gal") writes: header "56",
    # then "id k" and the neighbour line, 1-based.
    lines = ["56"]
    for i in range(56):
        lines += [f"{i + 1} {len(nb[i])}", " ".join(str(j + 1) for j in nb[i])]
    f = tmp_path_factory.mktemp("gal") / "lat.gal"
    f.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sp.read_gal(f), _y(nb)


def test_read_gal_structure(gal_w):
    w, _ = gal_w
    # R: card(read.gal("lat.gal")); sum = 194 links
    assert w.n == 56 and int(w.full().sum()) == 194
    assert sorted(w.neighbors[10]) == [2, 9, 11, 18]


def test_correlogram_I_matches_sp_correlogram(gal_w):
    w, y = gal_w
    tab = sp.spatial_correlogram(y, w, order=11)
    # R: sp.correlogram(read.gal("lat.gal"), y, order = 11, method = "I",
    #                   zero.policy = TRUE)$res
    I_ref = [0.20965292541375671, -0.01731561109741711, -0.08207519871083782,
             -0.08934538909128997, -0.00481105055852062, 0.07252930887406535,
             0.04132428718064272, -0.00442688824190626, -0.05522834814769093,
             -0.23280734106028456, -0.13808939754252397]  # fmt: skip
    E_ref = [-1 / 55] * 7 + [-0.0188679245283019, -0.0212765957446809,
                             -0.0270270270270270, -0.0434782608695652]  # fmt: skip
    V_ref = [0.00976438122404818, 0.00559177813374184, 0.00425514284140024,
             0.00374418073976334, 0.00373857669553545, 0.00422970790084138,
             0.00566848788159598, 0.00897879287861930, 0.01411202164271763,
             0.02327119431216087, 0.04317014959070859]  # fmt: skip
    # 1e-10: closed forms, rounding only.
    np.testing.assert_allclose(tab["I"], I_ref, rtol=1e-10)
    np.testing.assert_allclose(tab["expectation"], E_ref, rtol=1e-10)
    np.testing.assert_allclose(tab["variance"], V_ref, rtol=1e-10)


def test_correlogram_corr_matches_sp_correlogram(gal_w):
    w, y = gal_w
    co = sp.spatial_correlogram(y, w, order=5, method="corr")
    # R: sp.correlogram(read.gal("lat.gal"), y, order = 5, method = "corr")$res
    ref = [0.3922687148050636, -0.0463775990031383, -0.2187709184556349,
           -0.2703672529358536, -0.0169236144384065]  # fmt: skip
    np.testing.assert_allclose(co["corr"], ref, rtol=1e-10)


def test_read_gwt_matches_read_gwt2nb(tmp_path):
    f = tmp_path / "g.gwt"
    f.write_text("0 4 shp id\n3 2 2.5\n1 2 1.0\n2 3 2.5\n2 1 1.0\n", encoding="utf-8")
    w = sp.read_gwt(f)
    # R: nb <- read.gwt2nb("g.gwt", region.id = 1:4)
    #    unclass(nb): 2 | 1 3 | 2 | 0;  attr(nb, "GeoDa")$dist: 1 | 1 2.5 | 2.5
    assert w.neighbors == {1: [2], 2: [1, 3], 3: [2], 4: []}
    assert w.full()[1].tolist() == [1.0, 0.0, 2.5, 0.0]
