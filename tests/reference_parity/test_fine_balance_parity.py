"""``sp.fine_balance_distance`` / ``sp.optimal_match(fine=)`` against R
DOS2::fine and optmatch::pairmatch."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
REF = json.loads((FIX / "fine_balance_R.json").read_text(encoding="utf-8"))


def _problem():
    d = pd.read_csv(FIX / "fine_balance_data.csv")
    x = d.x.to_numpy()
    return d, np.abs(x[d.z == 1][:, None] - x[d.z == 0][None, :])


def test_expanded_matrix_is_dos2_fine():
    d, dist = _problem()
    wide = sp.fine_balance_distance(dist, d, "z", "g", mult=100)
    assert wide.shape == (35, 35)
    np.testing.assert_allclose(wide.to_numpy()[:15], dist, rtol=0, atol=0)
    # 100 times a sum of two-decimal numbers
    np.testing.assert_allclose(wide.to_numpy()[15:], REF["extras"], atol=1e-9)


def test_optimal_match_is_pairmatch_on_the_expanded_matrix():
    d, dist = _problem()
    fine = sp.optimal_match(d, "z", "x", distance=dist, fine="g")
    assert fine.distances.sum() == pytest.approx(REF["fine"]["total"], abs=1e-10)
    table = fine.fine_balance.set_index("g")
    assert table["control"].tolist() == REF["fine"]["controls"]
    assert table["treated"].tolist() == REF["treated"]
    plain = sp.optimal_match(d, "z", "x", distance=dist)
    assert plain.distances.sum() == pytest.approx(REF["plain"]["total"], abs=1e-10)
