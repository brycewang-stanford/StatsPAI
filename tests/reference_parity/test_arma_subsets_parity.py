"""``sp.arma_subsets`` against ``TSA::armasubsets`` (leaps underneath).

Fixture: ``_fixtures/_generate_arma_subsets.R``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import statspai as sp

REF = json.loads(
    (Path(__file__).parent / "_fixtures" / "arma_subsets_tsa.json").read_text("utf-8")
)
CASES = {
    "sim": ("sim", {}),
    "sim_best3": ("sim", {"n_best": 3}),
    "lynx": ("lynx", {"max_size": 12}),
}


@pytest.mark.parametrize("key", sorted(CASES))
def test_same_subsets_and_criteria_as_tsa(key):
    name, options = CASES[key]
    ref = REF["fits"][key]
    res = sp.arma_subsets(
        np.array(REF["data"][name]), ref["nar"], ref["nma"], **options
    )
    assert res.n == ref["n"]
    tab = res.table.reset_index(drop=True).sort_values(["size", "rss"])
    terms = [[t] if isinstance(t, str) else t for t in ref["terms"].values()]
    mine = [
        [f"y-lag{j}" for j in ar] + [f"error-lag{j}" for j in ma]
        for ar, ma in zip(tab["ar"], tab["ma"])
    ]
    assert mine == terms
    # deterministic least squares in both: rounding error only
    for col in ("rss", "r2", "adj_r2", "bic"):
        np.testing.assert_allclose(tab[col], ref[col], rtol=1e-11)
    np.testing.assert_allclose(tab["cp"], ref["cp"], atol=1e-9)
    for i, coef in zip(tab.index, ref["coef"]):
        np.testing.assert_allclose(res.coefficients[i], coef, atol=1e-11)
