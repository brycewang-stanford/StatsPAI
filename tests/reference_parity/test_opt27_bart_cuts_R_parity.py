"""Candidate split points of ``sp.bart_causal`` against R ``dbarts``.

The trees are sampled, the points they may split at are not: the fixture
holds every distinct split value found in 36,000 trees of ``dbarts::bart``
with ``usequants = FALSE``, for two values of ``numcut``.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from statspai.mcmc.causal_bart import _cut_design

FIXTURES = Path(__file__).parent / "_fixtures"
R = json.loads((FIXTURES / "opt27_bart_cuts_R.json").read_text(encoding="utf-8"))
DATA = pd.read_csv(FIXTURES / "opt27_bart_cuts.csv")
COLUMNS = ["many", "ties", "few", "binary"]


def _grid(cut_grid, numcut):
    X = DATA[COLUMNS].to_numpy(dtype=float)
    return dict(zip(COLUMNS, _cut_design(X, numcut, cut_grid)[2]))


@pytest.mark.parametrize("numcut", [3, 6])
@pytest.mark.parametrize("column", COLUMNS)
def test_range_grid_is_the_grid_of_dbarts(column, numcut):
    ours = _grid("range", numcut)[column]
    np.testing.assert_allclose(ours, R[f"numcut_{numcut}"][column], rtol=1e-13)


@pytest.mark.parametrize("numcut", [3, 6])
@pytest.mark.parametrize("column", ["many", "ties"])
def test_uniform_grid_is_the_grid_of_dbarts_with_many_values(column, numcut):
    ours = _grid("uniform", numcut)[column]
    np.testing.assert_allclose(ours, R[f"numcut_{numcut}"][column], rtol=1e-13)


def test_uniform_grid_splits_few_values_as_dbarts_does():
    # with at most numcut + 1 values 'uniform' takes the midpoints: other
    # numbers than dbarts, and the same set of partitions of the rows
    for column in ("few", "binary"):
        x = DATA[column].to_numpy(dtype=float)
        ours = {tuple(x <= c) for c in _grid("uniform", 6)[column]}
        theirs = {tuple(x <= c) for c in R["numcut_6"][column]}
        assert ours == theirs
