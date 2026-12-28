"""Candidate split points of ``sp.bart_causal`` against R ``dbarts``.

The trees are sampled, the points they may split at are not: the fixture
holds every distinct split value found in 36,000 trees of ``dbarts::bart``
with ``usequants = FALSE``, for two values of ``numcut``. The R package
``BART`` returns its split points from ``bartModelMatrix``.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.mcmc.causal_bart import _cut_design

FIXTURES = Path(__file__).parent / "_fixtures"
R = json.loads((FIXTURES / "opt27_bart_cuts_R.json").read_text(encoding="utf-8"))
BART = json.loads((FIXTURES / "opt27_bart_matrix_R.json").read_text(encoding="utf-8"))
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


@pytest.mark.parametrize("numcut", [3, 6])
@pytest.mark.parametrize("cut_grid", ["quantile", "uniform"])
@pytest.mark.parametrize("column", COLUMNS)
def test_quantile_and_uniform_grids_are_those_of_bart(column, cut_grid, numcut):
    ours = _grid(cut_grid, numcut)[column]
    ref = BART[f"numcut_{numcut}"][cut_grid][column]
    if (column, numcut) == ("few", 3):
        # as many gaps as cutpoints: BART steps through them, the midpoints
        # here split the rows in the same way
        x = DATA[column].to_numpy()
        assert [list(x <= c) for c in ours] == [list(x <= c) for c in ref]
    else:
        np.testing.assert_allclose(ours, ref, rtol=1e-13)


def test_the_trees_of_bart_split_at_those_points():
    """A one-regressor fit is a step function that jumps at split points only."""
    x = np.linspace(DATA["many"].min(), DATA["many"].max(), 4001)
    fit = sp.bart("y ~ many", DATA, numcut=3, n_trees=20, draws=50, burnin=20, seed=1)
    level = fit.predict(pd.DataFrame({"many": x})).iloc[:, 0].to_numpy()
    jumps = x[1:][np.abs(np.diff(level)) > 1e-9]
    ref = np.asarray(BART["numcut_3"]["quantile"]["many"])
    assert len(jumps) == 3
    # each jump lies within one step of the evaluation grid
    np.testing.assert_allclose(jumps, ref, atol=x[1] - x[0])
