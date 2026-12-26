"""``sp.notears`` against the authors' implementation of NOTEARS.

Reference: ``notears.linear.notears_linear`` (github.com/xunzheng/notears,
Apache-2.0) with ``lambda1 = 0.1`` and the least-squares loss, on the
standardised data ``sp.notears`` builds
(``_fixtures/_generate_notears_data.py``; weights in
``notears_reference.json`` from ``_generate_notears_reference.py``).

What is compared:

* the thresholded graph (``|w| >= 0.3``): exact, every edge with its
  direction, on every design of the fixture;
* the exact solution next to each set of weights: 1e-10.

The weights themselves differ by up to 1e-2, and the reason is where
L-BFGS-B stops. The problem is not convex, the penalty reaches 1e8 and more,
and each inner problem ends on a relative change of 2e-9 in the objective.
The reference does not reproduce itself more closely: under scipy 1.13 and
under scipy 1.17 its own weights differ by up to 1.3e-2 on these designs.
Its weights are up to 3e-2 away from the solution of the programme it
solves, and so are ours. That solution is known exactly: at an acyclic
``W`` the constraint has a zero gradient, so each column is a lasso on the
variables that are not its descendants. Started from the reference's weights
or from ours, it is the same matrix. The fixture keeps the designs where
every reference weight is at least 0.1 away from the threshold, so the graph
does not hinge on those digits.

Through 1.43.1 ``sp.notears`` took the dual step after every inner solve,
with the penalty already raised, instead of first raising the penalty
until the constraint had fallen (Algorithm 1 of Zheng et al. 2018). On
the first twelve candidate designs it ended at the reference's graph in
eight; it now does in all twelve.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import expm
from sklearn.linear_model import Lasso

import statspai as sp

_FIX = pathlib.Path(__file__).parent / "_fixtures"
REF = json.loads((_FIX / "notears_reference.json").read_text(encoding="utf-8"))
_spec = importlib.util.spec_from_file_location(
    "_generate_notears_data", _FIX / "_generate_notears_data.py"
)
_gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_gen)
SEEDS = sorted(REF["cases"], key=int)


def _fit(seed, **kwargs):
    X, _ = _gen.make(int(seed))
    ref = REF["cases"][seed]
    assert list(X.shape) == ref["shape"]
    assert float(np.abs(X).sum()) == pytest.approx(ref["checksum"], rel=1e-12)
    df = pd.DataFrame(X, columns=[f"v{i}" for i in range(X.shape[1])])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return sp.notears(df, **kwargs), np.asarray(ref["W"])


def test_fixture_designs_are_clear_of_the_threshold():
    assert len(SEEDS) >= 12
    n_edges = 0
    for seed in SEEDS:
        W = np.asarray(REF["cases"][seed]["W"])
        assert np.min(np.abs(np.abs(W) - 0.3)) >= 0.1
        n_edges += int((np.abs(W) >= 0.3).sum())
    assert n_edges >= 40


@pytest.mark.parametrize("seed", SEEDS)
def test_graph_is_the_reference_graph_and_weights_are_close(seed):
    res, W = _fit(seed)
    ours = res["adjacency"].to_numpy()
    want = np.where(np.abs(W) >= 0.3, W, 0.0)
    assert np.array_equal(ours != 0, want != 0)
    np.testing.assert_allclose(ours, want, rtol=0, atol=5e-2)
    assert res["is_dag"]
    assert res["n_edges"] == int((want != 0).sum())


def _exact_solution(W, X):
    """The NOTEARS programme solved exactly on the graph of ``W``."""
    d = len(W)
    reach = expm((np.abs(W) > 0.02).astype(float))
    out = np.zeros((d, d))
    for j in range(d):
        a = [i for i in range(d) if i != j and reach[j, i] < 1e-12]
        if a:
            fit = Lasso(alpha=0.1, fit_intercept=False, tol=1e-15, max_iter=10**6)
            out[a, j] = fit.fit(X[:, a], X[:, j]).coef_
    return out


@pytest.mark.parametrize("seed", SEEDS)
def test_both_stop_short_of_the_same_exact_solution(seed):
    res, ref = _fit(seed, w_threshold=0.0)
    ours = res["adjacency"].to_numpy()
    _, X = _gen.make(int(seed))
    exact = _exact_solution(ref, X)
    np.testing.assert_allclose(_exact_solution(ours, X), exact, rtol=0, atol=1e-10)
    stopped_short = np.abs(ref - exact).max()
    # Where L-BFGS stops depends on the platform's rounding. With the data
    # moved in the last digit (600 draws on each of the six designs that
    # react), the reference ends up to 2.21 of these units from the exact
    # solution and up to 1.21 from its own stored weights; sp.notears up to
    # 2.14 and 1.14. A bound of one unit is one the reference itself fails.
    assert np.abs(ours - exact).max() <= 3 * stopped_short
    assert np.abs(ours - ref).max() <= 2 * stopped_short
