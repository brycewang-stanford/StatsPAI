"""The compiled kernels of the nested synthetic-control search, on known answers.

Each problem runs twice, through the numba kernel and through the Python
function it is compiled from: the search uses the first, and a machine without
numba uses the second. The answers come from geometry, from the optimality
conditions of the problem or from an exhaustive grid, never from the other run.
"""

from __future__ import annotations

import numpy as np
import pytest

from statspai.synth import _nested_global as ng


@pytest.fixture(params=["compiled", "python"])
def kernel(request):
    """Look a kernel up by name, compiled or as the Python it is written in."""

    def get(name):
        func = getattr(ng, name)
        return getattr(func, "py_func", func) if request.param == "python" else func

    return get


def _columns(*points):
    return np.asfortranarray(np.array(points, dtype=float).T).copy(order="C")


# --------------------------------------------------------------------------
# least squares over weights that sum to one
# --------------------------------------------------------------------------


@pytest.mark.parametrize("m", [1, 2, 3, 4])
def test_affine_lsq_meets_the_first_order_conditions(kernel, m):
    """The residual is orthogonal to every direction that keeps the sum at one."""
    P = np.random.default_rng(3).normal(size=(5, 6))
    S = np.array([4, 0, 5, 2], dtype=np.int64)
    a = np.empty(6)
    assert kernel("_affine_lsq")(P, S, m, a)
    chosen = P[:, S[:m]]
    assert a[:m].sum() == pytest.approx(1.0, abs=1e-14)
    residual = chosen @ a[:m]
    # Lagrange: P'Pa is the same number for every chosen column
    gradient = chosen.T @ residual
    np.testing.assert_allclose(gradient, residual @ residual, rtol=0, atol=1e-13)


def test_affine_lsq_projects_the_origin_on_a_line(kernel):
    """The line x + y = 1 comes nearest to the origin half way, at (1/2, 1/2)."""
    P = _columns((1.0, 0.0), (0.0, 1.0))
    a = np.empty(4)
    assert kernel("_affine_lsq")(P, np.array([0, 1], dtype=np.int64), 2, a)
    np.testing.assert_allclose(a[:2], [0.5, 0.5], rtol=0, atol=1e-15)


def test_affine_lsq_refuses_affinely_dependent_points(kernel):
    """Three points on a line, a repeated point, and more points than K + 1."""
    solve = kernel("_affine_lsq")
    a = np.empty(6)
    line = _columns((1.0, 0.0, 2.0), (2.0, 1.0, 2.0), (3.0, 2.0, 2.0))
    assert not solve(line, np.array([0, 1, 2], dtype=np.int64), 3, a)
    assert not solve(line, np.array([1, 1], dtype=np.int64), 2, a)
    plane = _columns((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))
    assert not solve(plane, np.array([0, 1, 2, 3], dtype=np.int64), 4, a)


# --------------------------------------------------------------------------
# nearest point of a convex hull
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "points, weights",
    [
        # a corner: the hull lies beyond (1, 1)
        ([(1, 1), (3, 1), (1, 4)], [1, 0, 0]),
        # the foot of the perpendicular on the edge from (2, 0) to (0, 1)
        ([(2, 0), (0, 1), (3, 3)], [0.2, 0.8, 0]),
        # the origin inside the triangle: barycentric coordinates
        ([(2, 0), (0, 2), (-1, -1)], [0.25, 0.25, 0.5]),
    ],
)
def test_nearest_in_hull_by_hand(kernel, points, weights):
    w = np.empty(3)
    kernel("_nearest_in_hull")(_columns(*points), w)
    np.testing.assert_allclose(w, weights, rtol=0, atol=1e-12)


@pytest.mark.parametrize("seed", range(12))
def test_nearest_in_hull_is_certified(kernel, seed):
    """x is the nearest point if and only if x'p >= x'x for every column p."""
    rng = np.random.default_rng(seed)
    K, J = int(rng.integers(2, 7)), int(rng.integers(5, 25))
    P = rng.normal(size=(K, J)) + rng.uniform(0, 1.5) * rng.normal(size=(K, 1))
    w = np.empty(J)
    kernel("_nearest_in_hull")(P, w)
    assert w.min() >= 0.0
    assert w.sum() == pytest.approx(1.0, abs=1e-14)
    x = P @ w
    assert (x @ P).min() >= x @ x - 1e-10 * np.square(P).sum(axis=0).max()


# --------------------------------------------------------------------------
# the outer problem
# --------------------------------------------------------------------------

# Two predictors and three donors, all as distances from the treated unit. The
# hull of the donors misses the origin, so the weights move with V.
D = np.array([[1.0, 3.0, 2.0], [2.0, 0.5, 3.0]])
E = np.array([[1.0, -0.6, 0.4], [0.3, 0.2, -1.0], [0.8, -0.5, 0.1]])


def _edge_weights(u):
    """Donors 1 and 2 span the edge that faces the origin: the foot on it."""
    r = np.exp(np.asarray(u, dtype=float) / 2.0)
    p, q = r * D[:, 0], r * D[:, 1]
    share = np.clip(p @ (p - q) / ((p - q) @ (p - q)), 0.0, 1.0)
    return np.array([1.0 - share, share, 0.0])


@pytest.mark.parametrize("u", [(0.0, 0.0), (0.0, -1.0), (-2.0, 0.0), (0.0, -9.0)])
def test_outer_loss_is_the_outcome_fit_at_the_inner_optimum(kernel, u):
    P, w = np.empty_like(D), np.empty(3)
    loss = kernel("_outer_loss")(np.array(u), D, E, P, w)
    expected = _edge_weights(u)
    np.testing.assert_allclose(w, expected, rtol=0, atol=1e-12)
    assert loss == pytest.approx(float(np.square(E @ expected).sum()), rel=1e-12)


@pytest.mark.parametrize("top", [0, 1, -1])
def test_evolve_reaches_the_minimum_of_an_exhaustive_grid(kernel, top):
    """The loss depends on V2/V1 only, so one line of ratios holds every V."""
    low = float(np.log(ng.RATIO_BOUND))
    if top == 0:
        ratios = [(0.0, x) for x in np.linspace(low, 0.0, 20001)]
    elif top == 1:
        ratios = [(x, 0.0) for x in np.linspace(low, 0.0, 20001)]
    else:
        ratios = [(min(-x, 0.0), min(x, 0.0)) for x in np.linspace(low, -low, 40001)]
    grid = min(float(np.square(E @ _edge_weights(u)).sum()) for u in ratios)

    # as the solver starts: some entries at a bound, where the loss is not flat
    rng = np.random.default_rng(0)
    start = rng.uniform(low, 0.0, size=(20, 2))
    at_bound = rng.random((20, 2))
    start[at_bound < 0.15] = low
    start[at_bound > 0.85] = 0.0
    u, loss = kernel("_evolve")(start, top, D, E, low, 400, 40, 1e-12, 7)
    assert np.all((u >= low) & (u <= 0.0))
    if top >= 0:
        assert u[top] == 0.0
    # never above the grid, and below it only by what the grid's step can miss
    assert loss <= grid * (1.0 + 1e-9)
    assert loss == pytest.approx(grid, rel=1e-5)
    assert loss == pytest.approx(
        float(np.square(E @ _edge_weights(u)).sum()), rel=1e-10
    )


def test_solver_reaches_the_same_minimum():
    """The whole search, against the same exhaustive grid."""
    low = float(np.log(ng.RATIO_BOUND))
    line = np.linspace(low, -low, 40001)
    grid = min(
        float(np.square(E @ _edge_weights((min(-x, 0.0), min(x, 0.0)))).sum())
        for x in line
    )
    fit = ng.solve_nested_global(D, E)
    assert fit["loss"] <= grid * (1.0 + 1e-12)
    assert fit["loss"] == pytest.approx(grid, rel=1e-5)
    np.testing.assert_allclose(fit["w"], _edge_weights(fit["u"]), rtol=0, atol=1e-10)
