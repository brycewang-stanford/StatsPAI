"""sp.rd_optimized against optrdd, the method authors' R package.

Fixture: ``_fixtures/rd_optimized_optrdd.json``, produced by
``_fixtures/_generate_rd_optimized_R.R`` from the committed CSV (optrdd
1.0.2 from github.com/swager/optrdd with ``optimizer="quadprog"``, used
as a black box). Three cases: a continuous running variable at two
curvature bounds and a discrete one with sixteen support points. Both
sides are given the same curvature bound and the same variance
(``sigma.sq = 0.25``), so the weights solve the same minimax problem.

Where the gap comes from
------------------------
optrdd bounds the worst-case bias by a sum over a grid: with bin width
``w`` and grid points ``t_k`` at the bin centres it uses
``M w sum_k |G(t_k)|``, ``G(t) = sum gamma_i (|x_i| - t)_+``, where the
bias of the weights is ``M int |G|``. ``sp.rd_optimized`` uses the
integral. On bins aligned with the support of the discrete design the
grid programme can be written down. Solving it returns optrdd's estimate
to 3e-6 and its bias and weights to 1e-5, with an objective 1e-9 to 5e-9
below optrdd's, which is the accuracy of its quadprog call
(``test_optrdd_solves_its_grid_programme``). Judged by the exact
worst-case mean squared error its weights are never better than ours, and
the excess goes to zero with ``w``
(``test_exact_criterion_of_optrdd_weights_falls_to_ours``).

At optrdd's default bins the estimates differ by up to 1.2e-3 relative
(0.003 standard errors), the bias by 0.4%.

One difference is one-sided. optrdd's weights are orthogonal to the
running variable only to about 5e-5 on each side, so under the exact
formula their worst-case bias is unbounded (a steep enough slope breaks
them); the bias optrdd reports is the one of its discretised problem.
StatsPAI imposes the four moment conditions exactly and reports the
exact supremum, which the test also checks.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import optimize

import statspai as sp
from statspai.rd.optimized import worst_case_bias

FIX = Path(__file__).parent / "_fixtures"
REF = json.loads((FIX / "rd_optimized_optrdd.json").read_text(encoding="utf-8"))
DATA = pd.read_csv(FIX / "rd_optimized_data.csv")
CASES = [
    ("continuous", "continuous"),
    ("continuous_tight", "continuous"),
    ("discrete", "discrete"),
]


@pytest.mark.parametrize("key, design", CASES)
def test_same_estimator_as_optrdd(key, design):
    ref = REF[key]
    df = DATA[DATA["design"] == design].reset_index(drop=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.rd_optimized(df, "y", "x", M=ref["M"], sigma2=ref["sigma_sq"])
    mi = r.model_info
    gamma = np.zeros(len(df))
    gamma[mi["index"]] = mi["weights"]
    gamma_r = np.asarray(ref["gamma"])
    x = df["x"].to_numpy()

    # Same estimator up to the discretisation.
    assert abs(r.estimate - ref["tau_hat"]) < 0.01 * ref["sampling_se"]
    assert mi["max_bias"] == pytest.approx(ref["max_bias"], rel=0.005)
    assert gamma @ gamma == pytest.approx(gamma_r @ gamma_r, rel=0.002)
    assert np.corrcoef(gamma, gamma_r)[0, 1] > 0.9995

    # Worst-case mean squared error at the common variance: ours is
    # within 0.3% of the reference's own figure.
    ours = mi["max_bias"] ** 2 + ref["sigma_sq"] * gamma @ gamma
    theirs = ref["max_bias"] ** 2 + ref["sigma_sq"] * gamma_r @ gamma_r
    assert ours <= theirs * 1.003

    # The moment conditions hold exactly here, and the reported bias is
    # the exact supremum for these weights.
    right = x >= 0
    assert gamma[right] @ x[right] == pytest.approx(0.0, abs=1e-10)
    assert gamma[~right] @ x[~right] == pytest.approx(0.0, abs=1e-10)
    assert worst_case_bias(x, gamma, ref["M"]) == pytest.approx(mi["max_bias"])
    # The reference's weights miss the slope condition by about 5e-5.
    assert abs(gamma_r[right] @ x[right]) > 1e-6


def _exact_mse(x, gamma, M, sigma2):
    # optrdd's weights meet the moment conditions to about 1e-9 here
    for side, target in ((x >= 0, 1.0), (x < 0, -1.0)):
        X = np.column_stack([np.ones(side.sum()), x[side]])
        miss = np.array([target, 0.0]) - X.T @ gamma[side]
        assert np.abs(miss).max() < 1e-6
        gamma = gamma.copy()
        gamma[side] += X @ np.linalg.solve(X.T @ X, miss)
    return worst_case_bias(x, gamma, M) ** 2 + sigma2 * gamma @ gamma


def _grid_programme(x, M, sigma2, width):
    """Weights minimising ``(M w sum_k |G(t_k)|)^2 + sigma2 |gamma|^2``.

    By duality they are proportional to a function with a unit jump whose
    curvature is a point mass of at most ``kappa w`` at each bin centre
    (the support points are centres);
    ``kappa`` solves ``kappa * mse = M * bias``.
    """
    t = np.arange(np.abs(x).min() % width, 1.0, width)
    right = x >= 0
    bump = np.maximum(np.abs(x)[:, None] - t[None, :], 0.0) * width
    A = np.column_stack(
        [
            np.ones(x.size),
            np.where(right, x, 0.0),
            np.where(right, 0.0, x),
            np.where(right[:, None], bump, 0.0),
            np.where(right[:, None], 0.0, bump),
        ]
    )
    box = np.ones(A.shape[1])
    box[:3] = np.inf

    def weights(kappa):
        A_k = A.copy()
        A_k[:, 3:] *= kappa
        sol = optimize.lsq_linear(
            A_k, (~right).astype(float), bounds=(-box, box), method="bvls", tol=1e-15
        )
        f = A_k @ sol.x - ~right
        g = f / f[right].sum()
        G1 = np.where(right, g, 0.0) @ np.maximum(np.abs(x)[:, None] - t, 0.0)
        G0 = np.where(right, 0.0, g) @ np.maximum(np.abs(x)[:, None] - t, 0.0)
        return g, M * width * (np.abs(G1).sum() + np.abs(G0).sum())

    def gap(kappa):
        g, b = weights(kappa)
        return kappa * (b**2 + sigma2 * g @ g) - M * b

    return weights(optimize.brentq(gap, 1.0, 40.0, xtol=1e-13))


ALIGNED = {c["per_gap"]: c for c in REF["aligned"]}


@pytest.mark.parametrize("per_gap", sorted(ALIGNED))
def test_optrdd_solves_its_grid_programme(per_gap):
    ref = ALIGNED[per_gap]
    df = DATA[DATA["design"] == "discrete"].reset_index(drop=True)
    x, y = df["x"].to_numpy(), df["y"].to_numpy()
    g, bias = _grid_programme(x, 2.0, 0.25, 0.125 / per_gap)
    gamma_r = np.asarray(ref["gamma"])
    assert g @ y == pytest.approx(ref["tau_hat"], rel=5e-6)
    assert bias == pytest.approx(ref["max_bias"], rel=2e-5)
    np.testing.assert_allclose(g, gamma_r, rtol=0, atol=2e-5 * np.abs(g).max())

    # What is left is quadprog's stopping point: on optrdd's own objective
    # its weights are 1e-9 to 5e-9 above this solution, never below.
    width = 0.125 / per_gap
    t = np.arange(np.abs(x).min() % width, 1.0, width)
    bump = np.maximum(np.abs(x)[:, None] - t, 0.0)

    def objective(w):
        area = sum(np.abs((w * side) @ bump).sum() for side in (x >= 0, x < 0))
        return (2.0 * width * area) ** 2 + 0.25 * w @ w

    assert objective(g) < objective(gamma_r) < objective(g) * (1 + 1e-8)


def test_exact_criterion_of_optrdd_weights_falls_to_ours():
    df = DATA[DATA["design"] == "discrete"].reset_index(drop=True)
    x = df["x"].to_numpy()
    r = sp.rd_optimized(df, "y", "x", M=2.0, sigma2=0.25)
    g = r.model_info["weights"]
    ours = r.model_info["max_bias"] ** 2 + 0.25 * g @ g
    excess = [
        _exact_mse(x, np.asarray(ALIGNED[k]["gamma"]), 2.0, 0.25) - ours
        for k in (1, 2, 4, 8)
    ]
    assert min(excess) > 0
    assert np.all(np.diff(excess) < 0)
    assert excess[-1] < 3e-5 * ours


@pytest.mark.parametrize("key, design", CASES)
@pytest.mark.parametrize("criterion", ["mse", "flci"])
def test_weights_are_optimal(key, design, criterion):
    """No admissible direction lowers the exact criterion.

    The programme is convex, so a point no perturbation improves is the
    optimum. Directions: optrdd's weights, the local linear weights at three
    bandwidths, and random reweightings that keep the four constraints.
    """
    from statspai.rd._rdhonest import cv_bias, honest_weights

    ref = REF[key]
    df = DATA[DATA["design"] == design].reset_index(drop=True)
    x = df["x"].to_numpy()
    r = sp.rd_optimized(df, "y", "x", M=ref["M"], sigma2=0.25, criterion=criterion)
    g = np.zeros(len(df))
    g[r.model_info["index"]] = r.model_info["weights"]

    def value(gamma):
        b, s = worst_case_bias(x, gamma, ref["M"]), 0.5 * np.sqrt(gamma @ gamma)
        return b * b + s * s if criterion == "mse" else cv_bias(b / s) * s

    base = value(g)
    rng = np.random.default_rng(0)
    other = [honest_weights(x, 0.0, h, "triangular") - g for h in (0.4, 0.6, 0.9)]
    for scale in (0.2, 0.5, 2.0):
        v = rng.standard_normal(x.size) * (np.abs(x) < scale)
        for side in (x >= 0, x < 0):
            m = side & (np.abs(x) < scale)
            X = np.column_stack([np.ones(m.sum()), x[m]])
            v[m] -= X @ np.linalg.lstsq(X, v[m], rcond=None)[0]
        other.append(v * np.abs(g).max())
    for v in other:
        for eps in (1e-1, 1e-2, 1e-3, -1e-3, -1e-2):
            assert value(g + eps * v) >= base * (1 - 1e-12)
