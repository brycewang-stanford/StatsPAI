"""``sp.garch(constraints='positive_variance')``: the search across the unit
circle keeps only climbs that end at a maximum.

Daníelsson's Chapter 8 backtest (window ending on day 2151 of the S&P 500
returns) gave Stata's maximum (ll -1290.9087) on one machine and, after a
1e-12 change in the data, ll -1288.1274 at omega < 0, alpha < 0,
beta = 1.02. That point is the start of the last pocket climb (target root
1.02), which did not move. Beyond the unit circle the likelihood rises with
the root until the variances turn negative (about 1.03 there), so there is
no maximum to find, and whether the search tried that start depended on
where a grid climb stopped. The series here, simulated from a stationary
GARCH(1,1), have the same shape: up to 1.52.0, seeds 4, 53 and 70 ended on
the stalled start (root 1.02, ``interior`` False).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import statspai as sp
from statspai.timeseries import _garch_exog as gx
from statspai.timeseries import _garch_pocket as gp
from statspai.timeseries.garch import _garch_filter


def _garch11(seed: int, n: int = 1000) -> np.ndarray:
    """GARCH(1,1) with omega 0.02, alpha 0.06, beta 0.92, after 200 draws."""
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n + 200)
    x = np.zeros(n + 200)
    s2 = 0.02 / (1 - 0.06 - 0.92)
    for i in range(n + 200):
        x[i] = e[i] * np.sqrt(s2)
        s2 = 0.02 + 0.06 * x[i] ** 2 + 0.92 * s2
    return x[200:]


@pytest.fixture(scope="module")
def setup():
    from scipy.optimize import minimize

    y = _garch11(4)
    var0 = float(np.mean(y**2))
    floor = gx.VARIANCE_FLOOR * var0
    scale = np.array([var0, 1.0, 1.0])

    def s2_of(th):
        return _garch_filter(th, y, 1, 1, False, "stata")[0]

    def objective(th):
        s2, _, ll, _ = _garch_filter(th, y, 1, 1, False, "stata")
        if not np.min(s2) > floor or not np.all(np.isfinite(ll)):
            return 1e15
        return float(-ll.sum())

    def value_and_grad(th):
        s2, _, ll, sc = _garch_filter(th, y, 1, 1, False, "stata", True)
        if not np.min(s2) > floor or not np.all(np.isfinite(ll)):
            return 1e15, np.zeros(3)
        return float(-ll.sum()), -sc.sum(axis=0)

    def climb(x0):
        res = minimize(
            value_and_grad, x0, jac=True, method="L-BFGS-B",
            options={"maxiter": 2000, "ftol": 1e-14, "gtol": 1e-8},
        )  # fmt: skip
        return float(res.fun), np.asarray(res.x, float)

    def statistic(th):
        sc = _garch_filter(th, y, 1, 1, False, "stata", True)[3]
        return gx.score_statistic(sc, scale)

    f_hat, th_hat = climb(np.array([0.1 * var0, 0.1, 0.8]))
    # a local optimum with its root in [0.95, 1.005): the pocket search
    # starts from it
    near = gp.linear_block_fit(
        np.array([0.0, 0.0, 0.97]), [0, 1], s2_of, objective, var0, floor
    )
    return dict(
        y=y, var0=var0, floor=floor, s2_of=s2_of, objective=objective,
        climb=climb, statistic=statistic, f_hat=f_hat, th_hat=th_hat, near=near,
    )  # fmt: skip


def test_interior_maximum_is_a_stationary_point(setup):
    assert setup["statistic"](setup["th_hat"]) < 1e-6
    assert 0.0 < setup["th_hat"][2] < 1.0


def test_stalled_start_beyond_the_unit_circle_is_not_a_maximum(setup):
    s = setup
    th = np.array([0.0, 0.0, 1.02])
    stalled = gp.linear_block_fit(
        th, [0, 1], s["s2_of"], s["objective"], s["var0"], s["floor"]
    )
    assert stalled is not None
    f_stall, x_stall = s["climb"](stalled)
    # the climb does not leave its start, and its likelihood is above the
    # interior maximum ...
    assert x_stall[2] == pytest.approx(1.02, abs=1e-9)
    assert -f_stall > -s["f_hat"]
    # ... but the likelihood still rises there: no maximum
    assert s["statistic"](x_stall) > 1.0
    # the likelihood keeps rising with the root beyond it
    further = gp.linear_block_fit(
        np.array([0.0, 0.0, 1.025]), [0, 1], s["s2_of"], s["objective"],
        s["var0"], s["floor"],
    )  # fmt: skip
    assert further is not None
    assert s["objective"](further) < f_stall


def test_pocket_search_keeps_no_stalled_climb(setup):
    s = setup
    pocket = gp.pocket_search(
        [s["th_hat"], s["near"]], [s["f_hat"], s["objective"](s["near"])],
        [2], [0, 1], s["s2_of"], s["objective"], s["climb"], s["var0"],
        s["floor"], s["statistic"],
    )  # fmt: skip
    assert pocket is None or s["statistic"](pocket[1]) < 1e-2


@pytest.mark.parametrize("seed", [4, 53, 70])
def test_positive_variance_fit_is_the_interior_maximum(seed):
    y = _garch11(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        free = sp.garch(y, mean=False, vce="oim", constraints="positive_variance")
        restricted = sp.garch(y, mean=False, vce="oim")
    # the maximum is interior to the stationary region, so relaxing the
    # restrictions leaves it where it is
    assert free.log_likelihood == pytest.approx(restricted.log_likelihood, abs=1e-6)
    np.testing.assert_allclose(
        free.params.to_numpy(), restricted.params.to_numpy(), rtol=1e-4
    )
    assert (free.diagnostics or {}).get("interior", True) is True
    assert "explosive_root" not in (free.diagnostics or {})
    assert free.std_errors.notna().all()
