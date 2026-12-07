"""Book problem reports, 2026-12-08 round: ``sp.garch`` speed, the
``constraints=`` opt-in and regressors in the mean (``exog=``).

Reference numbers come from Stata 18 MP ``arch``, run on the same data
(the simulated series are written with ``repr`` floats and read back with
``import delimited ..., asdouble``); the commands are next to each number.
Stata stops when its own convergence criteria are met, which leaves its
point about 1e-6 below the maximum of the log likelihood; that is where the
tolerances on its estimates come from.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility
from statspai.timeseries.garch import _filter_kernel, _filter_loop, _garch_filter

# Effective federal funds rate, monthly, 1955:01-2000:12 (FRED FEDFUNDS as
# shipped with Hamilton's Time Series Analysis), 552 observations.
_FEDFUNDS = """
1.37 1.29 1.35 1.43 1.43 1.62 1.68 1.9 2.18 2.24 2.35 2.48 2.44 2.5 2.5
2.62 2.75 2.71 2.74 2.74 2.95 2.96 2.88 2.94 2.93 3 2.96 3 3 3 2.99 3.24
3.5 3.5 3.22 2.98 2.72 1.67 1.2 1.26 0.63 0.93 0.68 1.53 1.76 1.8 2.27
2.42 2.48 2.4 2.8 2.96 2.9 3.39 3.44 3.5 3.76 3.98 4 3.99 3.99 3.97 3.84
3.92 3.85 3.32 3.23 2.98 2.6 2.47 2.44 1.98 1.45 2.54 2.02 1.5 1.98 1.73
1.17 2 1.88 2.26 2.61 2.33 2.15 2.37 2.85 2.78 2.36 2.68 2.71 2.93 2.9
2.9 2.94 2.93 2.92 3 2.98 2.9 3 2.99 3.02 3.49 3.48 3.5 3.48 3.38 3.48
3.48 3.43 3.47 3.5 3.5 3.42 3.5 3.45 3.36 3.52 3.85 3.9 3.98 4.04 4.09
4.1 4.04 4.09 4.12 4.01 4.08 4.1 4.32 4.42 4.6 4.65 4.67 4.9 5.17 5.3
5.53 5.4 5.53 5.77 5.4 4.94 5 4.53 4.05 3.94 3.98 3.79 3.9 3.99 3.88
4.13 4.51 4.6 4.71 5.05 5.76 6.11 6.07 6.02 6.03 5.78 5.91 5.82 6.02 6.3
6.61 6.79 7.41 8.67 8.9 8.61 9.19 9.15 9 8.85 8.97 8.98 8.98 7.76 8.1
7.94 7.6 7.21 6.61 6.29 6.2 5.6 4.9 4.14 3.72 3.71 4.15 4.63 4.91 5.31
5.56 5.55 5.2 4.91 4.14 3.5 3.29 3.83 4.17 4.27 4.46 4.55 4.8 4.87 5.04
5.06 5.33 5.94 6.58 7.09 7.12 7.84 8.49 10.4 10.5 10.78 10.01 10.03 9.95
9.65 8.97 9.35 10.51 11.31 11.93 12.92 12.01 11.34 10.06 9.45 8.53 7.13
6.24 5.54 5.49 5.22 5.55 6.1 6.14 6.24 5.82 5.22 5.2 4.87 4.77 4.84 4.82
5.29 5.48 5.31 5.29 5.25 5.02 4.95 4.65 4.61 4.68 4.69 4.73 5.35 5.39
5.42 5.9 6.14 6.47 6.51 6.56 6.7 6.78 6.79 6.89 7.36 7.6 7.81 8.04 8.45
8.96 9.76 10.03 10.07 10.06 10.09 10.01 10.24 10.29 10.47 10.94 11.43
13.77 13.18 13.78 13.82 14.13 17.19 17.61 10.98 9.47 9.03 9.61 10.87
12.81 15.85 18.9 19.08 15.93 14.7 15.72 18.52 19.1 19.04 17.82 15.87
15.08 13.31 12.37 13.22 14.78 14.68 14.94 14.45 14.15 12.59 10.12 10.31
9.71 9.2 8.95 8.68 8.51 8.77 8.8 8.63 8.98 9.37 9.56 9.45 9.48 9.34 9.47
9.56 9.59 9.91 10.29 10.32 11.06 11.23 11.64 11.3 9.99 9.43 8.38 8.35
8.5 8.58 8.27 7.97 7.53 7.88 7.9 7.92 7.99 8.05 8.27 8.14 7.86 7.48 6.99
6.85 6.92 6.56 6.17 5.89 5.85 6.04 6.91 6.43 6.1 6.13 6.37 6.85 6.73
6.58 6.73 7.22 7.29 6.69 6.77 6.83 6.58 6.58 6.87 7.09 7.51 7.75 8.01
8.19 8.3 8.35 8.76 9.12 9.36 9.85 9.84 9.81 9.53 9.24 8.99 9.02 8.84
8.55 8.45 8.23 8.24 8.28 8.26 8.18 8.29 8.15 8.13 8.2 8.11 7.81 7.31
6.91 6.25 6.12 5.91 5.78 5.9 5.82 5.66 5.45 5.21 4.81 4.43 4.03 4.06
3.98 3.73 3.82 3.76 3.25 3.3 3.22 3.1 3.09 2.92 3.02 3.03 3.07 2.96 3
3.04 3.06 3.03 3.09 2.99 3.02 2.96 3.05 3.25 3.34 3.56 4.01 4.25 4.26
4.47 4.73 4.76 5.29 5.45 5.53 5.92 5.98 6.05 6.01 6 5.85 5.74 5.8 5.76
5.8 5.6 5.56 5.22 5.31 5.22 5.24 5.27 5.4 5.22 5.3 5.24 5.31 5.29 5.25
5.19 5.39 5.51 5.5 5.56 5.52 5.54 5.54 5.5 5.52 5.5 5.56 5.51 5.49 5.45
5.49 5.56 5.54 5.55 5.51 5.07 4.83 4.68 4.63 4.76 4.81 4.74 4.74 4.76
4.99 5.07 5.22 5.2 5.42 5.3 5.45 5.73 5.85 6.02 6.27 6.53 6.54 6.5 6.52
6.51 6.51 6.4
"""


def _fedfunds() -> pd.DataFrame:
    y = np.array([float(v) for v in _FEDFUNDS.split()])
    assert y.size == 552
    df = pd.DataFrame({"y": y})
    df["Ly"] = df["y"].shift(1)
    return df


def _sim_regression(seed: int = 20261208, T: int = 800) -> tuple:
    """y = 0.3 + 0.5 x1 - 0.2 x2 + u, u_t = e_t + 0.3 e_{t-1}, GARCH(1,1) e."""
    rng = np.random.default_rng(seed)
    n = T + 200
    x1 = rng.standard_normal(n)
    x2 = np.cumsum(rng.standard_normal(n)) * 0.1
    z = rng.standard_normal(n)
    s2 = np.full(n, 1.0)
    e = np.zeros(n)
    for t in range(1, n):
        s2[t] = 0.1 + 0.15 * e[t - 1] ** 2 + 0.75 * s2[t - 1]
        e[t] = np.sqrt(s2[t]) * z[t]
    u = e.copy()
    u[1:] += 0.3 * e[:-1]
    y = 0.3 + 0.5 * x1 - 0.2 * x2 + u
    return y[200:], x1[200:], x2[200:]


def _sim_negative_arch(seed: int = 20261210, T: int = 1500) -> tuple:
    """GARCH(1,2) with a negative first ARCH coefficient, and a GJR(1,1)
    whose variance falls after a positive shock (alpha < 0 < alpha + gamma)."""
    rng = np.random.default_rng(seed)
    n = T + 500
    z1 = rng.standard_normal(n)
    z2 = rng.standard_normal(n)
    s2 = np.ones(n)
    e = np.zeros(n)
    g2 = np.ones(n)
    f = np.zeros(n)
    for t in range(2, n):
        s2[t] = 0.05 - 0.04 * e[t - 1] ** 2 + 0.16 * e[t - 2] ** 2 + 0.83 * s2[t - 1]
        e[t] = np.sqrt(s2[t]) * z1[t]
        neg = f[t - 1] ** 2 if f[t - 1] < 0 else 0.0
        g2[t] = 0.02 - 0.03 * f[t - 1] ** 2 + 0.16 * neg + 0.93 * g2[t - 1]
        f[t] = np.sqrt(g2[t]) * z2[t]
    return e[500:], 0.04 + f[500:]


def _sim_egarch(seed: int = 20261209, T: int = 2000) -> np.ndarray:
    """EGARCH(1,1): ln s2 = -0.002 - 0.15 z + 0.12 (|z| - sqrt(2/pi)) + 0.97 ln s2."""
    rng = np.random.default_rng(seed)
    n = T + 500
    z = rng.standard_normal(n)
    k = np.sqrt(2.0 / np.pi)
    ls = np.zeros(n)
    for t in range(1, n):
        ls[t] = -0.002 - 0.15 * z[t - 1] + 0.12 * (abs(z[t - 1]) - k) + 0.97 * ls[t - 1]
    return 0.05 + np.exp(ls[500:] / 2.0) * z[500:]


def _quiet(**kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return sp.garch(**kw)


# ---------------------------------------------------------------------------
# finance:danielsson D1 -- the GARCH(p,q) recursion is compiled
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("presample", ["stata", "rugarch"])
def test_compiled_recursion_equals_the_interpreted_one(presample):
    rng = np.random.default_rng(3)
    y = rng.standard_normal(300) * 0.02
    theta = np.array([0.001, 2e-5, 0.08, 0.04, 0.6, 0.2])  # GARCH(2,2)
    eps = y - theta[0]
    m, dm0 = float(np.mean(eps * eps)), -2.0 * float(np.mean(eps))
    args = (eps, m, dm0, theta[1], theta[2:4].copy(), theta[4:6].copy(), True)
    r0 = 2 if presample == "rugarch" else 0
    fast = _filter_kernel()(*args, r0, True)
    slow = _filter_loop(*args, r0, True)
    # the same floating-point operations in the same order
    np.testing.assert_allclose(fast[0], slow[0], rtol=1e-14, atol=0)
    np.testing.assert_allclose(fast[1], slow[1], rtol=1e-12, atol=1e-300)


def test_analytic_scores_are_the_derivatives_of_the_likelihood():
    rng = np.random.default_rng(4)
    y = rng.standard_normal(400)
    theta = np.array([0.05, 0.1, 0.12, 0.05, 0.7])  # mu, omega, a1, a2, b1
    _, _, _, scores = _garch_filter(theta, y, 1, 2, True, "stata", True)
    for i in range(theta.size):
        h = 1e-6
        e = np.zeros(theta.size)
        e[i] = h
        up = _garch_filter(theta + e, y, 1, 2, True, "stata")[2]
        dn = _garch_filter(theta - e, y, 1, 2, True, "stata")[2]
        # central difference, error O(h^2) ~ 1e-10 relative
        np.testing.assert_allclose(
            scores[:, i], (up - dn) / (2 * h), rtol=1e-5, atol=1e-8
        )


# ---------------------------------------------------------------------------
# cryer-chan B1, enders B1, hamilton B1 -- constraints='positive_variance'
# ---------------------------------------------------------------------------


def test_negative_arch_coefficient_matches_stata():
    a, _ = _sim_negative_arch()
    # Stata 18: arch a, noconstant arch(1/2) garch(1) vce(oim)
    stata_ll = -2090.26083781558327
    stata_b = [
        0.046258812903423846,
        -0.057915323095824783,
        0.165859891340326304,
        0.848193952428942355,
    ]
    stata_se = [
        0.012466517768327518,
        0.016131048355171141,
        0.02234357858837448,
        0.023694159140293262,
    ]
    g = _quiet(y=a, p=1, q=2, mean=False, constraints="positive_variance")
    assert g.constraints == "positive_variance"
    # Stata stops short of the maximum: ours is at least as high, by <1e-5
    assert stata_ll - 1e-9 <= g.log_likelihood <= stata_ll + 1e-5
    # Stata's stopping point: estimates within 5e-4, SEs within 2e-3
    np.testing.assert_allclose(g.params.to_numpy(), stata_b, rtol=5e-4)
    np.testing.assert_allclose(g.std_errors.to_numpy(), stata_se, rtol=2e-3)
    # the default restriction (alpha >= 0) cannot fit better
    with pytest.warns(RuntimeWarning, match="boundary"):
        restricted = sp.garch(a, p=1, q=2, mean=False)
    assert restricted.log_likelihood < g.log_likelihood - 1.0
    assert restricted.params["alpha[1]"] == pytest.approx(0.0, abs=1e-8)


def test_gjr_with_negative_alpha_matches_stata_tarch():
    _, b = _sim_negative_arch()
    # Stata 18: arch b, arch(1) tarch(1) garch(1) vce(oim); our alpha is
    # arch + tarch and gamma is -tarch
    stata_ll = -1906.55235371399613
    arch, tarch = 0.13743395999752564, -0.170593635626484108
    stata_b = [
        0.042233211920085653,
        0.016808757960193037,
        arch + tarch,
        -tarch,
        0.933255850979328505,
    ]
    stata_se = {
        "mu": 0.020487211551969437,
        "omega": 0.00366036375641495,
        "gamma[1]": 0.021294573171621742,
        "beta[1]": 0.012095533196198997,
    }
    g = _quiet(y=b, model="gjr", constraints="positive_variance")
    assert g.params["alpha[1]"] < 0
    assert stata_ll - 1e-9 <= g.log_likelihood <= stata_ll + 1e-5
    np.testing.assert_allclose(g.params.to_numpy(), stata_b, rtol=5e-4)
    for name, se in stata_se.items():
        assert g.std_errors[name] == pytest.approx(se, rel=2e-3)


def test_fedfunds_ar1_arch2_reaches_stata_unconstrained_maximum():
    y = _fedfunds()["y"].to_numpy()
    with pytest.warns(RuntimeWarning, match="persistence"):
        g = sp.garch(y, p=0, q=2, ar=1, constraints="positive_variance")
    # Stata 18: arch y, ar(1) arch(1/2) vce(oim) from(b1, copy), started at
    # our estimate, converges there (conv 1). Without from() Stata stops at
    # a local maximum, ll -206.51246711015165.
    assert g.log_likelihood == pytest.approx(-202.421857525939004, abs=1e-8)
    stata_b = [
        4.5259059240138626,
        0.949918888352601076,
        0.026119261806874801,
        1.04036238070702103,
        0.316206036527267143,
    ]
    stata_se = [
        0.239760366502189959,
        0.003584003859043993,
        0.00353910715770852,
        0.136448515898093786,
        0.075639113649615397,
    ]
    # both at the same maximum; the gap is Stata's convergence (1e-6) and
    # its numerical Hessian (up to 1e-4)
    np.testing.assert_allclose(g.params.to_numpy(), stata_b, rtol=2e-6)
    np.testing.assert_allclose(g.std_errors.to_numpy(), stata_se, rtol=1e-4)
    assert g.persistence > 1.0
    assert g.diagnostics["stationary"] is False
    # the variance forecast grows without bound but stays positive
    assert np.all(np.diff(g.forecast(50)) > 0)


def test_forecast_refuses_a_negative_variance():
    a, _ = _sim_negative_arch()
    g = _quiet(y=a, p=1, q=2, mean=False, constraints="positive_variance")
    g.alpha = np.array([-50.0, 0.1])  # a variance equation that turns negative
    with pytest.raises(MethodIncompatibility, match="not positive"):
        g.forecast(3)


def test_unconstrained_fit_on_the_edge_of_positivity_has_no_standard_errors():
    # white noise: without restrictions the likelihood climbs towards an
    # explosive variance equation until a variance would turn negative
    rng = np.random.default_rng(1)
    x = rng.standard_normal(500)
    y = 0.2 + 0.5 * x + rng.standard_normal(500)
    with pytest.warns(RuntimeWarning, match="not an interior maximum"):
        g = sp.garch(y, p=1, q=2, constraints="positive_variance")
    assert g.diagnostics["interior"] is False
    assert g.std_errors.isna().all()
    assert g.vcov is None
    # relaxing the restrictions cannot lower the maximum
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        restricted = sp.garch(y, p=1, q=2)
    assert g.log_likelihood >= restricted.log_likelihood


def test_constraints_rejects_unknown_values():
    y = np.random.default_rng(0).standard_normal(200)
    with pytest.raises(MethodIncompatibility, match="constraints"):
        sp.garch(y, constraints="none")


# ---------------------------------------------------------------------------
# cryer-chan C6, enders C2, hamilton C1, bauwens C1 -- exog=
# ---------------------------------------------------------------------------


def test_regression_on_the_lagged_rate_matches_stata():
    df = _fedfunds()
    with pytest.warns(RuntimeWarning, match="persistence"):
        g = sp.garch(
            "y", data=df, exog=["Ly"], p=0, q=2, constraints="positive_variance"
        )
    assert g.n == 551  # the first row, where L.y is missing, is dropped
    assert list(g.params.index) == ["mu", "Ly", "omega", "alpha[1]", "alpha[2]"]
    # Stata 18: arch y L.y, arch(1/2) vce(oim) from(b0, copy), converged at
    # our estimate; without from() it stops at ll -192.26045741991561
    assert g.log_likelihood == pytest.approx(-188.116199469338625, abs=1e-8)
    stata_b = [
        0.251341244952301368,
        0.948706589823161584,
        0.027440091598913082,
        0.951506723257444675,
        0.294580308545429548,
    ]
    stata_se = [
        0.022928321120852722,
        0.003614320350263659,
        0.003666765243076554,
        0.126119748471332782,
        0.068208874720057239,
    ]
    # same maximum; Stata's convergence (1e-6), its numerical Hessian (1e-4)
    np.testing.assert_allclose(g.params.to_numpy(), stata_b, rtol=2e-6)
    np.testing.assert_allclose(g.std_errors.to_numpy(), stata_se, rtol=1e-4)


@pytest.fixture(scope="module")
def regression_data() -> pd.DataFrame:
    y, x1, x2 = _sim_regression()
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


def test_regressors_with_ma_disturbance_match_stata(regression_data):
    # Stata 18: arch y x1 x2, ma(1) arch(1) garch(1) vce(oim)
    stata_ll = -1048.87988879049203
    stata_b = [
        0.610812194620957927,
        0.535819651362400951,
        -0.309470575332544684,
        0.286096281316520706,
        0.098756815232179995,
        0.120816257619663928,
        0.765148071863635759,
    ]
    stata_se = [
        0.13582030018376684,
        0.02826014666187146,
        0.047991465804487633,
        0.039656894120269487,
        0.036161631521526356,
        0.031110566607548257,
        0.060376317307106943,
    ]
    g = sp.garch("y", data=regression_data, exog=["x1", "x2"], ma=1)
    assert list(g.params.index) == [
        "mu",
        "x1",
        "x2",
        "ma[1]",
        "omega",
        "alpha[1]",
        "beta[1]",
    ]
    assert stata_ll - 1e-9 <= g.log_likelihood <= stata_ll + 1e-5
    np.testing.assert_allclose(g.params.to_numpy(), stata_b, rtol=5e-4)
    np.testing.assert_allclose(g.std_errors.to_numpy(), stata_se, rtol=2e-3)


def test_regressors_without_constant_match_stata(regression_data):
    # Stata 18: arch y x1 x2, noconstant arch(1/3) vce(oim) (the form of
    # Bauwens' arch dy L.lev L.dy, noconstant arch(1/3))
    stata_ll = -1089.89038798483512
    stata_b = [
        0.54415031197880448,
        -0.106519385933400823,
        0.59333558494430716,
        0.202940905673841904,
        0.04557518833561866,
        0.133702877596243747,
    ]
    stata_se = [
        0.03113673377511162,
        0.01200876634384121,
        0.057960166825145688,
        0.05543150634674647,
        0.044898639186662398,
        0.045973049215075563,
    ]
    X = regression_data[["x1", "x2"]]
    g = sp.garch(regression_data["y"], exog=X, mean=False, p=0, q=3)
    assert stata_ll - 1e-9 <= g.log_likelihood <= stata_ll + 1e-5
    np.testing.assert_allclose(g.params.to_numpy(), stata_b, rtol=5e-4)
    np.testing.assert_allclose(g.std_errors.to_numpy(), stata_se, rtol=2e-3)


def test_regressors_opg_match_stata(regression_data):
    # Stata 18: arch y x1 x2, arch(1) garch(1) vce(opg)
    stata_ll = -1073.37739939986477
    stata_b = [
        0.630650238368383964,
        0.540237010772721571,
        -0.315680153929557616,
        0.12622361350263886,
        0.151099323830895943,
        0.714331659683289044,
    ]
    stata_se = [
        0.107986012051281013,
        0.029112452286313126,
        0.037538745414616811,
        0.051178415715153691,
        0.03791849983503446,
        0.081188561933678627,
    ]
    g = sp.garch(
        regression_data["y"].to_numpy(),
        exog=regression_data[["x1", "x2"]].to_numpy(),
        vce="opg",
    )
    assert g.exog_names == ("x1", "x2")  # plain arrays get x1, x2, ...
    assert stata_ll - 1e-9 <= g.log_likelihood <= stata_ll + 1e-5
    np.testing.assert_allclose(g.params.to_numpy(), stata_b, rtol=5e-4)
    np.testing.assert_allclose(g.std_errors.to_numpy(), stata_se, rtol=2e-3)


def test_forecast_mean_adds_the_regressors(regression_data):
    g = sp.garch("y", data=regression_data, exog=["x1", "x2"], ma=1)
    b = g.params
    X_f = np.array([[1.0, -2.0], [0.5, 0.25]])
    f = g.forecast_mean(2, exog=X_f)
    # an MA(1) disturbance is forecast at zero beyond one step
    assert f[1] == pytest.approx(b["mu"] + 0.5 * b["x1"] + 0.25 * b["x2"], rel=1e-14)
    # one step ahead: the MA term carries the last innovation
    one = b["mu"] + b["x1"] - 2.0 * b["x2"] + b["ma[1]"] * g.residuals[-1]
    assert f[0] == pytest.approx(one, rel=1e-12)
    with pytest.raises(MethodIncompatibility, match="future values"):
        g.forecast_mean(2)
    with pytest.raises(MethodIncompatibility, match="exog must be"):
        g.forecast_mean(2, exog=np.ones((3, 2)))


def test_exog_edge_cases(regression_data):
    y = regression_data["y"].to_numpy()
    with pytest.raises(MethodIncompatibility, match="pass data="):
        sp.garch(y, exog=["x1"])
    with pytest.raises(MethodIncompatibility, match="one row per"):
        sp.garch(y, exog=np.ones((10, 1)))
    with pytest.raises(MethodIncompatibility, match="collinear"):
        sp.garch(y, exog=np.column_stack([y * 0 + 1.0]))
    x = regression_data["x1"].to_numpy()
    with pytest.raises(MethodIncompatibility, match="collinear"):
        sp.garch(y, exog=np.column_stack([x, 2.0 * x]))
    gap = regression_data.copy()
    gap.loc[100, "x1"] = np.nan
    with pytest.raises(MethodIncompatibility, match="inside the sample"):
        sp.garch("y", data=gap, exog="x1")
    clash = regression_data.rename(columns={"x1": "omega"})
    with pytest.raises(MethodIncompatibility, match="clash"):
        sp.garch("y", data=clash, exog=["omega"])
    plain = sp.garch(y)
    with pytest.raises(MethodIncompatibility, match="no regressors"):
        plain.forecast_mean(1, exog=[[1.0]])


# ---------------------------------------------------------------------------
# tsay-chen A1 (declined) -- EGARCH OIM standard errors
# ---------------------------------------------------------------------------


def test_egarch_oim_standard_errors_match_stata_on_continuous_data():
    y = _sim_egarch()
    # Stata 18: arch y, earch(1) egarch(1) vce(oim); ll -2868.20423055326228
    stata_b = [
        0.039975709862622846,
        0.000965514998640772,
        -0.155399857805123914,
        0.155557265342821827,
        0.964118053720879997,
    ]
    stata_se = [
        0.020171303637641674,
        0.004550617179861705,
        0.015657267965694558,
        0.023324425381024146,
        0.006236348767737068,
    ]
    g = sp.garch(y, model="egarch")
    assert g.log_likelihood == pytest.approx(-2868.20423055326228, abs=1e-6)
    np.testing.assert_allclose(g.params.to_numpy(), stata_b, rtol=1e-4, atol=1e-7)
    # the second difference with the current (relative) steps: 1e-5 of
    # Stata's numerical Hessian; an absolute step of 1e-3 would be 5% off
    np.testing.assert_allclose(g.std_errors.to_numpy(), stata_se, rtol=1e-4)
