"""Reference parity for the 2026-12-08 risk / nonparametric book items.

* ``sp.rolling_var`` and ``sp.var_backtest`` against R 4.x running
  Danielsson's *Financial Risk Forecasting* Listings 8.5 / 8.15 (EWMA,
  moving-window normal, historical simulation with the ES of the
  ``ceiling(WE p)`` smallest returns) and rugarch ``VaRTest`` (Kupiec and
  Christoffersen LR statistics) on the series ``_bt_returns()``, written to
  CSV for R.
* ``sp.kdensity(bw_method='lscv' | 'lcv')`` and ``sp.lpoly(bandwidth='cv' |
  'aicc')`` against R np 0.60 ``npudensbw`` / ``npregbw`` (``nmulti=20``)
  on ``_dens_x()`` / ``_reg_xy()``. np's ``"epanechnikov"`` kernel is the
  unit-variance one, ``kernel='epan'`` here. np stops its optimiser early,
  so the criterion is compared at np's bandwidth (where the two agree to
  rounding) and our minimum must be at least as low.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.nonparametric._bw_cv import density_cv_objective, lpoly_cv_objective
from statspai.nonparametric.kdensity import _kernel_fn as kd_kernel
from statspai.nonparametric.lpoly import _kernel_fn as lp_kernel


def _bt_returns() -> np.ndarray:
    rs = np.random.RandomState(20261208)
    x = np.round(0.01 * rs.standard_t(4, size=800), 6)
    x[400:600] *= 2.5
    return np.round(x, 6)


def _dens_x() -> np.ndarray:
    return np.round(np.random.RandomState(20261208).normal(size=120), 4)


def _reg_xy():
    rs = np.random.RandomState(20261209)
    x = np.round(rs.uniform(0, 10, size=100), 4)
    y = np.round(np.sin(x) + rs.normal(0, 0.4, size=100), 4)
    return x, y


X = _bt_returns()

# R (WE = 250, p = 0.05, lambda = 0.94, s11 = var(x) then the book's loops):
#   VaR[t,1] = sqrt(s11)*qnorm(p); ES[t,1] = -sqrt(s11)*dnorm(qnorm(p))/p
#   VaR[t,2] = sd(window)*qnorm(p); ES[t,2] = -sd(window)*dnorm(qnorm(p))/p
#   ys = sort(window); VaR[t,3] = ys[ceiling(WE*p)]; ES[t,3] = mean(ys[1:l1])
#   r = rugarch::VaRTest(p, a, VaR[(WE+1):n, i]); q = a < v; mean(a[q]/ES[q])
R_BT = {
    "ewma": dict(
        kw=dict(method="ewma", init="full"),
        n_viol=29,
        uc=(0.084680215014730442, 0.77105235105962366),
        cc=(0.23154049386420825, 0.89067983621623326),
        nes=1.3823175211447345,
        var_ends=(-0.020676305224447196, -0.02242841472545655),
        es_ends=(-0.025928920907962495, -0.028126136908626163),
        sums=(-21.083065301756204, -26.439014455072311),
    ),
    "normal": dict(
        kw=dict(method="normal", zero_mean=True),
        n_viol=28,
        uc=(0.009514929744285654, 0.92229399573383541),
        cc=(0.23842517304665586, 0.88761908484814345),
        nes=1.6056168784137133,
        var_ends=(-0.022006379858016595, -0.036284483904441465),
        es_ends=(-0.027596888158452248, -0.045502206662730998),
        sums=(-22.325259492364061, -27.99677608467508),
    ),
    "historical": dict(
        kw=dict(method="historical", type=1, es_rule="order"),
        n_viol=32,
        uc=(0.73806120379646034, 0.3902826523407581),
        cc=(5.0253338748521337, 0.081051790687775016),
        nes=1.2033036512455266,
        var_ends=(-0.020995, -0.032941),
        es_ends=(-0.028375615384615385, -0.054738615384615386),
        sums=(-22.224327999999979, -37.189894923076672),
    ),
}


@pytest.mark.parametrize("name", list(R_BT))
def test_rolling_var_and_backtest_match_r(name):
    ref = R_BT[name]
    fc = sp.rolling_var(X, window=250, alpha=0.05, **ref["kw"]).forecasts
    assert len(fc) == 550
    # forecasts: closed-form arithmetic on the same doubles, rounding only
    np.testing.assert_allclose(
        [fc["var"].iloc[0], fc["var"].iloc[-1]], ref["var_ends"], rtol=1e-12
    )
    np.testing.assert_allclose(
        [fc["es"].iloc[0], fc["es"].iloc[-1]], ref["es_ends"], rtol=1e-12
    )
    np.testing.assert_allclose(
        [fc["var"].sum(), fc["es"].sum()], ref["sums"], rtol=1e-12
    )
    bt = sp.var_backtest(fc["return"], fc["var"], alpha=0.05, es=fc["es"])
    assert bt.n_violations == ref["n_viol"]
    # LR statistics: logs of the same counts; 1e-9 covers log vs log-ratio
    np.testing.assert_allclose([bt.lr_uc, bt.p_uc], ref["uc"], rtol=1e-9)
    np.testing.assert_allclose([bt.lr_cc, bt.p_cc], ref["cc"], rtol=1e-9)
    np.testing.assert_allclose(bt.nes, ref["nes"], rtol=1e-12)


def test_var_backtest_constant_var_matches_rugarch():
    # R: rugarch::VaRTest(0.01, x, rep(-0.03, n)) -> 46 exceedances,
    #    uc.LRstat 86.779498742295431, cc.LRstat 92.61503609345516
    bt = sp.var_backtest(X, -0.03, alpha=0.01)
    assert bt.n_violations == 46
    np.testing.assert_allclose(bt.lr_uc, 86.779498742295431, rtol=1e-10)
    np.testing.assert_allclose(bt.lr_cc, 92.61503609345516, rtol=1e-10)


# ---------------------------------------------------------------------------
# cross-validated bandwidths vs R np
# ---------------------------------------------------------------------------

# R: npudensbw(dat=x, bwmethod=m, ckertype=k, nmulti=20) -> b$bw, b$fval
# (np reports fval = -LSCV for cv.ls and the LOO log likelihood for cv.ml)
NP_DENS = [
    ("gaussian", "lscv", 0.2983002345994506, -0.29425429018801819),
    ("gaussian", "lcv", 0.4301335269025614, 165.89897629746119),
    ("epan", "lscv", 0.21165396573227763, -0.29471834552153514),
    ("epan", "lcv", 0.51439182498985503, 166.11032955296579),
]


@pytest.mark.parametrize("kernel,method,np_bw,np_crit", NP_DENS)
def test_kdensity_cv_bandwidth_matches_np(kernel, method, np_bw, np_crit):
    x = _dens_x()
    crit_np = density_cv_objective(x, np_bw, kernel, method, kd_kernel)
    # same criterion at np's bandwidth (np sums in another order; 1e-9)
    np.testing.assert_allclose(crit_np, np_crit, rtol=1e-9)
    res = sp.kdensity(pd.DataFrame({"x": x}), x="x", kernel=kernel, bw_method=method)
    ours = density_cv_objective(x, res.bandwidth, kernel, method, kd_kernel)
    assert ours <= crit_np + 1e-12
    # the criteria are flat at the optimum: np's optimiser stops ~1e-7 away
    np.testing.assert_allclose(res.bandwidth, np_bw, rtol=1e-5)


# R: npregbw(xdat=x, ydat=y, ckertype=k, regtype=rt, bwmethod=m, nmulti=20)
NP_REG = [
    ("gaussian", 0, "cv", 0.24963973210509682, 0.18921269208381783),
    ("gaussian", 1, "aicc", 0.4541839882074421, -0.69139320938974769),
    ("gaussian", 1, "cv", 0.45448480433899241, 0.17884237449951537),
    ("epan", 1, "cv", 0.5286962282728821, 0.17859344122376947),
]


@pytest.mark.parametrize("kernel,degree,method,np_bw,np_crit", NP_REG)
def test_lpoly_cv_bandwidth_matches_np(kernel, degree, method, np_bw, np_crit):
    x, y = _reg_xy()
    crit_np = lpoly_cv_objective(x, y, np_bw, degree, kernel, method, lp_kernel)
    np.testing.assert_allclose(crit_np, np_crit, rtol=1e-9)
    res = sp.lpoly(
        pd.DataFrame({"x": x, "y": y}),
        y="y",
        x="x",
        degree=degree,
        kernel=kernel,
        bandwidth=method,
    )
    ours = lpoly_cv_objective(x, y, res.bandwidth, degree, kernel, method, lp_kernel)
    assert ours <= crit_np + 1e-12
    # flat optimum; np's optimiser stops 1e-6 away, and Newton steps from its
    # value give ours (test_reference_stopping_points.py)
    np.testing.assert_allclose(res.bandwidth, np_bw, rtol=2e-6)
