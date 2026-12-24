"""``sp.mgarch``, ``sp.mgarch_diag`` and ``sp.common_volatility`` against the R
packages rmgarch 1.4.3, MTS 1.2.1 and mgarchBEKK 0.0.5.

Fixture ``mgarch_R.csv`` (``_generate_mgarch_R.R``) on the simulated
``mgarch_data.csv``. The R optimisers stop early, so a fit is compared in two
ways: everything at R's own estimates (the recursions, 1e-12), and the
estimates, which Newton steps on the common likelihood carry from R's to ours.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.timeseries import _mgarch_fit
from statspai.timeseries import _mgarch_twostep as two
from statspai.timeseries import _smooth_derivs as sd
from statspai.timeseries._mgarch_angles import AngleCopula
from statspai.timeseries._mgarch_factor import Ewma, sym_roots
from statspai.timeseries._mgarch_models import dcc_path

from ._exact_derivs import newton_steps

FIX = Path(__file__).parent / "_fixtures"
DATA = pd.read_csv(FIX / "mgarch_data.csv")
REF = pd.read_csv(FIX / "mgarch_R.csv", skipinitialspace=True)
Y3 = ["r1", "r2", "r3"]
Y = DATA[Y3].to_numpy()
E = Y - Y.mean(axis=0)
DATES = np.array([1, 2, 3, 50, 400, 799, 800]) - 1
LO_I = np.array([0, 1, 2, 1, 2, 2])
LO_J = np.array([0, 0, 0, 1, 1, 2])


def ref(case, kind):
    return REF[(REF.case == case) & (REF.kind == kind)]["value"].to_numpy(float)


def low(H):
    """Lower triangles, column by column, date after date."""
    return np.asarray(H)[:, LO_I, LO_J].ravel()


def margins(dist="normal", per=4):
    none = np.empty((800, 0))
    b = ref("rm_dcc" if dist == "normal" else "rm_copula_ML", "b")
    ms = []
    for i, s in enumerate(Y3):
        m = two.Marginal(
            Y[:, i], s, none, [], True, 1, 1, "rugarch", "stationary", dist=dist
        )
        m.theta = b[per * i : per * (i + 1)]
        ms.append(m)
    return ms, b[3 * per :]


# -- rmgarch: DCC ---------------------------------------------------------
def test_dcc_path_and_likelihood_at_rmgarchs_estimates():
    ms, ab = margins()
    z = two.first_step_state(ms, [m.theta for m in ms], copula=False)
    step = two.CorrelationStep(z, "dcc", "normal", "rugarch", 4)
    S2 = np.column_stack([m.filter(m.theta)[0] for m in ms])
    R, _ = step.path(ab, z, two.sample_cov(z))
    H = R * np.sqrt(S2)[:, :, None] * np.sqrt(S2)[:, None, :]
    assert np.abs(low(H[DATES]) - ref("rm_dcc", "H")).max() < 1e-12
    ll = step.terms(ab).sum() - 0.5 * np.log(S2).sum()
    assert ll == pytest.approx(ref("rm_dcc", "ll")[0], abs=1e-9)


@pytest.fixture(scope="module")
def dcc():
    return sp.mgarch(
        DATA, y=Y3, model="dcc", estimation="two_step", presample="rugarch"
    )


def test_dcc_two_step_estimates(dcc):
    """rugarch and rmgarch stop within 3% of a standard error of the maximum.
    Newton steps on each step's likelihood, which is theirs to 1e-9 at their
    estimates (previous test), carry their numbers to ours."""
    b, se = ref("rm_dcc", "b"), dcc.std_errors.to_numpy()
    ours = dcc.params.to_numpy()
    assert 1e-3 < (np.abs(ours - b) / se).max() < 0.03
    assert 0.0 <= dcc.log_likelihood - ref("rm_dcc", "ll")[0] < 1e-3
    ms, ab = margins()
    first = [
        newton_steps(lambda th, m=m: m.filter(th)[2], m.theta, m.scale, 4) for m in ms
    ]
    z = two.first_step_state(ms, first, copula=False)
    step = two.CorrelationStep(z, "dcc", "normal", "rugarch", 4)
    second = newton_steps(step.terms, ab, step.scale, 5)
    moved = np.concatenate([*first, second])
    assert (np.abs(ours - moved) / se).max() < 1e-7


def test_dcc_forecast_rule_at_rmgarchs_estimates():
    ms, ab = margins()
    for m in ms:
        m.fit.coef = m.theta
    z = two.first_step_state(ms, [m.theta for m in ms], copula=False)
    tau = two.sample_cov(z)
    _, Q = dcc_path(z, tau, ab[0], ab[1], "rugarch")
    from statspai.timeseries._mgarch_build import GarchVariances
    from statspai.timeseries._mgarch_forecast import CorrelationForecast

    th = np.array([m.theta for m in ms])
    s2, e = (np.column_stack([m.filter(m.theta)[j] for m in ms]) for j in (0, 1))
    var = GarchVariances(th[:, 1], th[:, 2][None], th[:, 3][None], e, s2)
    fc = CorrelationForecast(var, two.cov2cor(Q), two.cov2cor(tau), ab.sum())
    H = fc.covariance(5)[[0, 1, 4]]
    assert np.abs(low(H) - ref("rm_dcc", "fc")).max() < 1e-10


def _rmgarchs_sandwich():
    """The pieces of the two-step covariance at rmgarch's estimates: ``J`` the
    derivative of the stacked scores, ``S`` their crossproduct."""
    ms, ab = margins()
    v = np.concatenate([*[m.theta for m in ms], ab])
    scale = np.concatenate([*[m.scale for m in ms], np.ones(2)])

    def second(v):
        z = two.first_step_state(ms, [v[4 * k : 4 * k + 4] for k in range(3)], False)
        return two.CorrelationStep(z, "dcc", "normal", "rugarch", 4).terms(v[12:])

    J, G = np.zeros((14, 14)), np.empty((800, 14))
    for k, m in enumerate(ms):
        s = slice(4 * k, 4 * k + 4)

        def raw(th, m=m):
            return -m.filter(th)[2].sum()

        J[s, s] = sd.information(raw, m.theta, m.scale)
        G[:, s] = sd.scores(raw, lambda th, m=m: m.filter(th)[2], m.theta, m.scale)

    def joint(v):  # plus the first step, so that the curvatures are positive
        first = sum(m.filter(v[4 * k : 4 * k + 4])[2] for k, m in enumerate(ms))
        return second(v) + first

    def raw_joint(v):
        return -joint(v).sum()

    J[12:] = sd.information(raw_joint, v, scale)[12:]
    G[:, 12:] = sd.scores(raw_joint, joint, v, scale)[:, 12:]
    return J, G.T @ G


def test_dcc_standard_errors_of_rmgarch_miss_a_transpose(dcc):
    """The covariance of a two-step estimator is J^-1 S J^-T with J block
    lower triangular. rmgarch returns T / (T - 1) J^-1 S J^-1: without the
    transpose the first-step block picks up a cross term and the matrix is not
    symmetric. Its standard errors (up to 9% away from ours) are reproduced
    that way; ours are J^-1 S J^-T, checked against brute force in
    tests/test_mgarch.py."""
    J, S = _rmgarchs_sandwich()
    # rmgarch stacks scores of the negative first-step and of the positive
    # second-step log likelihood
    sign = np.r_[np.ones(12), -np.ones(2)]
    Ji = np.linalg.inv(J * sign[:, None])
    V = Ji @ (S * np.outer(sign, sign)) @ Ji * 800 / 799
    se = ref("rm_dcc", "se")
    assert np.sqrt(np.diag(V)) == pytest.approx(se, rel=2e-4)
    right = np.sqrt(np.diag(Ji @ (S * np.outer(sign, sign)) @ Ji.T))
    assert 0.04 < np.abs(right / se - 1).max() < 0.10
    # ours, at a point up to 3% of a standard error away. For a and b ours also
    # count the sampling error of the correlation target, which rmgarch leaves
    # out (4% of the standard error of a)
    se = dcc.std_errors.to_numpy()
    assert se[:12] == pytest.approx(right[:12], rel=2e-3)
    assert se[12:] == pytest.approx(right[12:], rel=0.05)


# -- rmgarch: copula ------------------------------------------------------
def test_copula_path_at_rmgarchs_estimates():
    ms, b2 = margins("t", per=5)
    U = two.first_step_state(ms, [m.theta for m in ms], copula=True)
    step = two.CopulaStep(U, "t")
    x = step.data(b2, U)
    S2 = np.column_stack([m.filter(m.theta)[0] for m in ms])
    R, _ = step.path(b2, x, two.sample_cov(x))
    H = R * np.sqrt(S2)[:, :, None] * np.sqrt(S2)[:, None, :]
    # the t quantile of SciPy < 1.16 is an ulp or two off (stdtrit): 4e-12
    assert np.abs(low(two.sample_cov(x)[None]) - ref("rm_copula_ML", "Qbar")).max() < (
        1e-11
    )
    assert np.abs(low(H[DATES]) - ref("rm_copula_ML", "H")).max() < 1e-11
    ll = step.terms(b2).sum() + sum(m.filter(m.theta)[2].sum() for m in ms)
    assert ll == pytest.approx(ref("rm_copula_ML", "ll")[0], abs=1e-9)


def test_copula_maximum_is_not_below_rmgarchs():
    res = sp.mgarch(DATA, y=Y3, model="copula", dist="t", presample="rugarch")
    assert 0.0 < res.log_likelihood - ref("rm_copula_ML", "ll")[0] < 0.5


# -- rmgarch: GO-GARCH ----------------------------------------------------
def test_gogarch_with_rmgarchs_rotation():
    A = ref("rm_gogarch", "A").reshape(3, 3, order="F")
    S = E.T @ E / len(E)
    U = sym_roots(S)[1] @ A
    res = sp.mgarch(
        DATA, y=Y3, model="gogarch", rotation=U, presample="rugarch"
    )  # fmt: skip
    assert res.log_likelihood == pytest.approx(ref("rm_gogarch", "ll")[0], abs=1e-6)
    # rugarch stops 1e-5 of the coefficients away from the maximum of the
    # factors' likelihoods; Newton steps lead from its numbers to ours
    b = ref("rm_gogarch", "b").reshape(3, 3)
    assert res.params.to_numpy() == pytest.approx(b.ravel(), rel=5e-5)
    fac = res.extra["factors"].to_numpy()
    none = np.empty((800, 0))
    ms, moved = [], []
    for i, row in enumerate(b):
        m = two.Marginal(
            fac[:, i], "f", none, [], False, 1, 1, "rugarch", "stationary"
        )  # fmt: skip
        ms.append(m)
        moved.append(newton_steps(lambda th, m=m: m.filter(th)[2], row, m.scale, 2))
    assert res.params.to_numpy() == pytest.approx(np.ravel(moved), rel=1e-7)
    # and at rmgarch's numbers the covariances and the forecasts are its own,
    # once the factors carry the mean of a few 1e-7 that rmgarch leaves in them
    fac = fac + ref("rm_gogarch", "factor_mean")
    for i, m in enumerate(ms):
        m.y = np.ascontiguousarray(fac[:, i])
    S2 = np.column_stack([m.filter(row)[0] for m, row in zip(ms, b)])
    X = np.asarray(res.extra["loadings"])
    H = np.einsum("ik,tk,jk->tij", X, S2[DATES], X)
    assert low(H) == pytest.approx(ref("rm_gogarch", "H"), rel=1e-10)
    s2 = [b[:, 0] + b[:, 1] * fac[-1] ** 2 + b[:, 2] * S2[-1]]
    for _ in range(4):
        s2.append(b[:, 0] + (b[:, 1] + b[:, 2]) * s2[-1])
    fc = np.einsum("ik,tk,jk->tij", X, np.array(s2)[[0, 1, 4]], X)
    assert low(fc) == pytest.approx(ref("rm_gogarch", "fc"), rel=1e-10)


# -- MTS ------------------------------------------------------------------
def test_ewma():
    est = sp.mgarch(DATA, y=Y3, model="ewma")
    lam = ref("mts_ewma", "lambda")[0]
    assert est.params["lam"] == pytest.approx(lam, abs=1e-6)
    path = Ewma(E, "normal").path(lam)[:-1]
    assert np.abs(low(path[DATES]) - ref("mts_ewma", "H")).max() < 1e-13
    fixed = sp.mgarch(DATA, y=Y3, model="ewma", lam=0.96)
    assert np.abs(low(fixed.covariances[DATES]) - ref("mts_ewma96", "H")).max() < 1e-13


def test_cholesky_volatility():
    res = sp.mgarch(DATA, y=Y3, model="cholesky")
    rows = [0, 1, 49, len(res.residuals) - 1]
    assert res.n_obs == int(ref("mts_chol", "nrow")[0]) == 764
    b = res.extra["components"].to_numpy()[rows]
    assert np.abs(b.T.ravel() - ref("mts_chol", "bt")).max() < 1e-13
    # fGarch's estimates are a few 1e-6 from the maximum: one Newton step on
    # its likelihood leads to ours, and at its numbers the covariances are its
    x, theirs = res.extra["components"].to_numpy(), ref("mts_chol", "b").reshape(3, 3)
    vol = np.empty_like(x)
    for i, row in enumerate(theirs):
        m = two.Marginal(
            x[:, i], "x", np.empty((764, 0)), [], False, 1, 1, "stata", "stationary"
        )
        ours = res.params.to_numpy()[3 * i : 3 * i + 3]
        assert ours == pytest.approx(row, rel=5e-5)
        moved = newton_steps(lambda th, m=m: m.filter(th)[2], row, m.scale)
        assert ours == pytest.approx(moved, rel=1e-8)
        vol[:, i] = m.filter(row)[0]
    assert vol[rows].T.ravel() == pytest.approx(ref("mts_chol", "vol"), rel=1e-8)
    H = res.covariances[rows]
    assert low(H) == pytest.approx(ref("mts_chol", "H"), rel=1e-5)


@pytest.fixture(scope="module")
def std_resid():
    fits = [sp.garch(E[:, i], mean=False) for i in range(3)]
    b = ref("mts_pre", "b").reshape(3, 3)
    for i, (f, row) in enumerate(zip(fits, b)):
        assert f.coef == pytest.approx(row, rel=3e-6)  # fGarch stops early
        m = two.Marginal(
            E[:, i], "e", np.empty((800, 0)), [], False, 1, 1, "stata", "stationary"
        )
        moved = newton_steps(lambda th, m=m: m.filter(th)[2], row, m.scale)
        assert f.coef == pytest.approx(moved, rel=1e-8)
    return np.column_stack([f.std_residuals for f in fits])


def test_tse_tsui_correlations_at_mts_estimates(std_resid):
    b = ref("mts_tsetsui", "b")  # (theta1, theta2, nu) = (b, a, nu)
    step = two.CorrelationStep(std_resid, "vcc", "t", "rugarch", 4)
    R, _ = step.path(b[[1, 0, 2]], std_resid, two.sample_cov(std_resid))
    got = R[[9, 399, 799]].reshape(3, -1).ravel()
    # the standardised residuals differ in the seventh digit
    assert np.abs(got - ref("mts_tsetsui", "R")).max() < 1e-7
    # MTS bounds theta2 at .049999, where its search ends: ours is higher
    fit = _mgarch_fit.maximize(step)
    assert fit["loglik"] > step.terms(b[[1, 0, 2]]).sum()


def test_angle_copula(std_resid):
    c = AngleCopula(std_resid, 4)
    b = ref("mts_copula", "b")  # nu, g1 (= b), g2 (= a), angles
    th = np.concatenate([[b[2], b[1], b[0]], b[3:]])
    rows = [9, 399, 799]
    assert np.abs(
        c.angle_path(th)[rows].ravel() - ref("mts_copula", "theta")
    ).max() < 1e-7  # fmt: skip
    R = c.correlations(th)[rows].reshape(3, -1).ravel()
    assert np.abs(R - ref("mts_copula", "R")).max() < 1e-7
    fit = _mgarch_fit.maximize(c)
    assert fit["loglik"] > c.terms(th).sum()


def test_mchdiag():
    H = Ewma(E, "normal").path(0.96)[:-1]
    t = sp.mgarch_diag(E, H, lags=10)
    assert t["statistic"].to_numpy() == pytest.approx(
        ref("mts_diag", "stat"), rel=1e-12
    )
    res = sp.mgarch(DATA, y=Y3, model="ewma", lam=0.96)
    pd.testing.assert_frame_equal(res.diagnostic_tests(lags=10), t)


@pytest.mark.parametrize("case, p, m", [("mts_comvol", 1, 10), ("mts_comvol0", 0, 5)])
def test_comvol(case, p, m):
    res = sp.common_volatility(DATA, y=Y3, lags=m, var_lags=p)
    assert res.eigenvalues.to_numpy() == pytest.approx(ref(case, "values"), rel=1e-12)
    M = ref(case, "M").reshape(3, 3, order="F")
    M = M * np.sign(np.sum(M * res.transform.to_numpy(), axis=0))
    assert res.transform.to_numpy() == pytest.approx(M, abs=1e-12)


# -- mgarchBEKK -----------------------------------------------------------
def test_bekk():
    from statspai.timeseries import _mgarch_core as core

    C, A, B = (ref("bekk", f"par{j}").reshape(2, 2, order="F") for j in (1, 2, 3))
    e = np.ascontiguousarray(E[:, :2])
    # mgarchBEKK sets H_1 to cov(e), divisor n - 1. Ours, like Stata, takes the
    # presample covariances and outer products from the residuals, divisor n
    H = core.kernel(core._bekk_loop)(e, C.T @ C, A[None], B[None], np.cov(e.T), 1)
    got = H[:-1][DATES][:, [0, 1, 1], [0, 0, 1]].ravel()
    assert np.abs(got - ref("bekk", "H")).max() < 1e-13
    S = e.T @ e / len(e)
    H = core.kernel(core._bekk_loop)(e, C.T @ C, A[None], B[None], S, 0)
    res = sp.mgarch(e, model="bekk", mean=False)
    quad, dets = core.kernel(core._quad_terms_loop)(e, H[:-1])[::-1]
    at_r = -0.5 * np.sum(2 * np.log(2 * np.pi) + dets + quad)
    assert res.log_likelihood > at_r
