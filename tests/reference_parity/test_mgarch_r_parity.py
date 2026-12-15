"""``sp.mgarch``, ``sp.mgarch_diag`` and ``sp.common_volatility`` against the R
packages rmgarch 1.4.3, MTS 1.2.1 and mgarchBEKK 0.0.5.

Fixture ``mgarch_R.csv`` (``_generate_mgarch_R.R``) on the simulated
``mgarch_data.csv``. The R optimisers stop early, so a fit is compared in two
ways: the covariance path at R's own estimates (the recursions, 1e-7 or
better), and the maximum reached (ours is never lower).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.timeseries import _mgarch_fit
from statspai.timeseries import _mgarch_twostep as two
from statspai.timeseries._mgarch_angles import AngleCopula
from statspai.timeseries._mgarch_factor import Ewma, sym_roots
from statspai.timeseries._mgarch_models import dcc_path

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
    b = ref("rm_dcc", "b")
    # rugarch / rmgarch stop within 1% of a standard error of the maximum
    assert (np.abs(dcc.params.to_numpy() - b) / dcc.std_errors.to_numpy()).max() < 0.03
    assert 0.0 <= dcc.log_likelihood - ref("rm_dcc", "ll")[0] < 1e-3


def test_dcc_forecasts(dcc):
    H = dcc.forecast(5)[[0, 1, 4]]
    # a is .0853 here and .0849 in rmgarch (likelihoods 5e-4 apart); the rule
    # itself is compared to 1e-10 in the next test
    assert low(H) == pytest.approx(ref("rm_dcc", "fc"), rel=2e-3)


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


def test_dcc_standard_errors_are_those_of_rmgarch_up_to_its_hessian(dcc):
    """rmgarch differentiates with one coarse step and treats the target as a
    function of the first step, so this is a check of size only (10%). The
    formula itself is checked against brute force in tests/test_mgarch.py."""
    ratio = dcc.std_errors.to_numpy() / ref("rm_dcc", "se")
    assert np.abs(ratio - 1).max() < 0.10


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
    # rugarch stops 3e-6 of the coefficients away from the maximum
    assert res.log_likelihood == pytest.approx(ref("rm_gogarch", "ll")[0], abs=1e-6)
    assert res.params.to_numpy() == pytest.approx(ref("rm_gogarch", "b"), rel=5e-5)
    assert low(res.covariances[DATES]) == pytest.approx(
        ref("rm_gogarch", "H"), rel=5e-5
    )
    assert low(res.forecast(5)[[0, 1, 4]]) == pytest.approx(
        ref("rm_gogarch", "fc"), rel=5e-5
    )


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
    # fGarch's estimates are a few 1e-6 from the maximum
    assert low(res.covariances[rows]) == pytest.approx(ref("mts_chol", "H"), rel=2e-5)


@pytest.fixture(scope="module")
def std_resid():
    fits = [sp.garch(E[:, i], mean=False) for i in range(3)]
    b = ref("mts_pre", "b").reshape(3, 3)
    for f, row in zip(fits, b):
        assert f.coef == pytest.approx(row, rel=3e-6)  # fGarch stops early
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
    S = e.T @ e / len(e)
    H = core.kernel(core._bekk_loop)(e, C.T @ C, A[None], B[None], S, 0)
    got = H[:-1][DATES][:, [0, 1, 1], [0, 0, 1]]
    gap = np.abs(got - ref("bekk", "H").reshape(-1, 3)).max(axis=1)
    # mgarchBEKK starts the recursion elsewhere; the start is forgotten
    assert gap[0] < 0.1 and gap[3] < 1e-5 and gap[4:].max() < 1e-14
    res = sp.mgarch(e, model="bekk", mean=False)
    quad, dets = core.kernel(core._quad_terms_loop)(e, H[:-1])[::-1]
    at_r = -0.5 * np.sum(2 * np.log(2 * np.pi) + dets + quad)
    assert res.log_likelihood > at_r
