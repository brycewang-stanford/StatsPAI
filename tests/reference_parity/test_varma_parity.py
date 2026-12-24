"""VARMA tools against R ``MTS`` 1.2.1 and Stata 18 ``sspace`` on the same
bytes (generators ``_generate_mts_varma.R`` and
``_generate_varma_exact_Stata.do`` in ``_fixtures``).

That ours is the maximum its search approaches, and that its forecasts are the
common formulas at its own estimates, is in ``test_w5_causes_parity.py``.

``MTS`` writes the moving average with a minus sign, ``Theta = -M``, and its
optimiser (``nlminb`` with box bounds) stops short of the maximum. The
likelihood functions are therefore compared at the ``MTS`` estimates, where
they must agree to rounding, and ours must not be lower at our estimates.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.timeseries import _varma_core as core

from ._exact_derivs import maximise

F = Path(__file__).parent / "_fixtures"
R = json.loads((F / "mts_varma.json").read_text(encoding="utf-8"))
D = pd.read_csv(F / "mts_varma_data.csv")
SEASONAL = pd.read_csv(F / "mts_varma_seasonal.csv")
Z2, Z3, U = D[["y1", "y2"]], D[["y1", "y2", "y3"]], D[["u1", "u2", "u3"]]


def _gap(a, b):
    return np.abs(np.asarray(a, float) - np.asarray(b, float)).max()


def _loglik_at(fit, theta, data, rows, startup=None):
    reduced = fit._spec.reduced(np.asarray(theta, float))
    a = core.innovations(reduced, data.to_numpy(), rows, startup)[rows:]
    return core.concentrated(a, data.shape[1])[0]


@pytest.mark.parametrize("name, p", [("varma11", 1), ("varma21", 2)])
def test_conditional_likelihood_is_that_of_MTS(name, p):
    ref = R[name]
    fit = sp.varma(Z2, p=p, q=1, startup="recursive")
    theta = np.hstack(
        [np.reshape(ref["Ph0"], (2, 1)), ref["Phi"], -np.array(ref["Theta"])]
    ).ravel()
    assert _loglik_at(fit, theta, Z2, p) == pytest.approx(ref["loglik"], abs=1e-9)
    assert fit.n_obs == ref["n"]
    # the maximum: not below theirs, and close to it
    assert -1e-9 < fit.log_likelihood - ref["loglik"] < 1e-3
    # nlminb stops within a small fraction of a standard error
    z = (fit.params.to_numpy() - theta) / fit.std_errors.to_numpy()
    assert np.abs(z).max() < 1e-4


def test_forecasts_and_psi_weights_match_MTS():
    fit = sp.varma(Z2, p=1, q=1, startup="recursive")
    out = fit.forecast(4)
    ref = R["varma11_pred"]
    # limited by the MTS optimiser: forecasts inherit its estimates
    assert _gap(ref["pred"], out[["y1", "y2"]]) < 2e-5
    assert _gap(ref["se.err"], out[["y1_se", "y2_se"]]) < 1e-5
    psi = sp.varma(Z2, p=2, q=1, startup="recursive").psi_weights(6)
    theirs = np.array(R["psi"]).reshape(2, 7, 2).transpose(1, 0, 2)
    assert _gap(psi[0], np.eye(2)) == 0
    assert _gap(psi, theirs) < 1e-5


def test_autocovariances_match_VARMAcov():
    """At the two sets of estimates, 1e-5 apart; ``trun=400`` terms."""
    out = sp.varma(Z2, p=1, q=1, startup="recursive").autocov(3)
    theirs = np.array(R["cov"]["autocov"]).reshape(2, 4, 2).transpose(1, 0, 2)
    for lag in range(4):
        assert _gap(out[lag], theirs[lag]) < 2e-5


def test_kronecker_form_matches_Kronfit():
    ref = R["kronfit"]
    fit = sp.varma(Z3, kronecker=(1, 1, 2), startup="recursive")
    assert fit.n_params == len(ref["coef"])
    assert _loglik_at(fit, ref["coef"], Z3, 2) == pytest.approx(ref["loglik"], abs=1e-9)
    assert fit.log_likelihood > ref["loglik"] - 1e-9


def test_scalar_component_form_matches_SCMfit():
    ref = R["scmfit"]
    fit = sp.varma(U, scm=[(1, 0), (0, 1), (1, 1)], startup="recursive")
    assert fit.n_params == len(ref["coef"])
    assert _loglik_at(fit, ref["coef"], U, 1) == pytest.approx(ref["loglik"], abs=1e-9)
    assert fit.log_likelihood > ref["loglik"] - 1e-9


@pytest.mark.parametrize(
    "name, order", [("svarma", "regular"), ("svarma_switch", "seasonal")]
)
def test_seasonal_likelihood_is_that_of_sVARMA(name, order):
    """MTS conditions on the residuals of univariate seasonal fits; the same
    five rows are passed as ``startup``."""
    start = np.array(R["svarma_start"])
    ref = R[name]
    fit = sp.varma(
        SEASONAL,
        q=1,
        seasonal=(0, 1, 4),
        trend="n",
        factor_order=order,
        startup=start,
    )
    theta = -np.hstack([ref["regTheta"], ref["seaTheta"]]).ravel()
    assert _loglik_at(fit, theta, SEASONAL, 5, start) == pytest.approx(
        ref["loglik"], abs=1e-9
    )
    assert -1e-9 < fit.log_likelihood - ref["loglik"] < 1e-2


def test_exact_likelihood_matches_stata_sspace():
    """``sspace`` with the stationary start: estimates, standard errors
    (``vce(oim)``) and dynamic forecasts."""
    s = pd.read_csv(F / "varma_exact_Stata.csv").set_index(["model", "name"])
    s = s.apply(pd.to_numeric, errors="coerce")
    fit = sp.varma(Z2, p=1, q=1, method="exact")
    names = {"y1:L1.y1": "z1:L.z1", "y1:L1.y2": "z1:L.z2"}
    names.update({"y2:L1.y1": "z2:L.z1", "y2:L1.y2": "z2:L.z2"})
    names.update({"y1:L1.e.y1": "m11", "y1:L1.e.y2": "m12"})
    names.update({"y2:L1.e.y1": "m21", "y2:L1.e.y2": "m22"})
    ref = s.loc["varma11_m0"]
    assert fit.log_likelihood == pytest.approx(float(ref.loc["ll", "value"]), abs=1e-8)
    for ours, theirs in names.items():
        assert fit.params[ours] == pytest.approx(ref.loc[theirs, "value"], abs=1e-9)
        # Stata differentiates numerically
        assert fit.std_errors[ours] == pytest.approx(ref.loc[theirs, "se"], rel=1e-6)
    out = fit.forecast(4)
    for v in ("y1", "y2"):
        fc = s.loc["varma11_fc"].loc[[f"{v}_{h}" for h in range(1, 5)]]
        np.testing.assert_allclose(out[v], fc["value"], rtol=1e-8)
        # predict stores the root mean squared error in single precision
        np.testing.assert_allclose(out[v + "_se"], fc["se"], rtol=1e-6)
    ma = sp.varma(Z2, q=1, method="exact")
    for ours, theirs in names.items():
        if ".e." in ours:
            ref = s.loc[("vma1_m0", theirs)]
            assert ma.params[ours] == pytest.approx(ref["value"], abs=1e-9)
            assert ma.std_errors[ours] == pytest.approx(ref["se"], rel=1e-6)
    assert ma.log_likelihood == pytest.approx(
        float(s.loc[("vma1_m0", "ll"), "value"]), abs=1e-8
    )


def test_extended_cross_correlations_match_Eccm():
    out = sp.eccm(Z3, max_ar=4, max_ma=4, demean=False)
    assert _gap(R["eccm"]["pEccm"], out.pvalues) < 1e-9
    stacked = np.array(R["eccm"]["vEccm"])
    for p in range(5):
        for q in range(5):
            theirs = stacked[9 * p : 9 * p + 9, q].reshape(3, 3, order="F")
            assert _gap(theirs, out.correlations[(p, q)]) < 1e-9
    assert _gap(R["eccm_mean"]["pEccm"], sp.eccm(Z2, max_ar=3, max_ma=3).pvalues) < 1e-9
    one = sp.eccm(Z2, max_ar=3, max_ma=3, test="single")
    assert _gap(R["eccm_fwd"]["pEccm"], one.pvalues) < 1e-9


def test_kronecker_indices_match_Kronid():
    out = sp.kronecker_index(Z3, lags=4)
    assert out.index == R["kronid"]["index"] == [1, 1, 2]
    tests = np.array(R["kronid"]["tests"]).T
    np.testing.assert_allclose(out.tests["statistic"], tests[:, 0], rtol=1e-9)
    np.testing.assert_allclose(out.tests["pvalue"], tests[:, 2], atol=1e-9)


def test_scalar_component_tables_match_SCMid():
    out = sp.scm_order(U)
    assert _gap(R["scmid"]["Nmtx"], out.counts) == 0
    assert _gap(R["scmid"]["DDmtx"], out.increments) == 0
    out = sp.scm_order(Z2, max_ar=2, max_ma=2, h=1, alpha=0.1)
    assert _gap(R["scmid_h1"]["Nmtx"], out.counts) == 0
    out = sp.scm_order(Z3, max_ar=2, max_ma=1)
    assert [list(o) for o in out.orders] == R["scmid2"]["SCMorder"]


def test_missing_values_match_Vmiss_and_Vpmiss():
    ref = R["vmiss"]
    P = np.array(ref["Phi"])
    model = {"ar": [P[:, :2], P[:, 2:]], "const": ref["Ph0"], "sigma": ref["Sigma"]}
    gap = Z2.copy()
    gap.iloc[49] = np.nan
    out = sp.varma_impute(gap, model).estimates["estimate"]
    np.testing.assert_allclose(out, ref["full"], rtol=1e-10)
    part = Z2.copy()
    part.iloc[119, 0] = np.nan
    out = sp.varma_impute(part, model).estimates["estimate"]
    np.testing.assert_allclose(out, [ref["partial"]], rtol=1e-10)


def test_regression_with_var_errors_matches_REGts():
    """``REGts`` with wide bounds (its defaults bind here)."""
    ref = R["regts"]
    fit = sp.reg_var_errors(D, ["w1", "w2"], ["x1", "x2"], lags=2)
    assert fit.n_obs == ref["n"]
    assert 0 <= fit.log_likelihood - ref["loglik"] < 1e-7
    # nlminb stops at 1e-8 in the likelihood, about 1e-5 in the coefficients
    ours = np.hstack([fit.coef, fit.ar[1], fit.ar[2]])
    theirs = np.hstack([ref["beta"], ref["Phi"]])
    assert 1e-7 < _gap(ours, theirs) < 1e-5

    # Newton steps with exact derivatives of the common likelihood lead from
    # its estimates to ours
    Y = D[["w1", "w2"]].to_numpy()
    X = np.column_stack([np.ones(len(Y)), D[["x1", "x2"]]])

    def loglik(v):
        v = v.reshape(2, 7)
        u = Y - X @ v[:, :3].T
        e = u[2:] - u[1:-1] @ v[:, 3:5].T - u[:-2] @ v[:, 5:7].T
        S, n = e.T @ e / len(e), len(e)
        det = S[0, 0] * S[1, 1] - S[0, 1] * S[1, 0]
        return -0.5 * n * (np.log(det) + 2 * np.log(2 * np.pi) + 2)

    assert loglik(theirs.ravel()) == pytest.approx(ref["loglik"], abs=1e-9)
    assert _gap(ours.ravel(), maximise(loglik, theirs.ravel())) < 1e-8


def test_varx_and_its_order_table_match_VARX():
    ref = R["varx"]
    fit = sp.var(D, ["w1", "w2"], lags=1, exog=["x1", "x2"], exog_lags=1)
    terms = ["_cons", "L1.w1", "L1.w2", "x1", "x2", "L1.x1", "L1.x2"]
    for j, v in enumerate(("w1", "w2")):
        ours = fit.coefs[v].loc[terms]
        assert _gap(ours["coef"], np.array(ref["coef"])[:, j]) < 1e-12
        assert _gap(ours["se"], np.array(ref["se.coef"])[:, j]) < 1e-12
    table = np.array(R["varxorder"]["aic"])
    for p, m in ((1, 0), (2, 3), (4, 1)):
        rows = 260 - max(p, m)
        cell = sp.varsoc(D, ["w1", "w2"], maxlag=p, exog=["x1", "x2"], exog_lags=m)
        assert cell.attrs["n"] == rows
        log_det = -2 * cell.loc[(p, m), "LL"] / rows - 2 * (1 + np.log(2 * np.pi))
        # MTS counts one exogenous series in the penalty whatever their number
        assert log_det + 2 * (4 * p + 2 * (m + 1)) / rows == pytest.approx(
            table[p, m], abs=1e-12
        )


def test_constrained_factors_match_hfactor():
    H = np.c_[[1, 1, 1, 0, 0], [0, 0, 0, 1, 1], [1, 0, 0, 1, 0]]
    ref = R["hfactor"]
    fit = sp.constrained_factor(D.iloc[:, :5], H, n_factors=2)
    T = len(D)
    # MTS mixes the divisors T and T - 1
    omega = np.abs(fit.omega.to_numpy()) * (T - 1) / T
    assert _gap(omega, np.abs(ref["Omega"])) < 1e-12
    scores = np.abs(fit.factors.iloc[:5].to_numpy()) * np.sqrt((T - 1) / T)
    assert _gap(scores, np.abs(ref["F"])) < 1e-12


def test_asymptotic_principal_components_match_apca():
    ref = R["apca"]
    fit = sp.asymptotic_pca(np.array(ref["panel"]), 2, demean="period")
    root = np.sqrt(12)  # unit-length factors
    assert _gap(np.abs(fit.factors) / root, np.abs(ref["factors"])) < 1e-12
    assert _gap(np.abs(fit.loadings) * root, np.abs(ref["loadings"])) < 1e-12
