"""Batch 6 (agent "vec"): VECM residual tests after restrictions, beta
covariance with alpha restrictions only, svar with A only, bvar with
missing rows.

Reference numbers: Stata 18 MP, ``_fixtures/_generate_b6_vec_Stata.do`` on
the synthetic system ``_fixtures/b6_vec_coint3.csv``
(``_generate_b6_vec_data.py``), stored in ``_fixtures/b6_vec_stata.txt``.
"""

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import (
    DataInsufficient,
    IdentificationFailure,
    MethodIncompatibility,
)

FX = Path(__file__).parent / "reference_parity" / "_fixtures"
NAMES = ["y1", "y2", "y3"]
AC = ["[D_y1]L._ce2 = 0", "[D_y2]L._ce1 = 0"]
BC = ["[_ce1]y1 = 1", "[_ce1]y2 = 0", "[_ce2]y1 = 0", "[_ce2]y2 = 1"]
A7 = "[D_y3]L._ce1 - [D_y1]L._ce1 = 0"  # across equations
A8 = "[D_y3]L._ce1 + [D_y3]L._ce2 = 0"  # inside one equation


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FX / "b6_vec_coint3.csv")


@pytest.fixture(scope="module")
def S():
    out = {}
    for line in (FX / "b6_vec_stata.txt").read_text(encoding="utf-8").splitlines():
        key, value = line.split()
        # Stata's extended missing (".b") for the system skewness
        out[key] = (
            np.nan if value.startswith(".") and value[1:].isalpha() else float(value)
        )
    return out


def matrix(S, key):
    cells = {
        tuple(int(x) for x in m.groups()): v
        for k, v in S.items()
        if (m := re.fullmatch(re.escape(key) + r"\[(\d+),(\d+)\]", k))
    }
    rows = max(i for i, _ in cells)
    cols = max(j for _, j in cells)
    return np.array([[cells[(i, j)] for j in range(1, cols + 1)]
                     for i in range(1, rows + 1)])  # fmt: skip


# ------------------------------------------------- veclmar after restrictions
@pytest.mark.parametrize(
    "tag, acns, trend",
    [
        ("ab0", AC, "n"),
        ("ab1", [AC[0], A7], "n"),
        ("ab2", AC + [A8], "n"),
        ("ab3", AC, "c"),
    ],
)
def test_lm_test_after_alpha_beta_restrictions_matches_veclmar(
    data, S, tag, acns, trend
):
    # Stata: vec y1 y2 y3, rank(2) lags(2) aconstraints() bconstraints(3/6)
    # then veclmar. Before the fix the auxiliary regressions ignored the
    # alpha restrictions (Becketti coint-3.do: 6.795 / 9.929 vs 5.288 / 7.674).
    fit = sp.vec(
        data, NAMES, lags=1, rank=2, trend=trend,
        alpha_constraints=acns, beta_constraints=BC,
    )  # fmt: skip
    assert fit.log_likelihood == pytest.approx(S[f"{tag}.ll"], rel=1e-10)
    lm = fit.lm_test(2)
    ref = matrix(S, f"{tag}.lm")
    # 1e-6: the auxiliary var ..., constraints() is iterated SUR that Stata
    # stops at its default tolerance(1e-6); a wrong count of coefficients
    # per equation (d) would move chi2 by about 5e-3
    np.testing.assert_allclose(lm["chi2"].to_numpy(), ref[:, 1], rtol=1e-6)
    np.testing.assert_allclose(lm["p"].to_numpy(), ref[:, 3], rtol=1e-6)
    assert lm["df"].tolist() == [9, 9]


def test_lm_test_unrestricted_matches_veclmar(data, S):
    fit = sp.vec(data, NAMES, lags=1, rank=2, trend="n")
    assert fit.log_likelihood == pytest.approx(S["u.ll"], rel=1e-11)
    ref = matrix(S, "u.lm")
    np.testing.assert_allclose(fit.lm_test(2)["chi2"].to_numpy(), ref[:, 1], rtol=1e-8)


def test_normality_test_after_restrictions_matches_vecnorm(data, S):
    fit = sp.vec(
        data, NAMES, lags=1, rank=2, trend="n", alpha_constraints=AC,
        beta_constraints=BC,
    )  # fmt: skip
    t = fit.normality_test()
    jb = t[t.test == "jarque-bera"]["chi2"].to_numpy()
    sk = t[t.test == "skewness"]["chi2"].to_numpy()
    ku = t[t.test == "kurtosis"]["chi2"].to_numpy()
    # 1e-6: the residuals come from the restricted SUR, which Stata stops
    # at its tolerance
    np.testing.assert_allclose(jb, matrix(S, "ab0.jb")[:, 0], rtol=1e-6)
    np.testing.assert_allclose(sk, matrix(S, "ab0.sk")[:, 1], rtol=1e-6)
    np.testing.assert_allclose(ku, matrix(S, "ab0.ku")[:, 1], rtol=1e-6)


# --------------------------------------------------- alpha restrictions only
def _alpha_only(data):
    with pytest.warns(Warning, match="do not identify beta"):
        return sp.vec(data, NAMES, lags=1, rank=2, trend="n", alpha_constraints=AC)


def test_alpha_only_lm_test_refused_like_veclmar(data, S):
    # Stata: veclmar exits with r(498), beta not identified
    assert S["a.veclmar_rc"] == 498
    assert S["a.beta_iden"] == 0
    fit = _alpha_only(data)
    with pytest.raises(IdentificationFailure, match="do not identify beta"):
        fit.lm_test(2)


def test_alpha_only_beta_vcov_is_statas_formula(data, S):
    from statspai.timeseries._vec_constrained import beta_covariance

    fit = _alpha_only(data)
    # just-identifying zeros: the likelihood of the unrestricted model
    assert fit.log_likelihood == pytest.approx(S["a.ll"], rel=1e-11)
    assert fit.n_params == S["a.k_rank"]
    # Pi = alpha beta' is identified: equal to Stata's
    a_st = matrix(S, "a.alpha").reshape(3, 2)
    b_st = matrix(S, "a.beta").reshape(2, 3).T
    pi = fit.alpha.to_numpy() @ fit.beta.to_numpy().T
    unrestricted = sp.vec(data, NAMES, lags=1, rank=2, trend="n")
    pi_u = unrestricted.alpha.to_numpy() @ unrestricted.beta.to_numpy().T
    # the two zeros only rotate beta: Pi is the unrestricted one (to the
    # switching algorithm's convergence) and Stata's (which stops at its
    # default ltolerance, about 1e-7 of the largest element here)
    np.testing.assert_allclose(pi, pi_u, rtol=0, atol=1e-6 * np.abs(pi_u).max())
    np.testing.assert_allclose(
        pi, a_st @ b_st.T, rtol=0, atol=1e-6 * np.abs(pi_u).max()
    )
    # e(V_beta) = (alpha' Omega_d^{-1} alpha)^{-1} (x) (T S11)^{-1} with
    # Omega_d = e(omega) T / (T - d), d = k_rank / K rounded down: checked
    # at Stata's own alpha, beta, omega
    Y = data[NAMES].to_numpy()
    dY = np.diff(Y, axis=0)
    T = len(dY) - 1
    Z = dY[:-1]
    R0 = dY[1:] - Z @ np.linalg.lstsq(Z, dY[1:], rcond=None)[0]
    R1 = Y[1:-1] - Z @ np.linalg.lstsq(Z, Y[1:-1], rcond=None)[0]
    S11 = R1.T @ R1 / T
    d = int(S["a.k_rank"]) // 3
    omega = matrix(S, "a.omega") * T / (T - d)
    V, identified = beta_covariance(a_st, b_st, omega, S11, T, None)
    assert identified is False
    np.testing.assert_allclose(V, matrix(S, "a.V_beta"), rtol=1e-9)
    # and the result reports the same expression at its own estimate, with
    # Omega the residual covariance of the concentrated model (e(omega))
    a_fit, b_fit = fit.alpha.to_numpy(), fit.beta.to_numpy()
    E = R0 - R1 @ b_fit @ a_fit.T
    om_fit = E.T @ E / T * T / (T - d)
    V_fit, _ = beta_covariance(a_fit, b_fit, om_fit, S11, T, None)
    np.testing.assert_allclose(fit.beta_vcov.to_numpy(), V_fit, rtol=1e-10)
    np.testing.assert_allclose(
        fit.beta_se.to_numpy().ravel(order="F"), np.sqrt(np.diag(V_fit)), rtol=1e-10
    )


# ---------------------------------------------------------- svar with A only
def test_svar_A_only_with_free_diagonal_uses_B_identity(data, S):
    # Stata: svar d1 d2 d3, lags(1/2) aeq(A), A lower triangular with a free
    # diagonal and no beq(): B = I, exactly identified (used to raise)
    d = data[NAMES].diff().iloc[1:].reset_index(drop=True)
    fit = sp.var(d, variables=NAMES, lags=2)
    N = np.nan
    res = sp.svar(fit, A=[[N, 0, 0], [N, N, 0], [N, N, N]])
    np.testing.assert_array_equal(np.asarray(res.B), np.eye(3))
    assert res.log_likelihood == pytest.approx(S["s.ll"], rel=1e-10)
    assert res.overid is None
    A_ref = matrix(S, "s.A")
    A = np.asarray(res.A)
    # the sign of each structural equation (row of A) is not identified;
    # neither Stata nor StatsPAI normalises it
    signs = np.sign(np.diag(A)) * np.sign(np.diag(A_ref))
    np.testing.assert_allclose(signs[:, None] * A, A_ref, rtol=1e-6, atol=1e-12)
    se = res.table["se"]
    for i, j in [(1, 1), (2, 1), (2, 2), (3, 1), (3, 2), (3, 3)]:
        # 1e-5: the information matrix is a numerical second difference
        assert se[f"A[{i},{j}]"] == pytest.approx(S[f"s.se_A{i}_{j}"], rel=1e-5)


def test_svar_A_only_with_unit_diagonal_keeps_free_B_diagonal(data):
    # A with a fixed diagonal sets each shock's scale through B: exactly
    # identified, the impact matrix reproduces the residual covariance
    d = data[NAMES].diff().iloc[1:].reset_index(drop=True)
    fit = sp.var(d, variables=NAMES, lags=2)
    N = np.nan
    res = sp.svar(fit, A=[[1, 0, 0], [N, 1, 0], [N, N, 1]])
    P = res.impact.to_numpy()
    np.testing.assert_allclose(P @ P.T, fit.sigma_u.to_numpy(), rtol=1e-7)
    assert res.overid is None


# ------------------------------------------------------- bvar, missing rows
def _bvar_frame(data):
    return data[NAMES].diff().iloc[1:].reset_index(drop=True)


def test_bvar_trims_missing_rows_at_the_ends_like_var(data):
    base = _bvar_frame(data)
    padded = pd.concat(
        [pd.DataFrame(np.nan, index=[-1], columns=NAMES), base,
         pd.DataFrame(np.nan, index=range(len(base), len(base) + 5), columns=NAMES)]
    )  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = sp.bvar(padded, lags=2)
        b = sp.bvar(base, lags=2)
    # same rows, so the same fit up to rounding (the padded frame's memory
    # layout changes the last bit on some BLAS builds: 4e-15 on Linux)
    np.testing.assert_allclose(
        np.asarray(a.coef), np.asarray(b.coef), rtol=1e-11, atol=1e-13
    )
    np.testing.assert_allclose(
        np.asarray(a.sigma), np.asarray(b.sigma), rtol=1e-11, atol=1e-13
    )
    assert a.n == b.n


def test_bvar_refuses_a_gap_inside_the_sample(data):
    gap = _bvar_frame(data)
    gap.iloc[40, 1] = np.nan
    with pytest.raises(MethodIncompatibility, match="inside the sample"):
        sp.bvar(gap, lags=2)
    with pytest.raises(DataInsufficient):
        sp.bvar(pd.DataFrame(np.nan, index=range(10), columns=NAMES), lags=1)
