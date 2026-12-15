"""sp.gmm_system and sp.three_sls(constraints=) against Stata 18 ``gmm`` and
``reg3`` on the same CSV bytes."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
REF = pd.read_csv(FIX / "gmm_system_stata.csv", sep=";", na_values=".")
GMM = pd.read_csv(FIX / "gmm_system_data.csv")
R3 = pd.read_csv(FIX / "reg3_constraints_data.csv")

EQ = {
    "a": ("y1", ["x1"], ["p"], ["z1", "z2"]),
    "b": ("y2", ["x2", "x1"], ["p"], ["z2", "z3"]),
}
ORDER = ["a:p", "a:x1", "a:Intercept", "b:p", "b:x2", "b:x1", "b:Intercept"]
COMMON = [c for c in ORDER if c != "b:p"]
SAME_P = "[a]p = [b]p"
CASES = {
    "twostep": {},
    "twostep center": dict(center=True),
    "twostep wmatrix(unadjusted)": dict(wmatrix="unadjusted"),
    "twostep wmatrix(unadjusted) vce(robust)": dict(wmatrix="unadjusted", vce="robust"),
    "twostep wmatrix(cluster g)": dict(wmatrix="cluster", cluster="g"),
    "twostep wmatrix(hac bartlett 3)": dict(wmatrix="hac", lags=3),
    "twostep wmatrix(hac parzen 4)": dict(wmatrix="hac", kernel="parzen", lags=4),
    "twostep wmatrix(hac quadraticspectral 2)": dict(
        wmatrix="hac", kernel="quadratic-spectral", lags=2
    ),
    "onestep vce(robust)": dict(method="onestep"),
    "igmm igmmeps(1e-13) igmmweps(1e-13)": dict(method="iterative", tol=1e-12),
    "twostep wmatrix(robust) vce(unadjusted)": dict(vce="unadjusted"),
    "common": dict(constraints=SAME_P),
    "common unadjusted": dict(constraints=SAME_P, wmatrix="unadjusted"),
    "identity": dict(first_step="identity"),
}


@pytest.mark.parametrize("case", list(CASES))
def test_gmm_system_equals_stata_gmm(case):
    ref = REF[REF.case == case]
    m = sp.gmm_system(EQ, GMM, **CASES[case])
    names = COMMON if len(ref) == 6 else ORDER
    V = m.vcov.loc[names, names].to_numpy()
    np.testing.assert_allclose(m.params[names], ref.b, rtol=1e-8)
    np.testing.assert_allclose(np.sqrt(np.diag(V)), np.sqrt(ref["var"]), rtol=1e-8)
    np.testing.assert_allclose(V[0], ref["cov"], rtol=1e-7, atol=1e-12)
    if case != "onestep vce(robust)":  # no J with an inefficient weight
        assert m.j_stat == pytest.approx(ref.J.iloc[0], rel=1e-8)
    assert m.j_df == ref.J_df.iloc[0]


def test_onestep_unadjusted_standard_errors_equal_stata():
    """Stata leaves the covariance between the equations at zero here; the
    standard errors are the same."""
    ref = REF[REF.case == "onestep vce(unadjusted)"]
    m = sp.gmm_system(EQ, GMM, method="onestep", vce="unadjusted")
    np.testing.assert_allclose(m.params[ORDER], ref.b, rtol=1e-8)
    np.testing.assert_allclose(m.std_errors[ORDER], np.sqrt(ref["var"]), rtol=1e-8)
    assert (ref["cov"].to_numpy()[3:] == 0).all()


C = ["[y1]p = [y2]p", "y1:x1 + y1:x2 = 1", "[y2]x3 = [y1]x1"]
REG3 = {
    "reg3 constraints(1 2)": dict(constraints=C[:2]),
    "reg3 constraints(1 2) dfk small": dict(constraints=C[:2], dfk=True, small=True),
    "reg3 constraints(1 3) 2sls": dict(constraints=[C[0], C[2]], method="2sls"),
    "reg3 constraints(1 3) 2sls dfk small": dict(
        constraints=[C[0], C[2]], method="2sls", dfk=True, small=True
    ),
    "reg3 constraints(2) 2sls": dict(constraints=[C[1]], method="2sls"),
}


@pytest.mark.parametrize("case", list(REG3))
def test_three_sls_constraints_equal_stata_reg3(case):
    ref = REF[REF.case == case]
    m = sp.three_sls(
        {"y1": ("y1", ["x1", "x2"], ["p"]), "y2": ("y2", ["x3"], ["p"])},
        R3,
        instruments=["x1", "x2", "x3", "z"],
        **REG3[case],
    )
    names = "y1:p y1:x1 y1:x2 y1:Intercept y2:p y2:x3 y2:Intercept".split()
    V = m.vcov.loc[names, names].to_numpy()
    np.testing.assert_allclose(m.params[names], ref.b, rtol=1e-10)
    np.testing.assert_allclose(np.sqrt(np.diag(V)), np.sqrt(ref["var"]), rtol=1e-10)
    np.testing.assert_allclose(V[0], ref["cov"], rtol=1e-8, atol=1e-14)
