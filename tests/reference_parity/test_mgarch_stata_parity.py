"""``sp.mgarch`` against Stata 18 ``mgarch ccc | dcc | vcc | dvech``.

The fixture (``mgarch_Stata.csv``, written by ``_generate_mgarch_Stata.do``)
holds Stata's converged estimates on the simulated ``mgarch_data.csv``.
Stata stops its search with a score statistic near 1e-6, so its estimates are
off the maximum by up to a few 1e-5 of their size; the log likelihood, flat at
the maximum, agrees to 1e-11 or better and is the sharp comparison.
"""

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.timeseries import _mgarch_fit

FIX = Path(__file__).parent / "_fixtures"
DATA = pd.read_csv(FIX / "mgarch_data.csv")
REF = pd.read_csv(FIX / "mgarch_Stata.csv", skipinitialspace=True)


def _our_name(s: str, het: bool) -> str:
    fixed = {"/Adjustment:lambda1": "a", "/Adjustment:lambda2": "b", "/df": "nu"}
    if s in fixed:
        return fixed[s]
    m = re.fullmatch(r"/corr\((\w+);(\w+)\)", s)
    if m:
        return f"rho[{m[2]},{m[1]}]"
    m = re.fullmatch(r"(/Sigma0|L\.ARCH|L\.GARCH):(\d)_(\d)", s)
    if m:
        letter = {"/Sigma0": "S", "L.ARCH": "A", "L.GARCH": "B"}[m[1]]
        return f"{letter}[r{m[2]},r{m[3]}]"
    eq, term = s.split(":")
    if not eq.startswith("ARCH_"):
        return f"{eq}:{'mu' if term == '_cons' else term}"
    eq = eq[5:]
    m = re.fullmatch(r"L(\d*)\.(arch|garch)", term)
    if m:
        return f"{eq}:{'alpha' if m[2] == 'arch' else 'beta'}[{m[1] or 1}]"
    if term == "_cons":
        return f"{eq}:{'ln_omega' if het else 'omega'}"
    return f"{eq}:het:{term}"


def _stata(case: str, kind: str, het: bool = False) -> pd.Series:
    rows = REF[(REF.case == case) & (REF.kind == kind)]
    val = rows["value"].astype(float).to_numpy()
    if kind in ("b", "se"):
        return pd.Series(val, index=[_our_name(n, het) for n in rows["name"]])
    return pd.Series(val, index=rows["name"])


TWO, THREE = ["r1", "r2"], ["r1", "r2", "r3"]
CASES = {
    "ccc2": dict(y=TWO, model="ccc"),
    "dcc2": dict(y=TWO, model="dcc"),
    "vcc2": dict(y=TWO, model="vcc"),
    "dcc2_robust": dict(y=TWO, model="dcc", vce="robust", ssc="stata"),
    "dcc3": dict(y=THREE, model="dcc"),
    "vcc3": dict(y=THREE, model="vcc"),
    "dcc3_t": dict(y=THREE, model="dcc", dist="t"),
    "ccc2_x_arch2": dict(
        y=TWO,
        model="ccc",
        q=2,
        exog={"r1": ["x"]},
        constraints="positive_variance",
    ),
    "ccc2_het": dict(y=TWO, model="ccc", variance_exog="x"),
    "dvech2": dict(y=TWO, model="dvech"),
}


@pytest.fixture(scope="module")
def fits():
    cache = {}

    def get(case):
        if case not in cache:
            cache[case] = sp.mgarch(DATA, **CASES[case])
        return cache[case]

    return get


@pytest.mark.parametrize("case", list(CASES))
def test_likelihood_estimates_and_standard_errors(case, fits):
    res = fits(case)
    het = case.endswith("het")
    ll = _stata(case, "ll").iloc[0]
    # never below Stata's maximum; at most 5e-9 above it where Stata's
    # search converged. The diagonal VECH of Stata stops 1.1e-5 short (its
    # own search from default starting values does not converge at all).
    above = 2e-5 if case == "dvech2" else 1e-8
    assert -1e-8 <= res.log_likelihood - ll <= above
    b, se = _stata(case, "b", het), _stata(case, "se", het)
    assert set(b.index) == set(res.params.index)
    # distance in standard errors, the scale on which a stopping rule works
    gap = ((res.params[b.index] - b) / se).abs().max()
    assert gap < (5e-3 if case == "dvech2" else 2e-4)


@pytest.mark.parametrize("case", list(CASES))
def test_standard_errors_at_statas_estimates(case, monkeypatch):
    """Both programs differentiate the same likelihood: evaluated at Stata's
    own point the standard errors agree to the accuracy of its numerical
    derivatives."""
    het = case.endswith("het")
    b, se = _stata(case, "b", het), _stata(case, "se", het)

    def at_stata(model, max_starts=3):
        theta = b[model.names].to_numpy()
        return {"theta": theta, "loglik": float(np.sum(model.terms(theta)))}

    monkeypatch.setattr(_mgarch_fit, "maximize", at_stata)
    with warnings.catch_warnings():
        # Stata's point is not our maximum: the fit says "did not converge"
        warnings.simplefilter("ignore", RuntimeWarning)
        res = sp.mgarch(DATA, **CASES[case])
    assert res.log_likelihood == pytest.approx(_stata(case, "ll").iloc[0], abs=1e-8)
    # With two ARCH lags the two ARCH coefficients are nearly collinear. Our
    # standard errors of r1:alpha[1] move by 2e-9 when the difference step
    # is four times larger; Stata's lie 3.3e-4 (relative) away.
    tol = 4e-4 if case == "ccc2_x_arch2" else 5e-5
    assert (res.std_errors[se.index] / se - 1).abs().max() < tol


@pytest.mark.parametrize("case", ["ccc2", "dvech2"])
def test_forecast_variances_and_statas_dynamic_rule(case, fits):
    """One step ahead the two agree. Beyond it Stata's ``dynamic()`` puts the
    average squared residual of the sample in the place of the unknown
    squares; ``forecast`` uses their conditional expectation (as rmgarch
    does, see test_mgarch_r_parity.py). Replacing one by the other
    reproduces Stata's path."""
    res = fits(case)
    b, fc = _stata(case, "b"), _stata(case, "fc")
    ours = res.forecast(horizon=10)
    e = res.residuals.to_numpy()
    S = e.T @ e / len(e)
    pairs = [(1, 1), (2, 2)] + ([(2, 1)] if case == "dvech2" else [])
    for i, j in pairs:
        stata = {t: fc[f"f{case[0]}_r{i}_r{j}|{t}".replace("fd", "fv")] for t in
                 (801, 802, 805, 810)}  # fmt: skip
        # the estimates differ by Stata's stopping rule (dvech2: 1e-5 in ll)
        tol = 3e-4 if case == "dvech2" else 2e-6
        assert ours[0, i - 1, j - 1] == pytest.approx(stata[801], rel=tol)
        if case == "dvech2":
            om, al, be = (b[f"{m}[r{i},r{j}]"] for m in "SAB")
        else:
            om, al, be = (b[f"r{i}:{m}"] for m in ("omega", "alpha[1]", "beta[1]"))
        v = stata[801]
        for t in range(802, 811):
            v = om + al * S[i - 1, j - 1] + be * v
            if t in stata:
                assert v == pytest.approx(stata[t], rel=2e-6)
