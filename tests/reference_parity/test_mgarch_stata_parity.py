"""``sp.mgarch`` against Stata 18 ``mgarch ccc | dcc | vcc | dvech``.

The fixture (``mgarch_Stata.csv``, written by ``_generate_mgarch_Stata.do``)
holds Stata's converged estimates on the simulated ``mgarch_data.csv``.
At the same parameters the two log likelihoods are equal to 1e-14 of their
size. Stata stops its search up to 1e-4 standard errors short of the maximum
(1e-5 of the estimates; 3e-3 standard errors for the diagonal VECH), and one
Newton step from the numbers it reports leads to ours.
"""

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.timeseries import _mgarch_fit

from ._exact_derivs import newton_steps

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


def _at_stata(case, monkeypatch):
    """Our fit evaluated at Stata's estimates, and the model behind it."""
    b = _stata(case, "b", case.endswith("het"))
    hold = {}

    def stay(model, max_starts=3):
        hold["model"] = model
        theta = b[model.names].to_numpy()
        return {"theta": theta, "loglik": float(np.sum(model.terms(theta)))}

    with monkeypatch.context() as patch, warnings.catch_warnings():
        # Stata's point is not our maximum: the fit says "did not converge"
        warnings.simplefilter("ignore", RuntimeWarning)
        patch.setattr(_mgarch_fit, "maximize", stay)
        return sp.mgarch(DATA, **CASES[case]), hold["model"]


@pytest.mark.parametrize("case", list(CASES))
def test_estimates_are_one_newton_step_from_statas(case, fits, monkeypatch):
    """The same likelihood function, and Stata's search stops short: at its
    estimates our log likelihood is its e(ll), and one Newton step from there
    ends at our estimates."""
    ours, het = fits(case), case.endswith("het")
    b, se = _stata(case, "b", het), _stata(case, "se", het)
    ll = _stata(case, "ll").iloc[0]
    assert set(b.index) == set(ours.params.index)
    there, model = _at_stata(case, monkeypatch)
    assert there.log_likelihood == pytest.approx(ll, rel=1e-13)
    assert 0 < ours.log_likelihood - ll < (2e-5 if case == "dvech2" else 1e-8)

    names = model.names
    start, size = b[names].to_numpy(), se[names].to_numpy()
    end = ours.params[names].to_numpy()
    # one step is quadratic: from 3e-3 standard errors away it leaves 3e-6
    steps = 2 if case == "dvech2" else 1
    moved = newton_steps(model.terms, start, model.scale, steps)
    assert np.abs((moved - end) / size).max() < 1e-8
    # and at ours there is nowhere left to go
    again = newton_steps(model.terms, end, model.scale)
    assert np.abs((again - end) / size).max() < 1e-9
    # how far Stata was, in standard errors
    far = np.abs((start - end) / size).max()
    assert 1e-5 < far < (4e-3 if case == "dvech2" else 2e-4)


@pytest.mark.parametrize("case", list(CASES))
def test_standard_errors_at_statas_estimates(case, monkeypatch):
    """Evaluated at Stata's own point the standard errors agree to the
    accuracy of its one-step numerical derivatives (see the next test).
    ``mgarch dvech``, which has analytic ones, agrees to 2e-7,
    the last digits depending on the platform."""
    se = _stata(case, "se", case.endswith("het"))
    res, _ = _at_stata(case, monkeypatch)
    # With two ARCH lags the two ARCH coefficients are nearly collinear, which
    # magnifies the error of Stata's differences.
    tol = {"ccc2_x_arch2": 4e-4, "dvech2": 5e-7}.get(case, 5e-5)
    assert (res.std_errors[se.index] / se - 1).abs().max() < tol


def test_standard_errors_equal_statas_likelihood_differenced(monkeypatch):
    """Stata's own log likelihood of the DCC model, returned at displaced
    parameters and differenced with extrapolation
    (``_generate_mgarch_num_Stata.do``), gives our standard errors; those in
    its e(V) are up to 2e-5 away."""
    num = pd.read_csv(FIX / "mgarch_num_Stata.csv", skipinitialspace=True)
    num = num[num.kind == "se_num"]
    se = pd.Series(
        num["value"].to_numpy(float), [_our_name(n, False) for n in num.name]
    )
    res, _ = _at_stata("dcc2", monkeypatch)
    assert (res.std_errors[se.index] / se - 1).abs().max() < 5e-7
    assert (_stata("dcc2", "se")[se.index] / se - 1).abs().max() > 1e-5


@pytest.mark.parametrize("case", ["ccc2", "dvech2"])
def test_forecast_variances_and_statas_dynamic_rule(case, monkeypatch):
    """One step ahead the two agree. Beyond it Stata's ``dynamic()`` puts the
    average squared residual of the sample in the place of the unknown
    squares; ``forecast`` uses their conditional expectation (as rmgarch
    does, see test_mgarch_r_parity.py). Replacing one by the other
    reproduces Stata's path."""
    res, _ = _at_stata(case, monkeypatch)
    b, fc = _stata(case, "b"), _stata(case, "fc")
    ours = res.forecast(horizon=10)
    e = res.residuals.to_numpy()
    S = e.T @ e / len(e)
    pairs = [(1, 1), (2, 2)] + ([(2, 1)] if case == "dvech2" else [])
    for i, j in pairs:
        stata = {t: fc[f"f{case[0]}_r{i}_r{j}|{t}".replace("fd", "fv")] for t in
                 (801, 802, 805, 810)}  # fmt: skip
        assert ours[0, i - 1, j - 1] == pytest.approx(stata[801], rel=1e-10)
        if case == "dvech2":
            om, al, be = (b[f"{m}[r{i},r{j}]"] for m in "SAB")
        else:
            om, al, be = (b[f"r{i}:{m}"] for m in ("omega", "alpha[1]", "beta[1]"))
        v = stata[801]
        for t in range(802, 811):
            v = om + al * S[i - 1, j - 1] + be * v
            if t in stata:
                assert v == pytest.approx(stata[t], rel=1e-10)
