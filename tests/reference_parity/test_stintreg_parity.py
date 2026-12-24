"""``sp.stintreg`` against Stata 18 ``stintreg`` and R.

Fixtures (``_fixtures/``): ``stintreg_data.csv`` (300 synthetic rows with
interval-, left- and right-censored and exact times, generator beside it),
``stintreg_stata.csv`` (Stata, tolerances tightened to 1e-12) and
``stintreg_r.csv`` (survival 3.8-3, flexsurv 2.4.0, icenReg 2.0.16).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
STATA = pd.read_csv(FIX / "stintreg_stata.csv")
R = pd.read_csv(FIX / "stintreg_r.csv")
SPECS = [s for s in STATA["spec"].unique() if not s.endswith("pred")]


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    return pd.read_csv(FIX / "stintreg_data.csv")


def _block(table: pd.DataFrame, spec: str, stat: str) -> pd.Series:
    q = table[(table["spec"] == spec) & (table["stat"] == stat)]
    return q.set_index("term")["value"].astype(float)


def _fit(data, spec):
    dist, metric, how = spec.split("_")
    kw = {
        "oim": {},
        "robust": {"vce": "robust"},
        "cluster": {"cluster": "g"},
        "opg": {"vce": "opg"},
        "anc": {"ancillary": ["x1"] if dist == "lognormal" else ["x2"]},
    }[how]
    formula = "lo + hi ~ x1 + x2"
    if how == "anc" and dist == "ggamma":
        kw, formula = {**kw, "ancillary2": ["x2"]}, "lo + hi ~ x1"
    return sp.stintreg(formula, data=data, dist=dist, metric=metric, **kw)


def _ours(fit, term, metric):
    """Our label of a Stata parameter and its sign (ln_p = -log sigma)."""
    eq, _, name = term.partition(":")
    if eq == "lo":
        return name, 1.0
    eq = (eq or name).strip("/")
    name = name.strip("/")
    sign = -1.0 if eq == "ln_p" and metric == "aft" else 1.0
    base = {"lnsigma": "log(sigma)", "lngamma": "log(sigma)"}.get(eq, eq)
    if sign < 0:
        base = "log(sigma)"
    if f"{base}:_cons" in fit.params.index:
        return f"{base}:{name}", sign
    return base, sign


@pytest.mark.parametrize("spec", SPECS)
def test_stata(spec, data):
    fit = _fit(data, spec)
    metric = spec.split("_")[1]
    assert fit.model_info["converged"]
    for term, b in _block(STATA, spec, "b").items():
        key, sign = _ours(fit, term, metric)
        # absolute 5e-7 for the coefficients near zero: Stata's numerical
        # derivatives stop there (R survreg and this fit agree to 1e-12, and
        # test_w5_causes_parity.py finds the maximum at ours)
        assert sign * fit.params[key] == pytest.approx(b, rel=1e-6, abs=5e-7), term
        se = _block(STATA, spec, "se")[term]
        assert fit.std_errors[key] == pytest.approx(se, rel=1e-6), term
    dist = spec.split("_")[0]
    ours = "ll" if dist == "loglogistic" else "ll_log_time"
    ll = _block(STATA, spec, "ll").iloc[0]
    assert fit.model_info[ours] == pytest.approx(ll, rel=1e-11)
    if spec.endswith(("robust", "cluster")):  # under oim Stata's chi2 is an LR test
        chi2 = _block(STATA, spec, "chi2").iloc[0]
        assert fit.model_info["wald_chi2"] == pytest.approx(chi2, rel=1e-6)


@pytest.mark.parametrize("spec", list(R["spec"].unique()))
def test_r(spec, data):
    package, dist = spec.split("_")[:2]
    fit = sp.stintreg(
        "lo + hi ~ x1 + x2",
        data=data,
        dist=dist,
        metric="ph" if spec.endswith("ph") else None,
    )
    # survreg is polished to machine precision; flexsurv and icenReg stop
    # at their optimisers' tolerance (observed 2e-8 and 2e-7)
    tol = 1e-9 if package == "survreg" else 1e-6
    b = _block(R, spec, "b")
    shared = [k for k in b.index if k in fit.params.index]
    assert {"x1", "x2"} <= set(shared)
    np.testing.assert_allclose(fit.params[shared], b[shared], rtol=tol)
    se = _block(R, spec, "se")
    if len(se):
        np.testing.assert_allclose(fit.std_errors[se.index], se, rtol=tol)


def test_predictions(data):
    """``predict, median time`` / ``mean time`` of the log-logistic fit."""
    want = STATA[STATA["spec"] == "loglogistic_pred"]
    fit = sp.stintreg("lo + hi ~ x1 + x2", data=data, dist="loglogistic")
    for what in ("median", "mean"):
        ref = want[want["stat"] == what]["value"].to_numpy(dtype=float)
        got = fit.predict(what=what).to_numpy()[: len(ref)]
        # Stata keeps predictions in float precision
        np.testing.assert_allclose(got, ref, rtol=1e-6)
