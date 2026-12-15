"""``sp.eregress`` / ``eprobit`` / ``eoprobit`` / ``eintreg`` vs Stata 18.

Fixture: ``_fixtures/_generate_erm_data.py`` simulates ``erm.csv`` (900
rows); ``_generate_erm_Stata.do`` fits 22 models with Stata's commands of the
same names: endogenous covariates (continuous and probit), ``select()``,
``entreat()`` with two and three levels, ``nointeract``, ``povariance``,
``pocorrelation``, ``extreat()``, OIM, robust and cluster covariances.

Compared: ``e(ll)``, every coefficient, cutpoint, variance and correlation
with its standard error, ``estat teffects`` (ATE, ATET, potential-outcome
means) and ``margins``.

Tolerances: log likelihood 1e-12, coefficients 1e-7 standard errors
(observed at most 1e-8), SEs 5e-7 relative (observed at most 2e-7, the
selection probit whose trivariate normal probabilities Stata simulates or
integrates to its own precision), ``teffects`` 1e-7 (observed 3e-8).
``margins`` estimates 2e-7; their SEs 1e-5, because Stata differentiates
numerically, and 2e-4 for ``pro_entreat_discrete`` (observed 1.35e-4), where
the prediction is a ratio of trivariate to bivariate normal probabilities.
``test_margins_se_by_finite_differences`` recomputes that SE and agrees with
ours to 1e-6.
"""

from __future__ import annotations

import json
import pathlib
import re

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = pathlib.Path(__file__).parent / "_fixtures"
REF = json.loads((_FIX / "erm_Stata.json").read_text(encoding="utf-8"))
W = {"endogenous": "w ~ x1 + z1"}
S = {"select": "s ~ x2 + z3"}
T = {"entreat": "t ~ x1 + z2"}
T3 = {"entreat": "t3 ~ x1 + z2"}
D = {"endogenous": "s ~ x2 + z3", "endogenous_kind": "probit"}
PO = {"pocorrelation": True}
EFF = {"dydx": ["x1", "w"]}

CASES = {
    "reg_endog": ("eregress", "ya ~ x1 + x2", W, [EFF]),
    "reg_endog_cluster": ("eregress", "ya ~ x1 + x2", {**W, "cluster": "g"}, []),
    "reg_entreat": ("eregress", "yb ~ x1 + x2", T, []),
    "reg_entreat_po_robust": (
        "eregress",
        "yb ~ x1 + x2",
        {**T, **PO, "povariance": True, "vce": "robust"},
        [],
    ),
    "reg_entreat3": ("eregress", "yb ~ x1 + x2", {**T3, **PO}, []),
    "reg_entreat3_nointeract": (
        "eregress",
        "yb ~ x1 + x2",
        {**T3, "interact": False},
        [],
    ),
    "reg_extreat": ("eregress", "yb ~ x1 + x2", {"extreat": "t"}, []),
    "reg_select_endog": ("eregress", "ysel ~ x1 + x2", {**W, **S}, []),
    "reg_endog_probit": (
        "eregress",
        "yb ~ x1 + x2",
        {"endogenous": "t ~ x1 + z2", "endogenous_kind": "probit"},
        [],
    ),
    "pro_endog": ("eprobit", "p1 ~ x1 + x2", W, [EFF, {**EFF, "predict": "fix"}]),
    "pro_entreat": ("eprobit", "p2 ~ x1 + x2", T, [{"dydx": "x1"}]),
    "pro_entreat_po_robust": (
        "eprobit",
        "p2 ~ x1 + x2",
        {**T, **PO, "vce": "robust"},
        [],
    ),
    "pro_select_endog": ("eprobit", "p1s ~ x1 + x2", {**W, **S}, []),
    "pro_select_entreat": (
        "eprobit",
        "p1s ~ x1 + x2",
        {**T, **S, "interact": False},
        [],
    ),
    "pro_endog_entreat": ("eprobit", "p1 ~ x1 + x2", {**T, **W}, []),
    "opr_endog": ("eoprobit", "o1 ~ x1 + x2", W, [EFF]),
    "opr_entreat": ("eoprobit", "o2 ~ x1 + x2", T, []),
    "int_endog": ("eintreg", "lo + hi ~ x1 + x2", W, [{"dydx": "w"}]),
    "int_entreat": ("eintreg", "lo + hi ~ x1 + x2", {**T, "povariance": True}, []),
    "pro_endog_probit": (
        "eprobit",
        "p2 ~ x1 + x2",
        {"endogenous": "t ~ x1 + z2", "endogenous_kind": "probit"},
        [{"dydx": ["x1", "t"]}],
    ),
    "pro_entreat_discrete": ("eprobit", "p1 ~ x1 + x2", {**T, **D}, [{"dydx": "x1"}]),
    "reg_entreat_discrete": (
        "eregress",
        "ya ~ x1 + x2",
        {**T, **PO, **D},
        [{"dydx": ["x1", "s"]}],
    ),
}
_SE_MARGINS = {"pro_entreat_discrete": 2e-4}
_FITS: dict = {}


def _fit(key: str):
    if key not in _FITS:
        fn, formula, kw, _ = CASES[key]
        df = pd.read_csv(_FIX / "erm.csv")
        _FITS[key] = getattr(sp, fn)(formula, df, **kw)
    return _FITS[key]


def _ours(stata: str, binary: str) -> str:
    """Stata's coefficient name in StatsPAI's spelling; ``binary`` is the
    probit endogenous covariate, which enters as its own column."""
    name = re.sub(r"(\d+)bn?\.", r"\1.", stata).replace("c.", "")
    if name.startswith("/var(") or name.startswith("/corr("):
        return name.replace("):", ")#")
    if binary:
        name = re.sub(rf"1\.{binary}#(\d)\.t$", rf"\1.t#{binary}", name)
        if binary == "t":
            name = name.replace(":1.t", ":t")
    return name


@pytest.mark.parametrize("key", sorted(CASES))
def test_estimates_and_standard_errors(key):
    res, ref = _fit(key), REF[key]
    assert res.loglik == pytest.approx(ref["ll"], rel=1e-12)
    assert res.n_obs == ref["N"]
    se = np.sqrt(ref["V"]["values"][0])
    b = np.array(ref["b"]["values"][0])
    kw = CASES[key][2]
    binary = kw["endogenous"][0] if "endogenous_kind" in kw else ""
    names = [_ours(n, binary) for n, s in zip(ref["b"]["names"], se) if s > 0]
    b, se = b[se > 0], se[se > 0]
    assert sorted(names) == sorted(res.params.index)
    np.testing.assert_allclose((res.params[names] - b) / se, 0.0, atol=1e-7)
    np.testing.assert_allclose(res.std_errors[names], se, rtol=5e-7)


@pytest.mark.parametrize("key", [k for k in sorted(CASES) if "ate" in REF[k]])
def test_treatment_effects(key):
    res, ref = _fit(key), REF[key]
    for stat in ("ate", "atet", "pomean"):
        table = res.teffects(stat)
        if "outcome" in table:  # Stata lists the outcome categories first
            table = table.sort_values(["outcome", "level"])
        est, se = ref[stat]["values"]
        np.testing.assert_allclose(table["estimate"], est, rtol=1e-7)
        np.testing.assert_allclose(table["std_error"], se, rtol=1e-7)


@pytest.mark.parametrize("key", [k for k in sorted(CASES) if CASES[k][3]])
def test_margins(key):
    res, ref = _fit(key), REF[key]
    for i, call in enumerate(CASES[key][3], start=1):
        est, var = (np.array(v) for v in ref[f"margins{i}"]["values"])
        real = var > 0  # the base level of a factor is zero
        table = res.margins(**call)
        tol = _SE_MARGINS.get(key, 1e-5)
        np.testing.assert_allclose(table["estimate"], est[real], rtol=2e-7)
        np.testing.assert_allclose(table["std_error"], np.sqrt(var[real]), rtol=tol)


def test_margins_se_by_finite_differences():
    """The SE on which Stata's numerical derivatives are 1.35e-4 away."""
    from statspai.regression._mvn_cdf import mvn_cdf

    res = _fit("pro_entreat_discrete")
    m, theta, frame = res._model, res._theta, res._main.frame
    h = 1e-4
    up = res._main.at(frame.assign(x1=frame.x1 + h))
    dn = res._main.at(frame.assign(x1=frame.x1 - h))
    sign = 2 * np.column_stack([m.eqs[1].y, m.eqs[2].y]) - 1

    def prob(theta, X):
        eta, anc = m.index(theta)
        eta = np.column_stack([X @ theta[m.beta[0]], eta[:, 1:]])
        out = np.zeros(m.n)
        for a in (-1, 1):
            for b in (-1, 1):
                rows = (sign == (a, b)).all(axis=1)
                flip = np.array([1.0, a, b])
                R = m.sigma(anc, 0) * np.outer(flip, flip)
                U = eta[rows] * flip
                out[rows] = mvn_cdf(U, R) / mvn_cdf(U[:, 1:], R[1:, 1:])
        return out

    def effect(theta):
        return ((prob(theta, up) - prob(theta, dn)) / (2 * h)).mean()

    J = [(effect(theta + d) - effect(theta - d)) / (2 * h) for d in h * np.eye(m.size)]
    ours = res.margins(dydx="x1").iloc[0]
    assert ours["estimate"] == pytest.approx(effect(theta), rel=1e-7)
    assert ours["std_error"] == pytest.approx(np.sqrt(J @ res._V @ J), rel=1e-6)
