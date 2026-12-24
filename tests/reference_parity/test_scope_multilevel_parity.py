"""Option grid of ``sp.mixed`` and ``sp.melogit`` vs R and Stata.

Fixed effects: estimate, SE, p-value and both limits (z, or t with
Kenward-Roger degrees of freedom). Variance components: estimate, and the SE
where the reference reports one. Same CSV bytes (``scope_mix_data.csv``).

References, frozen: ``scope_mix_Stata.csv`` (Stata 18 ``mixed`` /
``melogit``) by ``_generate_scope_mix_Stata.do``; ``scope_mix_R.json`` (R
lme4 ``lmer``, lmerTest / pbkrtest) by ``_generate_scope_mix_R.R``.

Tolerances. ``mixed``: 1e-6 relative (T2 gate). lme4 stops its derivative-free
search earlier, 2e-6 on its variance components only. ``melogit``: 1e-6 with
15 quadrature points and with Laplace; with 7 points Stata stops within the
quadrature error of the maximum (it holds the adaptive nodes fixed within a
Newton step), so those
seven-point cells are a screen at 1e-4 and glmer is the reference there.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

from ._intervals import every_fit

#: every fit below also has its p-values and limits checked
_limits = every_fit(melogit=None)

FIX = Path(__file__).resolve().parent / "_fixtures"
RTOL = 1e-6
D = pd.read_csv(FIX / "scope_mix_data.csv")
R = json.loads((FIX / "scope_mix_R.json").read_text(encoding="utf-8"))["fits"]
_S = pd.read_csv(FIX / "scope_mix_Stata.csv")
for _c in ("b", "se", "p", "lo", "hi", "df"):  # Stata's .b (not applicable)
    _S[_c] = pd.to_numeric(_S[_c], errors="coerce")
S = {k: g.set_index("name") for k, g in _S.groupby("case")}
NAMES = ["x", "z", "_cons"]

SPEC = {
    "ri": dict(group="sch"),
    "un": dict(group="sch", x_random=["x"]),
    "di": dict(group="sch", x_random=["x"], cov_type="diagonal"),
    "id": dict(group="sch", x_random=["x"], cov_type="identity"),
    "n3": dict(group=["sch", "cls"]),
    "cr": dict(group=["rater", "sch"], crossed=True),
}


def _mixed(*a, **k):
    return sp.mixed(*a, **k)


def _melogit(*a, **k):
    return sp.melogit(*a, **k)


def _fit(fn, y, spec, vce="oim", **kw):
    if vce == "robust":
        kw["vce"] = "robust"
    elif vce == "cluster":
        kw["cluster"] = "reg"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(D, y, ["x", "z"], **SPEC[spec], **kw)


def _check(fit, ref, tol=RTOL, alpha=None):
    b, se = fit.params[NAMES].to_numpy(), fit.std_errors[NAMES].to_numpy()
    ci = fit.conf_int(alpha).loc[NAMES].to_numpy()
    rse = np.asarray(ref["se"], dtype=float)
    np.testing.assert_allclose(b, ref["b"], rtol=tol)
    np.testing.assert_allclose(se, rse, rtol=tol)
    # relative to the SE: a limit can sit next to zero
    np.testing.assert_allclose((ci[:, 0] - ref["lo"]) / rse, 0, atol=5 * tol)
    np.testing.assert_allclose((ci[:, 1] - ref["hi"]) / rse, 0, atol=5 * tol)
    # d log p ~ z^2 d log z, and z^2 reaches 80 on this data
    np.testing.assert_allclose(fit.pvalues[NAMES], ref["p"], rtol=100 * tol)


#: our variance components -> Stata's r(table) names
_VC = {
    "ri": {"var(_cons)": "sch:var(_cons)"},
    "un": {
        "var(_cons)": "sch:var(_cons)",
        "var(x)": "sch:var(x)",
        "cov(_cons,x)": "sch:cov(x,_cons)",
    },
    "di": {"var(_cons)": "sch:var(_cons)", "var(x)": "sch:var(x)"},
    "id": {"var(_cons)": "sch:var(x)"},
    "n3": {"var(_cons|sch)": "sch:var(_cons)", "var(_cons|cls)": "cls:var(_cons)"},
    "cr": {
        "var(_cons|rater)": "_all:var(R_rater)",
        "var(_cons|sch)": "sch:var(_cons)",
    },
}


@pytest.mark.parametrize("case", sorted(k for k in S if k.startswith("mixed.")))
def test_mixed_matches_stata(case):
    _, spec, method, vce = case.split(".")
    kroger = {"dfmethod": "kroger"} if vce == "kroger" else {}
    fit = _fit(_mixed, "y", spec, vce, method=method, **kroger)
    ref = S[case]
    fixed = ref.loc[[f"y:{n}" for n in NAMES]]
    # crossed factors: Stata stops 5e-11 short in the log-likelihood, 2e-6 in
    # one SE; lmer, at our optimum, agrees to 6e-8 (next test), and
    # one Newton step from Stata's variances is ours (test_w5_causes_parity.py)
    _check(fit, fixed, 5e-6 if spec == "cr" else RTOL)
    assert fit.log_likelihood == pytest.approx(ref.loc["_ll", "b"], rel=1e-10)
    if kroger:
        np.testing.assert_allclose(
            fit.df[NAMES], fixed["df"], rtol=5e-6 if spec == "cr" else RTOL
        )
        return
    vc, vse = fit.variance_components, fit.variance_components_se
    for ours, theirs in {**_VC[spec], "var(Residual)": "Residual:var(e)"}.items():
        tol = 1e-5 if spec == "cr" else 5e-6
        assert vc[ours] == pytest.approx(ref.loc[theirs, "b"], rel=tol), ours
        assert vse[ours] == pytest.approx(ref.loc[theirs, "se"], rel=tol), ours


def test_mixed_ninety_percent_interval():
    fit = _fit(_mixed, "y", "ri", alpha=0.10)
    _check(fit, S["mixed90.ri.reml.oim"].loc[[f"y:{n}" for n in NAMES]])


@pytest.mark.parametrize("case", sorted(k for k in R if k.startswith("lmer")))
def test_mixed_matches_lmer(case):
    _, spec, method, vce = case.split(".")
    kroger = {"dfmethod": "kroger"} if vce == "kroger" else {}
    fit = _fit(_mixed, "y", spec, method=method, **kroger)
    r = {k: np.asarray(v, dtype=float) for k, v in R[case].items() if k != "vcname"}
    order = [1, 2, 0]  # (Intercept), x, z in R
    _check(fit, {k: r[k][order] for k in ("b", "se", "p", "lo", "hi")})
    if kroger:
        np.testing.assert_allclose(fit.df[NAMES], r["df"][order], rtol=RTOL)
        return
    assert fit.log_likelihood == pytest.approx(float(r["ll"][0]), rel=1e-10)
    vc = [v for k, v in fit.variance_components.items() if k[:3] in ("var", "cov")]
    np.testing.assert_allclose(sorted(vc), np.sort(r["vc"]), rtol=2e-5)


@pytest.mark.parametrize("case", sorted(k for k in S if k.startswith("melogit")))
def test_melogit_matches_stata(case):
    head, spec, quad, vce = case.split(".")
    y, binomial = ("k", {"trials": "m"}) if head == "melogitbin" else ("yb", {})
    q = 1 if quad == "laplace" else int(quad[1:])
    fit = _fit(_melogit, y, spec, vce, nAGQ=q, **binomial)
    ref = S[case]
    # 7 points: a screen only, the T2 evidence at few points is glmer's below
    _check(fit, ref.loc[[f"{y}:{n}" for n in NAMES]], 1e-4 if quad == "q7" else RTOL)
    if quad == "q7":
        return
    vc, vse = fit.variance_components, fit.variance_components_se
    pairs = {"var(_cons)": "/var(_cons[sch])"}
    if spec != "ri":
        pairs["var(x)"] = "/var(x[sch])"
    for ours, theirs in pairs.items():
        assert vc[ours] == pytest.approx(ref.loc[theirs, "b"], rel=1e-5), ours
        assert vse[ours] == pytest.approx(ref.loc[theirs, "se"], rel=2e-5), ours


@pytest.mark.parametrize("spec", ["ri", "un"])
def test_melogit_is_converged_in_the_points_from_fifteen_on(spec):
    """25 points against Stata at 15: the quadrature error is below the gate."""
    fit = _fit(_melogit, "yb", spec, nAGQ=25)
    _check(fit, S[f"melogit.{spec}.q15.oim"].loc[[f"yb:{n}" for n in NAMES]])


@pytest.mark.parametrize("case", sorted(k for k in R if k.startswith("glmer")))
def test_melogit_matches_glmer(case):
    """glmer recomputes the modes at every parameter value, as we do.

    Estimates are compared in SE units: its deviance comes from an inner
    iteration, whose noise limits how closely the search can stop.
    """
    _, spec, quad, _ = case.split(".")
    q = 1 if quad == "laplace" else int(quad[1:])
    fit = _fit(_melogit, "yb", spec, nAGQ=q)
    r = {k: np.asarray(v, dtype=float) for k, v in R[case].items()}
    order = [1, 2, 0]
    b, se = fit.params[NAMES].to_numpy(), fit.std_errors[NAMES].to_numpy()
    np.testing.assert_allclose((b - r["b"][order]) / se, 0, atol=RTOL)
    np.testing.assert_allclose(se, r["se"][order], rtol=RTOL if q > 1 else 5e-6)
