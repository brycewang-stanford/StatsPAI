"""``sp.gsem``, ``sp.xtheckman``, ``sp.mtreatreg`` and the several-response
``sp.fmm`` against Stata 18 ``gsem`` / ``xtheckman`` and SSC ``mtreatreg``.

Same CSV bytes (``latent_models.csv``), same number of quadrature points, so
the two programs maximise the same function. Regenerate the reference with
``_fixtures/_generate_latent_models_Stata.do``.

Estimates are compared in units of their standard error, standard errors
relatively. Stata differentiates these likelihoods numerically, which bounds
the agreement of the standard errors.
"""

import functools
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
REF = json.loads((FIX / "latent_models_Stata.json").read_text(encoding="utf-8"))
MT = {"mtreat": "m ~ x + z + w", "base_value": 0, "intpoints": 10}


@functools.lru_cache(maxsize=None)
def _data():
    d = pd.read_csv(FIX / "latent_models.csv")
    return d.assign(m1=(d["m"] == 1).astype(int), m2=(d["m"] == 2).astype(int))


def _xth(**kw):
    return sp.xtheckman("y ~ x + w", _data(), select="s ~ x + z", id="id", **kw)


def _mt(formula, **kw):
    return sp.mtreatreg(formula, _data(), **{**MT, **kw})


FACTOR = {
    "family": {"y3": "logit", "y4": "ologit"},
    "intpoints": 12,
}
FITS = {
    "xth": lambda: _xth(),
    "xth_robust": lambda: _xth(intpoints=12, vce="robust"),
    "xth_cluster": lambda: _xth(cluster="g"),
    "endog": lambda: sp.gsem(
        ["cnt ~ d + x + 1*L", "d ~ x + z + L"],
        _data(),
        family={"cnt": "poisson", "d": "probit"},
        latent="L",
        vce="robust",
    ),
    "endog_var1": lambda: sp.gsem(
        ["cnt ~ d + x + L", "d ~ x + z + 1*L", "L ~~ 1*L"],
        _data(),
        family={"cnt": "poisson", "d": "probit"},
        latent="L",
        intpoints=12,
    ),
    "factor": lambda: sp.gsem("L =~ y1 + y2 + y3 + y4", _data(), **FACTOR),
    "mimic": lambda: sp.gsem(
        ["L =~ y1 + y2 + y3 + y4", "L ~ x + z"],
        _data(),
        family={"y3": "probit", "y4": "oprobit"},
        cluster="g",
    ),
    "shared": lambda: sp.gsem(
        ["c1 ~ x + 1*M", "b1 ~ z + M"],
        _data(),
        family={"c1": "poisson", "b1": "logit"},
        latent="M",
        group="id",
    ),
    "two_re": lambda: sp.gsem(
        ["c1 ~ x + 1*M1", "b1 ~ z + 1*M2"],
        _data(),
        family={"c1": "poisson", "b1": "logit"},
        latent=["M1", "M2"],
        group="id",
    ),
    "mt_nbreg": lambda: _mt("visits ~ x"),
    "mt_nb1": lambda: _mt("visits ~ x", dispersion="constant"),
    "mt_gamma": lambda: _mt("cost ~ x", family="gamma", vce="robust"),
    "mt_normal": lambda: _mt("score ~ x", family="gaussian"),
}


@functools.lru_cache(maxsize=None)
def _fit(case):
    return FITS[case]()


def _rename(name, fit):
    """Our name of a Stata parameter."""
    if name in fit.params.index:
        return name
    eq, _, term = name.partition(":")
    y = fit.equations[-1]
    m = re.fullmatch(r"(\d)\.m", eq)
    if m:  # an equation of the multinomial treatment
        return None if term.startswith("L") else f"m[{m.group(1)}]:{term}"
    if re.fullmatch(r"m\d", term):
        return f"{y}:m[{term[1]}]"
    if fit.command == "mtreatreg" and re.fullmatch(r"L\d", term):
        return f"/lambda[{term[1]}]"
    if fit.command == "mtreatreg" and name.startswith("/var(L"):
        return None
    if fit.command == "mtreatreg" and eq == f"/{y}":
        return f"/{term}"
    return name.replace("[id]", "") if fit.command == "gsem" else name


@pytest.mark.parametrize("case", sorted(FITS))
def test_estimates_match_stata(case):
    ref, fit = REF[case], _fit(case)
    assert fit.loglik == pytest.approx(ref["ll"], rel=1e-10)
    b, V = ref["b"]["values"][0], ref["V"]["values"][0]
    seen = set()
    worst = [0.0, 0.0]
    for name, est, var in zip(ref["b"]["names"], b, V):
        if "o._cons" in name:
            continue
        ours = _rename(name, fit)
        if ours is None:
            assert var == 0  # a path fixed at one
            continue
        seen.add(ours)
        if var == 0:
            assert fit.params[ours] == pytest.approx(est) and fit.std_errors[ours] == 0
            continue
        se = np.sqrt(var)
        worst[0] = max(worst[0], abs(fit.params[ours] - est) / se)
        worst[1] = max(worst[1], abs(fit.std_errors[ours] / se - 1))
    assert worst[0] < 1e-5 and worst[1] < 1e-5, worst
    assert seen == set(fit.params.index)


def test_xtheckman_predictions_match_stata():
    fit = _fit("xth")
    sel, cond, xb = REF["xth"]["predict"]
    for kind, ref in (("pselect", sel), ("ycond", cond), ("mu", xb)):
        got = fit.predict(type=kind).to_numpy()[:6].ravel()
        np.testing.assert_allclose(got, ref, rtol=1e-8)


def test_gsem_empirical_bayes_predictions_match_stata():
    fit = _fit("endog")
    mu, latent = REF["endog"]["predict"]
    np.testing.assert_allclose(fit.predict("mu", "cnt").iloc[:6, 0], mu, rtol=1e-6)
    np.testing.assert_allclose(fit.latent["L"][:6], latent, atol=1e-6)


@pytest.mark.parametrize("case, response", [("mimic", "y3"), ("shared", "c1")])
def test_gsem_margins_match_stata(case, response):
    """Stata integrates the marginal mean at the 7 nodes of the fit; with the
    same nodes the effects agree."""
    fit = _fit(case)
    b, V = (v[0] for v in REF[case]["margins1"]["values"])
    own = fit._post._gh
    z, v = np.polynomial.hermite_e.hermegauss(7)
    fit._post._gh = (z, v / v.sum())
    try:
        row = fit.margins("x", equation=response).iloc[0]
    finally:
        fit._post._gh = own
    assert row["estimate"] == pytest.approx(b, rel=1e-7)
    assert row["std_error"] == pytest.approx(np.sqrt(V), rel=1e-6)


def test_gsem_probit_margin_is_the_closed_form():
    """A probit index with a normal latent variable has a marginal mean in
    closed form; the default number of nodes reaches it."""
    fit, d = _fit("mimic"), _data()
    p = fit.params
    lam = p["y3:L"]
    s = np.sqrt(1 + lam**2 * p["/var(e.L)"])
    eta = p["y3:_cons"] + lam * (p["L:x"] * d["x"] + p["L:z"] * d["z"])
    exact = (norm.pdf(eta / s) / s * lam * p["L:x"]).mean()
    got = fit.margins("x", equation="y3").iloc[0]["estimate"]
    assert got == pytest.approx(exact, rel=1e-9)


SSC = {
    "ssc_negbin2": ("visits ~ x", {"family": "nbreg"}),
    "ssc_gamma": ("cost ~ x", {"family": "gamma", "vce": "robust"}),
    "ssc_normal": ("score ~ x", {"family": "gaussian"}),
    "ssc_logit": ("y3 ~ x", {"family": "logit"}),
}


@pytest.mark.parametrize("case", sorted(SSC))
def test_simulated_likelihood_matches_ssc_mtreatreg(case):
    """The same 50 Halton draws per row as the program of Deb on SSC, whose
    base is the most frequent category (2)."""
    formula, options = SSC[case]
    ref = REF[case]
    fit = _mt(formula, base_value=2, method="simulated", draws=50, **options)
    assert fit.loglik == pytest.approx(ref["ll"], rel=1e-12)
    y = formula.split(" ~ ")[0]
    b = dict(zip(ref["b"]["names"], ref["b"]["values"][0]))
    V = dict(zip(ref["V"]["names"], ref["V"]["values"][0]))
    names = {f"_Tcategory{j}:{v}": f"m[{j - 1}]:{v}" for j in (1, 2)
             for v in ("x", "z", "w", "_cons")}  # fmt: skip
    names.update({f"{y}:_Tcategory{j}": f"{y}:m[{j - 1}]" for j in (1, 2)})
    names.update({f"lambda_category{j}:_cons": f"/lambda[{j - 1}]" for j in (1, 2)})
    names[f"{y}:x"] = f"{y}:x"
    if case != "ssc_gamma":
        names[f"{y}:_cons"] = f"{y}:_cons"
    for theirs, ours in names.items():
        se = np.sqrt(V[theirs])
        assert abs(fit.params[ours] - b[theirs]) <= 2e-6 * se, ours
        assert fit.std_errors[ours] == pytest.approx(se, rel=1e-5), ours
    if case == "ssc_negbin2":
        assert fit.params["/lnalpha"] == pytest.approx(b["lnalpha:_cons"], abs=3e-6)
    if case == "ssc_normal":
        var = np.exp(2 * b["lnsigma:_cons"])
        assert fit.params["/var(e.score)"] == pytest.approx(var, rel=1e-9)
    if case == "ssc_gamma":
        # its exp(xb) is the scale, ours the mean; the constants and the log
        # shape convert exactly
        ln_a = b["lnalpha:_cons"]
        assert fit.params["/logs"] == pytest.approx(-ln_a / 2, abs=1e-7)
        assert fit.params["cost:_cons"] == pytest.approx(
            b["cost:_cons"] + ln_a, abs=1e-7
        )


LC = {
    "lc_poisson": ("k1 + k2 ~ x", {"family": "poisson"}),
    "lc_nbreg": (
        "k1 + k2 ~ x",
        {"family": "nbreg", "class_covariates": ["z"], "vce": "robust"},
    ),
    "lc_mixed": ("k1 + y2 ~ x", {"family": {"k1": "poisson", "y2": "gaussian"}}),
}


@pytest.mark.parametrize("case", sorted(LC))
def test_several_responses_in_fmm_match_gsem_lclass(case):
    formula, options = LC[case]
    ref = REF[case]
    fit = sp.fmm(formula, _data(), k=2, **options)
    assert fit.loglik == pytest.approx(ref["ll"], rel=1e-10)
    b = dict(zip(ref["b"]["names"], ref["b"]["values"][0]))
    V = dict(zip(ref["V"]["names"], ref["V"]["values"][0]))
    slopes = fit.params["k1:1.Class#x"]
    same = abs(slopes - b["k1:1bn.C#c.x"]) < abs(slopes - b["k1:2.C#c.x"])
    for theirs, value in b.items():
        if theirs.startswith("1b.C"):
            continue  # the base class of the membership equation
        name, c = re.sub(r"(1bn|2)\.C", "{}", theirs), "1bn" not in theirs
        ours = 1 + (c if same else 1 - c)
        if theirs.startswith("2.C:"):
            # the membership equation changes sign with the order of the classes
            name = "2.Class:" + theirs.split(":")[1]
            value = value if same else -value
        elif name.endswith("{}#c.lnalpha"):
            name = name.split(":")[0] + f":lnalpha#{ours}.Class"
        else:
            name = name.format(f"{ours}.Class").replace("#c.", "#")
            if name.endswith(".Class") and not name.startswith("/"):
                name += "#_cons"
        se = np.sqrt(V[theirs])
        assert abs(fit.params[name] - value) <= 1e-5 * se, name
        assert fit.std_errors[name] == pytest.approx(se, rel=1e-5), name
