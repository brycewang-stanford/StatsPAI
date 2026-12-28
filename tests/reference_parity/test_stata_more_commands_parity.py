"""Limited-outcome, count, mixed and panel-binary commands in ``sp.stata``.

Reference: Stata 18, ``_fixtures/_generate_stata_more_commands.do``: every
coefficient and standard error of each command, and the sample size.
"""

import csv
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIXTURES = Path(__file__).parent / "_fixtures"


def _reference():
    cases = {}
    path = FIXTURES / "stata_more_commands_Stata.csv"
    with open(path, encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter=";"):
            cases.setdefault(row["command"], []).append(row)
    return cases


CASES = _reference()


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIXTURES / "stata_more_commands_data.csv")


def _term(text):
    """``2.g`` / ``C(g)[T.2]`` / ``_Ig_2`` -> ``2.g``; products in any order."""
    text = re.sub(r"_I(\w+?)_(\d+)$", r"\2.\1", text)
    text = re.sub(r"C\((\w+)[^)]*\)*\[(?:T\.)?(\d+)(?:\.0)?\]", r"\2.\1", text)
    text = text.replace("Intercept", "_cons").replace("c.", "")
    return tuple(sorted(re.split(r"[:#]", text)))


#: Stata's equation -> the prefix of ours, by command. The equation of the
#: outcome has no prefix.
PREFIX = {
    "biprobit": {"tr": "eq1:", "tr2": "eq2:"},
    "heckprobit": {"sel": "select:"},
    "heckprob": {"sel": "select:"},
    # the two-step keeps the first step apart
    "treatreg": {"tr": "tr:", "tr2": "tr:", "bb": "tr:"},
}
PLAIN = ("inflate", "lnsigma", "hazard", "scale")


def _ours(fit, command):
    """``{(prefix, term): (estimate, standard error)}`` of a fit."""
    out = {}
    for name in fit.params.index:
        text = str(name)
        if text == "_cons_phi":
            text = "scale:_cons"
        elif text.startswith("phi_"):
            text = "scale:" + text[len("phi_") :]
        m = re.match(r"(inflate|lnsigma|select|eq1|eq2|hazard|scale|tr):(.*)", text)
        prefix, term = (m.group(1) + ":", m.group(2)) if m else ("", text)
        out[prefix, _term(term)] = (fit.params[name], fit.std_errors[name])
    return out


def _ancillary(fit, term):
    """Our value of a Stata parameter that is not a coefficient."""
    params = fit.params
    if term == "/athrho":
        return params["athrho"] if "athrho" in params else np.arctanh(params["rho"])
    if term == "/lnalpha":
        for name in ("ln_alpha", "lnalpha"):
            if name in params:
                return params[name]
        return np.log(fit.dispersion)
    if term == "lnsigma:_cons":
        return params["lnsigma"] if "lnsigma" in params else np.log(params["sigma"])
    if term == "athrho:_cons":
        return params["athrho"]
    if term.startswith(("/sigma_u", "/sigma_e")):
        return params[term[1:]]
    if term == "/lnsig2u":
        return np.log(fit.variance_components["var(_cons)"])
    if term.startswith("/cut"):
        return fit.thresholds.iloc[int(term[4:]) - 1]
    m = re.match(r"/var\((\w+)\[", term)
    if m:
        return fit.variance_components[f"var({m.group(1)})"]
    if term == "lnsig_e:_cons":
        return np.log(fit.variance_components["var(Residual)"]) / 2
    return None


@pytest.mark.parametrize("command", list(CASES))
def test_command_matches_stata(command, data):
    name = command.split()[0]
    lines = (["xtset grp"] if name.startswith("xt") else []) + [command]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.stata("\n".join(lines), data=data)
    ours = _ours(fit, command)
    # Stata's xt commands hold the 12 adaptive nodes fixed inside a Newton step,
    # which leaves an error of the quadrature in the curvature. With 20 nodes
    # (two commands here) the two agree to 1e-6.
    twelve = name.startswith("xt") and "fe" not in command and "(20)" not in command
    se_tolerance = 5e-6 if twelve else 1e-6
    compared = 0
    for row in CASES[command]:
        b, se, text = float(row["b"]), float(row["se"] or "nan"), row["term"]
        if b == 0 and se == 0:  # the base level
            continue
        equation, _, term = text.rpartition(":")
        prefix = PREFIX.get(name, {}).get(
            equation, equation + ":" if equation in PLAIN else ""
        )
        own = prefix and (prefix, _term(term)) in ours
        known = None if own else _ancillary(fit, text)
        if known is not None:
            # variances and cut points come from a flatter direction
            tol = 2e-5 if twelve else 2e-6
            np.testing.assert_allclose(known, b, rtol=tol, atol=tol, err_msg=text)
            compared += 1
            continue
        if text.startswith(("lns1_", "lns2_", "atr1_")):
            continue
        if command.endswith("twostep") and prefix == "tr:":
            continue
        estimate, error = ours[prefix, _term(term)]
        # a coefficient near zero is compared on the scale of its error
        np.testing.assert_allclose(estimate, b, rtol=1e-6, atol=1e-6 * se, err_msg=text)
        np.testing.assert_allclose(error, se, rtol=se_tolerance, err_msg=text)
        compared += 1
    assert compared >= 2
    n = {float(row["n"]) for row in CASES[command]}
    got = getattr(fit, "nobs", None) or getattr(fit, "n_obs", None)
    if got is not None and name not in ("clogit", "xtlogit"):
        assert n == {float(got)}


@pytest.mark.parametrize(
    "line, word",
    [
        ("logit y x [aw=w]", "aweights"),
        ("tobit y x [aw=w], ll(0)", "error variance"),
        ("intreg lo hi x [aw=w]", "error variance"),
        ("glm y x [aw=w], family(poisson)", "mean over the sample"),
        ("glm y x [aw=w], fam(b)", "mean over the sample"),
        ("melogit y x || g:, vce(robust)", "nAGQ"),
        ("melogit y x || g: x", "nAGQ"),
        ("melogit y x || s: || g:, intmethod(laplace)", "glmmTMB"),
        ("mixed y x", "no `|| group:`"),
        ("mixed y x || g: i.z", "plain variable names"),
        ("mixed y x || g: x, cov(exchangeable)", "covariance(exchangeable)"),
        ("xtlogit y x, pa", "xtgee"),
        ("xtprobit y x, fe", "no fixed-effects probit"),
        ("zip y x", "inflate()"),
        ("zip y x, inflate(z) vce(opg)", "vce(opg)"),
        ("biprobit (a = x) (b = )", "without regressors"),
        ("intreg lo hi x, het(z, noconstant)", "het()"),
        ("hetprobit y x", "het(varlist)"),
        ("fracreg y x", "fracreg logit"),
    ],
)
def test_what_is_not_the_same_fit_is_refused(line, word):
    out = sp.from_stata(line)
    assert not out["ok"] and word in out["error"]


def test_two_step_rho_outside_the_interval(data):
    """Stata sets rho to 1 or -1 for the standard errors and leaves sigma alone."""
    line = "treatreg yy x1, treat(bb = x1 x2) twostep"
    with pytest.warns(sp.exceptions.AssumptionWarning, match="outside"):
        fit = sp.stata(line, data=data)
    found = fit.diagnostics
    assert abs(found["rho_two_step"]) > 1 and found["rho_truncated"]
    assert abs(found["rho"]) == 1
    assert found["lambda"] == fit.params["hazard:lambda"]


def test_panel_commands_ask_for_the_declaration():
    out = sp.from_stata("xtlogit y x, fe")
    assert out["arguments"]["group"] == "<panel_id>"
    assert any("xtset" in note for note in out["notes"])


def test_options_no_function_carries_are_reported():
    assert sp.from_stata("rreg y x, tune(6)")["untranslated_options"] == ["tune"]
    assert sp.from_stata("zip y x, inflate(z) vuong")["dropped"] == ["vuong"]
