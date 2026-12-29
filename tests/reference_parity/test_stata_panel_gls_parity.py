"""Frontiers, panel GLS / PCSE and panel IV written in Stata syntax.

Reference: Stata 18, ``_fixtures/_generate_stata_panel_gls.do``. Each command
runs on one panel without missing values (gap 0) and one with some (gap 1),
and every coefficient, every standard error and the sample size is compared.

Stata's standard errors of ``frontier`` with ``uhet()`` or ``vhet()`` and a
half-normal ``u`` are up to 0.7% from the exact ones; ours are checked against the
exact Hessian below.
"""

import csv
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import log_ndtr

import statspai as sp

FIXTURES = Path(__file__).parent / "_fixtures"


def _reference():
    cases = {}
    path = FIXTURES / "stata_panel_gls_Stata.csv"
    with open(path, encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter=";"):
            cases.setdefault((int(row["gap"]), row["command"]), []).append(row)
    return cases


CASES = _reference()
RUNS = [k for k, rows in CASES.items() if rows[0]["term"] != "FAILED"]
STOPS = [k for k, rows in CASES.items() if rows[0]["term"] == "FAILED"]


@pytest.fixture(scope="module")
def panels():
    data = pd.read_csv(FIXTURES / "stata_panel_gls_data.csv")
    return {g: data[data["gap"] == g].reset_index(drop=True) for g in (0, 1)}


def _fit(command, data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.stata(f"xtset id t\n{command}", data=data)


def _ours(fit, equation, term):
    """``(estimate, standard error or None)`` of one Stata parameter."""
    b, se = fit.params, fit.std_errors
    name = {"_cons": "_cons" if "_cons" in b else "Intercept"}.get(term, term)
    if equation in ("lnsig2u", "lnsig2v"):  # log variance = 2 log sd
        side = equation[-1]
        name = f"{side}_{term}" if f"{side}__cons" in b else f"ln_sigma_{side}"
        return 2 * b[name], 2 * se[name]
    if equation == "mu":
        name = f"mu_{term}" if "mu__cons" in b else "mu"
    elif equation == "eta":
        name = "eta"
    elif equation == "lnsigma2":
        return np.logaddexp(2 * b["ln_sigma_u"], 2 * b["ln_sigma_v"]), None
    elif equation in ("lgtgamma", "ilgtgamma"):
        return 2 * (b["ln_sigma_u"] - b["ln_sigma_v"]), None
    elif name.startswith("D."):  # xtivreg, fd: the differenced regressors
        name = name[2:]
    return b[name], se[name]


@pytest.mark.parametrize("gap, command", RUNS)
def test_command_matches_stata(gap, command, panels):
    if "bootstrap" in command:
        pytest.skip("random draws: test_bootstrap_resamples_whole_panels")
    fit = _fit(command, panels[gap])
    rows = CASES[gap, command]
    # Stata's own error of the numerical derivatives, see the module docstring
    approximate = command.startswith("frontier y k l, ") and (
        "uhet(z)" in command or "v(z)" in command
    )
    approximate = approximate and "d(e)" not in command
    # maximum likelihood; Stata keeps jackknife replicates in single precision
    loose = "jackknife" in command or command.startswith(
        ("frontier", "xtfrontier", "logistic")
    )
    for row in rows:
        if row["term"] == "_cons" and "xtreg" in command and " fe" in command:
            continue  # sp.panel(method="fe") reports the slopes
        equation, _, term = row["term"].strip("/").rpartition(":")
        if not equation and term in ("mu", "eta", "lnsigma2", "lgtgamma"):
            equation = term
        b, se = float(row["b"]), float(row["se"])
        estimate, error = _ours(fit, equation, term)
        tol = 1e-6 if loose else 1e-9
        np.testing.assert_allclose(
            estimate, b, rtol=tol, atol=tol * se, err_msg=row["term"]
        )
        if error is not None:
            np.testing.assert_allclose(
                error, se, rtol=1e-2 if approximate else tol, err_msg=row["term"]
            )
    n = getattr(fit, "nobs", None) or getattr(fit, "n_obs", None)
    assert float(n) == float(rows[0]["n"])


@pytest.mark.parametrize("gap, command", STOPS)
def test_stata_stops_on_these(gap, command, panels):
    """Stata's r(459): gaps in time without ``force``, or an unbalanced panel
    with ``panels(correlated)``. We stop on the second and warn on the first."""
    code = f"xtset id t\n{command}"
    if "correlated" in command or "p(c)" in command:
        with pytest.raises(sp.exceptions.MethodIncompatibility, match="balanced"):
            sp.stata(code, data=panels[gap])
        return
    with pytest.warns(sp.exceptions.AssumptionWarning, match="not equally spaced"):
        sp.stata(code, data=panels[gap])


@pytest.mark.parametrize("gap", [0, 1])
def test_bootstrap_resamples_whole_panels(gap, panels):
    """Stata's errors from 4,000 replications. Those of a bootstrap of single
    rows are 0.6 of the one of the constant."""
    command = "xtreg yp k l, re vce(bootstrap, reps(4000) nodots)"
    fit = _fit("set seed 7\n" + command.replace("4000", "300"), panels[gap])
    for row in CASES[gap, command]:
        name = "Intercept" if row["term"] == "_cons" else row["term"]
        assert fit.params[name] == pytest.approx(float(row["b"]), rel=1e-9)
        # 300 draws: the error of a standard error is about 4%
        assert fit.std_errors[name] == pytest.approx(float(row["se"]), rel=0.2)


def _exact_se(data, zu, zv):
    """Half-normal frontier: Newton steps and the observed information from an
    analytic gradient differentiated by complex steps."""
    y = data["y"].to_numpy()
    one = np.ones(len(data))
    X = np.column_stack([one, data["k"], data["l"]])
    U = np.column_stack([one] + [data[z] for z in zu])
    V = np.column_stack([one] + [data[z] for z in zv])
    ku = U.shape[1]

    def gradient(p):
        e = y - X @ p[:3]
        s2u, s2v = np.exp(U @ p[3 : 3 + ku]), np.exp(V @ p[3 + ku :])
        s2 = s2u + s2v
        r = np.sqrt(s2u / s2v / s2)
        a = -e * r
        m = np.exp(-a * a / 2 - 0.5 * np.log(2 * np.pi) - log_ndtr(a))
        common = -0.5 / s2 + e * e / (2 * s2**2)
        gu = common * s2u + m * a * (0.5 - 0.5 * s2u / s2)
        gv = common * s2v - m * a * (0.5 + 0.5 * s2v / s2)
        return np.concatenate([X.T @ (e / s2 + m * r), U.T @ gu, V.T @ gv])

    def hessian(p):
        steps = p.astype(complex) + 1j * 1e-20 * np.eye(len(p))
        return np.column_stack([gradient(q).imag / 1e-20 for q in steps])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.frontier(data, "y", ["k", "l"], usigma=zu or None, vsigma=zv or None)
    names = ["Intercept", "k", "l"]
    names += ["u__cons", *(f"u_{z}" for z in zu)] if zu else ["ln_sigma_u"]
    names += ["v__cons", *(f"v_{z}" for z in zv)] if zv else ["ln_sigma_v"]
    twice = np.array([1.0] * 3 + [2.0] * (len(names) - 3))
    p = fit.params[names].to_numpy() * twice
    for _ in range(4):
        p = p - np.linalg.solve(hessian(p), gradient(p))
    exact = np.sqrt(np.diag(np.linalg.inv(-hessian(p))))
    return fit.std_errors[names].to_numpy() * twice, exact


@pytest.mark.parametrize("gap", [0, 1])
@pytest.mark.parametrize("zu, zv", [(["z"], []), ([], ["z"])])
def test_frontier_heteroskedastic_standard_errors_are_exact(gap, zu, zv, panels):
    data = panels[gap].dropna(subset=["y", "k", "l", "z"])
    ours, exact = _exact_se(data, zu, zv)
    np.testing.assert_allclose(ours, exact, rtol=1e-6)


@pytest.mark.parametrize(
    "line, word",
    [
        ("frontier y k l, d(gamma)", "distribution"),
        ("frontier y k l, cm(z)", "tnormal"),
        ("frontier y k l, ufrom(b)", "ufrom"),
        ("frontier y k l, noconstant", "noconstant"),
        ("xtfrontier yp k l", "ti and tvd"),
        ("xtgls yp k l, panels(hetero) nmk", "nmk"),
        ("xtgls yp k l, corr(ar1) rhotype(dw)", "rhotype"),
        ("xtpcse yp k l, c(ar1) rhotype(theil)", "rhotype"),
        ("xtivreg yv k (d = z1 z2), fe ec2sls", "ec2sls"),
        ("xtivreg yv k (d = z1 z2), fe re", "combined"),
        ("xtivreg yv k (d = z1 z2), fe vce(opg)", "opg"),
    ],
)
def test_what_is_not_translated_is_refused(line, word, panels):
    with pytest.raises(sp.exceptions.StatsPAIError, match=word):
        sp.stata(f"xtset id t\n{line}", data=panels[0])
