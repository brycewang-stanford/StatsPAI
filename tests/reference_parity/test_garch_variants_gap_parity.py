"""Why ``sp.garch`` differs from Stata ``arch`` and rugarch, variant by variant.

``test_garch_stata_gap_parity.py`` covers 25 models. These are the others:
moving averages and regressors in the mean, the boundary ``alpha + beta = 1``,
constraints, a negative ARCH coefficient, series on the scale of daily
returns, and rugarch's APARCH, TGARCH, NAGARCH, skewed t and variance
regressors.

A third implementation of the likelihoods (``_garch_referee``), differentiated
by the complex step, decides each gap:

* at the reference's estimates it equals the likelihood the reference
  reports, so both programs maximise one function;
* its score is zero at our estimates and not at the reference's, and it is
  higher at ours;
* Newton steps from the reference's estimates lead to ours;
* our standard errors are those of its Hessian (or scores).

The references were run twice. Stata: at its default stopping rules, and once
more from there at tight ones. rugarch: as ``ugarchfit`` reports, and with its
own likelihood taken to the maximum by Newton steps on numDeriv's derivatives.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

from ._exact_derivs import gradient, hessian, scores
from ._garch_referee import terms

FIX = Path(__file__).parent / "_fixtures"
DATA = pd.read_csv(FIX / "garch_variants.csv", float_precision="round_trip")
OPTIONS = pd.read_csv(FIX / "mgarch_data.csv", float_precision="round_trip")
OPTIONS["w"] = np.exp(-OPTIONS["x"] / 2)
STATA = pd.read_csv(FIX / "garch_variants_Stata.csv", skipinitialspace=True)
R = json.loads((FIX / "garch_variants_R.json").read_text(encoding="utf-8"))

X = ["x1", "x2"]
FREE = dict(constraints="positive_variance")
LAGS = {"alpha[1]": 0.0870154, "alpha[2]": 0.055863}
LAGS.update({"beta[1]": -0.1646921, "beta[2]": 0.852915})
MODELS = {
    "arma11": ("arma", dict(ar=1, ma=1, vce="opg")),
    "arma11_oim": ("arma", dict(ar=1, ma=1)),
    "ma12": ("arma", dict(p=0, q=1, ma=[1, 2], vce="opg")),
    "arma_eg": ("arma", dict(ar=1, ma=1, model="egarch")),
    "arma_gjr": ("arma", dict(ar=1, ma=1, model="gjr")),
    "ma_x": ("reg_y", dict(exog=X, ma=1)),
    "nocons": ("reg_y", dict(exog=X, mean=False, p=0, q=3)),
    "x_opg": ("reg_y", dict(exog=X, vce="opg")),
    "igarch": ("power", dict(model="igarch")),
    "igarch_opg": ("power", dict(model="igarch", vce="opg")),
    "fixed": ("power", dict(fixed={"omega": 0.03})),
    "bound": ("igarch", dict(ar=1)),
    "bound_opg": ("igarch", dict(ar=1, vce="opg")),
    "bound_gjr": ("igarch", dict(ar=1, model="gjr")),
    "neg_arch": ("neg_arch", dict(q=2, mean=False, **FREE)),
    "neg_gjr": ("neg_gjr", dict(model="gjr", **FREE)),
    "cryer_fixed": ("cryer", dict(p=2, q=2, mean=False, fixed=LAGS, **FREE)),
    "cryer": ("cryer", dict(p=2, q=2, mean=False, **FREE)),
    "tiny_t": ("tiny_t", dict(ar=1, dist="t")),
    "tiny_n": ("tiny_n", {}),
    "eg": ("eg", dict(model="egarch")),
    "fed_ar": ("fed", dict(p=0, q=2, ar=1, **FREE)),
    "fed_x": ("fed", dict(exog=["fed_lag"], p=0, q=2, **FREE)),
    "fed_x_robust": (
        "fed",
        dict(exog=["fed_lag"], p=0, q=2, vce="robust", ssc="stata", **FREE),
    ),
}
# alpha + beta (+ gamma / 2) = 1, imposed or binding: beta is solved from it
ON_THE_BOUNDARY = ("igarch", "igarch_opg", "bound", "bound_opg", "bound_gjr")
UNIT_SUM = {"beta[1]": lambda p: 1 - p["alpha[1]"] - p.get("gamma[1]", 0) / 2}
TERMS = {
    "_cons": "mu",
    "ARCH:_cons": "omega",
    "ARMA:L.ar": "ar[1]",
    "ARMA:L.ma": "ma[1]",
    "ARMA:L2.ma": "ma[2]",
    "ARCH:L.arch": "alpha[1]",
    "ARCH:L2.arch": "alpha[2]",
    "ARCH:L3.arch": "alpha[3]",
    "ARCH:L.garch": "beta[1]",
    "ARCH:L2.garch": "beta[2]",
    "ARCH:L.tarch": "tarch",
    "ARCH:L.earch": "theta[1]",
    "ARCH:L.earch_a": "gamma[1]",
    "ARCH:L.egarch": "beta[1]",
}


def _stata(case, stage):
    """Estimates, standard errors (NaN where Stata gives none) and e(ll)."""
    rows = STATA[(STATA["case"] == case) & (STATA["stage"] == stage)]

    def name(term):
        if term in TERMS:
            return TERMS[term]
        if term.startswith("lndf"):
            return "nu"
        return "mu" if term.endswith(":_cons") else term.split(":")[1]

    def pick(kind):
        part = rows[rows["kind"] == kind]
        return pd.Series(part["value"].astype(float).to_numpy(), part["name"].map(name))

    b, se = pick("b"), pick("se").replace(0.0, np.nan)
    if "nu" in b:  # Stata estimates ln(nu - 2)
        b["nu"] = 2 + np.exp(b["nu"])
        se["nu"] *= b["nu"] - 2
    if "tarch" in b:  # Stata's threshold term is on positive shocks
        b["alpha[1]"], b["gamma[1]"] = b["alpha[1]"] + b["tarch"], -b["tarch"]
        se["alpha[1]"], se["gamma[1]"] = np.nan, se["tarch"]
    return b, se, float(rows[rows["kind"] == "ll"]["value"].iloc[0])


class _Case:
    """One fit, the referee's likelihood of its free parameters, and the
    exact covariance matrix at a point."""

    def __init__(self, fit, y, kwargs, x=None, het=None, start="stata", solve=None):
        self.fit, self.kwargs, self.n = fit, kwargs, len(y)
        # ``solve``: parameter -> its value given the free ones
        solve = solve or {}
        held = {**kwargs.get("fixed", {}), **solve}
        self.free = [k for k in fit.params.index if k not in held]
        base = fit.params.astype(float).to_dict()
        model = kwargs.get("model", "garch")
        model = "garch" if model == "igarch" else model
        condition = 0
        if kwargs.get("presample") == "conditional":  # Stata's condobs()
            condition = max(kwargs.get("p", 1), kwargs.get("q", 1))
        self.ours = fit.params[self.free].to_numpy(float)
        self.se = fit.std_errors[self.free].to_numpy(float)
        self.start = start

        def f(v, signs=None, smooth=0.0):
            p = dict(base)
            p.update(zip(self.free, v))
            p.update({k: rule(p) for k, rule in solve.items()})
            return terms(
                p, y, x, het, model=model, start=start, signs=signs, smooth=smooth,
                condition=condition,
            )  # fmt: skip

        self.f = f
        # derivatives next to a kink: the signs of the shocks are held
        self.held = None
        if model in ("egarch", "tgarch"):
            self.held = np.where(fit.residuals < 0, -1.0, 1.0)

    def ll(self, v, **kw):
        return self.f(v, **kw).sum()

    def held_ll(self, v):
        return self.ll(v, signs=self.held)

    def hessian(self, v, f=None):
        return hessian(f or self.held_ll, v, scale=self.se, step=1e-4)

    def exact_se(self, v, f=None):
        H = np.linalg.inv(self.hessian(v, f))
        vce = self.kwargs.get("vce", "oim")
        if vce == "oim":
            return np.sqrt(np.diag(-H))
        s = scores(lambda t: self.f(t, signs=self.held), v)
        if vce == "opg":
            return np.sqrt(np.diag(np.linalg.inv(s.T @ s)))
        return np.sqrt(np.diag(H @ (s.T @ s) @ H) * self.n / (self.n - 1))

    def newton(self, v, f=None, steps=4):
        f = f or self.held_ll
        for _ in range(steps):
            v = v - np.linalg.solve(self.hessian(v, f), gradient(f, v))
        return v

    def score(self, v):
        """Largest slope, in log-likelihood per standard error."""
        return np.max(np.abs(gradient(self.held_ll, v) * self.se))


def _stata_case(name):
    column, kwargs = MODELS[name]
    regressors = kwargs.get("exog", [])
    d = DATA[[column, *regressors]].dropna()
    with warnings.catch_warnings():
        # fits on a boundary or beyond stationarity say so
        warnings.simplefilter("ignore", RuntimeWarning)
        fit = sp.garch(column, data=d, **kwargs)
    x = {k: d[k].to_numpy() for k in regressors}
    solve = UNIT_SUM if name in ON_THE_BOUNDARY else None
    return _Case(fit, d[column].to_numpy(), kwargs, x, solve=solve)


@pytest.mark.parametrize("name", list(MODELS))
def test_stata_stops_short_of_the_maximum_we_reach(name):
    case = _stata_case(name)
    b, se, ll = _stata(name, "default")
    theirs = b[case.free].to_numpy()
    assert case.ll(theirs).real == pytest.approx(ll, rel=1e-12)
    assert case.ll(case.ours).real == pytest.approx(case.fit.log_likelihood, rel=1e-12)
    # ours is the higher point, and flat
    assert case.fit.log_likelihood > ll
    # (how flat is a matter of rounding: 1.2e-6 at most over platforms)
    assert case.score(case.ours) < 5e-6
    assert case.score(theirs) > 2 * case.score(case.ours)
    raw = np.max(np.abs(theirs - case.ours) / case.se)
    away = np.max(np.abs(case.newton(theirs) - case.ours) / case.se)
    # (1e-6 where a constraint binds or |z| has its kink)
    loose = name in ("bound", "bound_opg", "bound_gjr", "eg", "arma_eg")
    assert away < (2e-6 if loose else 1e-7) and away < raw / 25
    # cryer lies next to an explosive root: condition number 3e6
    tol = 2e-6 if name == "cryer" else 1e-6
    np.testing.assert_allclose(case.se, case.exact_se(case.ours), rtol=tol)


@pytest.mark.parametrize("name", [k for k in MODELS if not k.startswith("tiny")])
def test_stata_run_on_from_its_estimates_comes_to_ours(name):
    """Same command, ``from()`` the default estimates, ``technique(nr)`` with
    tight tolerances. The likelihood is then 1e-9 from ours and never above
    it. (On returns of size 1e-3 arch's numerical derivatives do not improve
    its first answer.)"""
    case = _stata_case(name)
    b, _, ll = _stata(name, "tight")
    assert 0 <= case.fit.log_likelihood - ll + 1e-12 < 1e-9
    gap = np.abs(b[case.free].to_numpy() - case.ours) / case.se
    assert gap.max() < 5e-5


# Stata's standard errors against the Hessian of the common likelihood at
# Stata's own estimates: what is left is its numerical differencing
SE_GAP = {"cryer": 1.0, "neg_gjr": 4e-4, "neg_arch": 1e-4, "arma_gjr": 1e-4}


@pytest.mark.parametrize("name", list(MODELS))
def test_statas_standard_errors_at_its_own_estimates(name):
    """``cryer``: arch reports standard errors up to 73% above those of its
    own likelihood, next to an explosive root."""
    case = _stata_case(name)
    b, se, _ = _stata(name, "default")
    if name == "arma_eg":
        # its numerical Hessian is not negative definite there: two standard
        # errors are missing and the rest are not usable (ar[1] is 72% off)
        assert set(se.index[se.isna()]) == {"mu", "ma[1]"}
        return
    theirs = b[case.free].to_numpy()
    exact = case.exact_se(theirs)
    gap = np.abs(se[case.free].to_numpy() / exact - 1)
    assert np.nanmax(gap) < SE_GAP.get(name, 1e-4 if "tiny" in name else 1e-5)
    if name == "cryer":
        assert np.nanmax(gap) > 0.5


THIRDS = ["alpha[2] = 2/3 * alpha[1]", "alpha[3] = alpha[1] / 3"]
SOLVED = {
    "alpha[2]": lambda p: 2 * p["alpha[1]"] / 3,
    "alpha[3]": lambda p: p["alpha[1]"] / 3,
}
ARCH3 = dict(p=0, q=3, mean=False, linear_constraints=THIRDS)
SUM = "[ARCH]L.arch + [ARCH]L.garch = 0.95"
RESTRICTED = {
    "arch3_cns": (ARCH3, SOLVED),
    "arch3_cns_cond": (dict(ARCH3, presample="conditional"), SOLVED),
    "arch2_cond": (dict(p=0, q=2, presample="conditional"), None),
    "garch_cond": (dict(presample="conditional"), None),
    "garch_sum": (
        dict(linear_constraints=SUM),
        {"beta[1]": lambda p: 0.95 - p["alpha[1]"]},
    ),
}


@pytest.mark.parametrize("name", list(RESTRICTED))
def test_stata_constraints_and_condobs(name):
    """``constraints()`` and ``condobs()``, from garch_options_Stata.csv."""
    kwargs, solve = RESTRICTED[name]
    rows = pd.read_csv(FIX / "garch_options_Stata.csv", skipinitialspace=True)
    rows = rows[rows["case"] == name]
    b, se = (
        rows[rows["kind"] == k].set_index("name")["value"].astype(float)
        for k in ("b", "se")
    )
    y = OPTIONS["r1"].to_numpy()
    case = _Case(sp.garch("r1", data=OPTIONS, **kwargs), y, kwargs, solve=solve)
    b, se = (v.rename(dict(TERMS, **{"r1:_cons": "mu"}))[case.free] for v in (b, se))
    ll = float(rows[rows["kind"] == "ll"]["value"].iloc[0])
    assert case.ll(b.to_numpy()).real == pytest.approx(ll, rel=1e-12)
    assert case.fit.log_likelihood >= ll - 1e-12
    assert case.score(case.ours) < 1e-8
    assert np.max(np.abs(case.newton(b.to_numpy()) - case.ours) / case.se) < 1e-8
    np.testing.assert_allclose(case.se, case.exact_se(case.ours), rtol=1e-7)
    # Stata's, at its own estimates: its numerical differencing
    np.testing.assert_allclose(se, case.exact_se(b.to_numpy()), rtol=1e-5)


RUGARCH = {
    "aparch": ("power", dict(model="aparch")),
    "aparch_m": ("power", dict(model="aparch", in_mean="sd")),
    "tgarch": ("power", dict(model="tgarch")),
    "ngarch": ("power", dict(model="ngarch")),
    "skewt": ("skewt", dict(dist="skewt")),
    "sgarch_x": ("r1", dict(variance_exog="w", variance_form="additive")),
    "sgarch_t_x": ("r1", dict(variance_exog="w", variance_form="additive", dist="t")),
}
NAMES = {
    "alpha1": "alpha[1]",
    "beta1": "beta[1]",
    "gamma1": "gamma[1]",
    "eta11": "gamma[1]",
    "eta21": "theta[1]",
    "vxreg1": "het:w",
    "shape": "nu",
}


def _rugarch_case(name):
    column, kwargs = RUGARCH[name]
    d = OPTIONS if column == "r1" else DATA[[column]].dropna()
    fit = sp.garch(column, data=d, presample="rugarch", **kwargs)
    het = {"het:w": d["w"].to_numpy()} if column == "r1" else None
    case = _Case(fit, d[column].to_numpy(), kwargs, het=het, start="rugarch")
    ref = R[name]
    index = [NAMES.get(k, k) for k in ref["names"]]

    def pick(key):
        return pd.Series(ref[key], index)[case.free].to_numpy(float)

    return case, ref, pick


@pytest.mark.parametrize(
    "name", ["aparch", "aparch_m", "skewt", "sgarch_x", "sgarch_t_x"]
)
def test_rugarch_at_the_maximum_of_its_own_likelihood_is_ours(name):
    case, ref, pick = _rugarch_case(name)
    theirs, top = pick("coef"), pick("polished")
    assert case.ll(theirs).real == pytest.approx(ref["loglik"], abs=1e-10)
    assert 0 < case.fit.log_likelihood - ref["loglik"] < 1e-6
    assert case.fit.log_likelihood == pytest.approx(ref["polished_loglik"], abs=1e-10)
    # ugarchfit stops up to 1e-3 standard errors away; its likelihood, taken
    # to the maximum in R, gives our estimates
    assert np.max(np.abs(top - case.ours) / case.se) < 1e-7
    assert case.score(case.ours) < 1e-7 < 1e-5 < case.score(theirs)
    assert np.max(np.abs(case.newton(theirs) - case.ours) / case.se) < 1e-7
    # our standard errors are exact. numDeriv's agree as far as its steps can
    # see: |eps|^delta has no bounded second derivative at a zero shock
    np.testing.assert_allclose(case.se, case.exact_se(case.ours), rtol=1e-7)
    tol = {"aparch": 1e-5, "aparch_m": 3e-4}.get(name, 5e-6)
    np.testing.assert_allclose(case.se, pick("polished_se"), rtol=tol)


@pytest.mark.parametrize("name", ["tgarch", "ngarch"])
def test_rugarch_fgarch_family_smooths_the_absolute_value(name):
    """rugarch's fGARCH models replace ``|z|`` by ``sqrt(z^2 + 0.001^2)``.
    With that constant the likelihood is rugarch's, and its maximum and
    standard errors are rugarch's; without it they are ours. For NAGARCH the
    constant only moves ``beta`` by ``1e-6 alpha``; for TGARCH it rounds off
    the kink, which moves the estimates by up to 3e-3 standard errors."""
    case, ref, pick = _rugarch_case(name)
    theirs, top = pick("coef"), pick("polished")

    def smoothed(v):
        return case.ll(v, smooth=1e-3)

    assert smoothed(theirs).real == pytest.approx(ref["loglik"], abs=1e-10)
    assert smoothed(top).real == pytest.approx(ref["polished_loglik"], abs=1e-10)
    there = case.newton(theirs, smoothed, steps=8)
    assert np.max(np.abs(there - top) / case.se) < 1e-7
    np.testing.assert_allclose(
        case.exact_se(there, smoothed), pick("polished_se"), rtol=3e-5
    )
    # ours: the maximum of the model as written
    assert case.score(case.ours) < 1e-7
    assert case.ll(case.ours).real > case.ll(top).real
    np.testing.assert_allclose(case.se, case.exact_se(case.ours), rtol=1e-7)
    if name == "ngarch":
        beta = case.free.index("beta[1]")
        alpha = case.fit.params["alpha[1]"]
        assert case.ours[beta] - top[beta] == pytest.approx(1e-6 * alpha, rel=1e-3)
