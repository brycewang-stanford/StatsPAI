"""``sp.fmm`` beyond regress / logit / poisson vs Stata 18 ``fmm``.

Fixture: ``_fixtures/_generate_fmm_families_data.py`` simulates one CSV with
two well-separated classes per outcome; ``_generate_fmm_families_Stata.do``
fits it with Stata 18 ``fmm 2: <command>`` started from the simulated class
with ``nrtolerance(1e-13)``. Cases: glm gamma with a log link, nbreg with mean
and constant dispersion, tobit with one and two limits, probit, cloglog,
ologit, oprobit, mlogit, and streg weibull (PH and AFT), exponential,
lognormal and loglogistic with censoring; with and without ``lcprob(z)``,
``lcbase(2)``, OIM, robust and cluster covariances.

Compared: ``e(ll)``, every coefficient and ancillary parameter with its
standard error, ``estat lcprob``, ``estat lcmean`` and up to three
``margins`` calls per fit (overall, by class, of the class probability, at
fixed values, at means, for a factor).

Tolerances: log likelihood 1e-11 relative, coefficients in standard errors
and SEs relative 1e-6, the post-estimation tables 1e-6. Observed: at most
6e-8 on coefficients and 6e-7 on SEs (probit, where Stata's own log
likelihood is 7e-12 relative away from the analytic one; every other family
is at 1e-7 or below). For ``margins`` 2e-8 absolute plus 1e-6 relative on the
effect and 1.1e-5 on its SE: Stata takes the marginal effects and their
delta-method Jacobian by numerical differences (observed gaps 2e-8 on effects
of 0.003, 1.04e-5 relative on one SE, mlogit). ``test_margins_are_exact_where_stata_is_not``
computes these effects and their SEs by hand and agrees with ours to 1e-8.
"""

from __future__ import annotations

import json
import pathlib
import re
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp

from ._exact_derivs import scores

_FIX = pathlib.Path(__file__).parent / "_fixtures"
REF = json.loads((_FIX / "fmm_families_Stata.json").read_text(encoding="utf-8"))
Z = {"class_covariates": "z"}
X1X2 = {"dydx": ["x1", "x2"]}
X1 = {"dydx": "x1"}

# key: (formula, options, margins calls in the order of the do-file)
CASES = {
    "gamma": (
        "yg ~ x1 + x2",
        {"family": "gamma"},
        [X1X2, {"dydx": "x1", "predict": "mu"}, {"at": {"x1": [0, 1]}}],
    ),
    "gamma_lcprob_robust": (
        "yg ~ x1 + x2",
        {"family": "gamma", "vce": "robust", **Z},
        [
            {"dydx": ["z", "x1"]},
            {"dydx": "z", "predict": "classpr"},
            {"predict": "classpr", "cls": 2, "at": {"z": 1}},
        ],
    ),
    "gamma_factor": (
        "yg ~ x1 + C(f)",
        {"family": "gamma"},
        [{"dydx": "f"}, {"dydx": "x1", "atmeans": True}],
    ),
    "nb2": (
        "yn2 ~ x1 + x2",
        {"family": "nbreg"},
        [X1X2, {"dydx": "x1", "predict": "mu"}],
    ),
    "nb2_lcprob_cluster": (
        "yn2 ~ x1 + x2",
        {"family": "nbreg", "cluster": "g", **Z},
        [X1],
    ),
    "nb1": ("yn1 ~ x1 + x2", {"family": "nbreg", "dispersion": "constant"}, [X1X2]),
    "tobit_ll": ("yt ~ x1 + x2", {"family": "tobit", "ll": 0, **Z}, [X1X2]),
    "tobit_both": ("yt ~ x1 + x2", {"family": "tobit", "ll": 0, "ul": 5}, [X1X2]),
    "probit": ("yp ~ x1 + x2", {"family": "probit", **Z}, [X1X2]),
    "cloglog": ("ycl ~ x1", {"family": "cloglog", **Z}, [X1]),
    "ologit": ("yo ~ x1 + x2", {"family": "ologit", **Z}, [X1]),
    "ologit_lcbase": ("yo ~ x1 + x2", {"family": "ologit", "lcbase": 2, **Z}, []),
    "oprobit": ("yop ~ x1 + x2", {"family": "oprobit", **Z}, [X1]),
    "mlogit": (
        "ym ~ x1 + x2",
        {"family": "mlogit", **Z},
        [X1, {"dydx": "x1", "predict": "mu", "cls": 1, "outcome": 2}],
    ),
    "mlogit_base1": ("ym ~ x1 + x2", {"family": "mlogit", "base_value": 1, **Z}, []),
    "weibull_ph": ("tw ~ x1 + x2", {"family": "weibull", "event": "dtw"}, [X1X2]),
    "weibull_aft": (
        "tw ~ x1 + x2",
        {"family": "weibull", "event": "dtw", "metric": "aft", **Z},
        [X1],
    ),
    "exponential": ("te ~ x1", {"family": "exponential", "event": "dte", **Z}, [X1]),
    "lognormal": ("tl ~ x1", {"family": "lognormal", "event": "dtl"}, [X1]),
    "loglogistic": ("tg ~ x1", {"family": "loglogistic", "event": "dtg"}, [X1]),
}
_FITS: dict = {}


def _fit(key: str):
    if key not in _FITS:
        formula, kw, _ = CASES[key]
        df = pd.read_csv(_FIX / "fmm_families.csv")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            _FITS[key] = sp.fmm(formula, df, 2, seed=7, n_starts=4, **kw)
    return _FITS[key]


def _ours(stata: str, depvar: str) -> str:
    """Stata's coefficient name in ``sp.fmm``'s spelling."""
    name = re.sub(r"(\d+)bn?\.", r"\1.", stata)
    if name.startswith("/var("):
        return name
    if name.startswith("/"):  # /yg:1.Class#c.logs
        cls, aux = re.fullmatch(r"/\w+:(\d)\.Class#c\.(\w+)", name).groups()
        return f"/{aux}#{cls}.Class"
    eq, term = name.split(":", 1)
    if eq.endswith(".Class"):
        return f"{eq}:{term}"
    level = f"[{eq.split('.')[0]}]" if "." in eq else ""
    factor = re.fullmatch(r"(\d)\.f#(\d)\.Class", term)
    if factor:
        return f"{depvar}:{factor[2]}.Class#C(f)[T.{factor[1]}]"
    cls, _, x = term.partition("#c.")
    return f"{depvar}:{cls}#{level}{x or '_cons'}"


@pytest.mark.parametrize("key", sorted(CASES))
def test_loglik_coefficients_and_se(key):
    res, ref = _fit(key), REF[key]
    assert res.loglik == pytest.approx(ref["ll"], rel=1e-11)
    assert res.n_obs == ref["N"] and res.df_model == ref["rank"]
    se = np.sqrt(ref["V"]["values"][0])
    names, b = [], []
    for name, value, s in zip(ref["b"]["names"], ref["b"]["values"][0], se):
        if s > 0:  # not a base level
            names.append(_ours(name, res.depvar))
            b.append(value)
    se = se[se > 0]
    assert sorted(names) == sorted(res.params.index)
    np.testing.assert_allclose((res.params[names] - b) / se, 0.0, atol=1e-6)
    np.testing.assert_allclose(res.std_errors[names], se, rtol=1e-6)


@pytest.mark.parametrize("key", sorted(CASES))
def test_class_probabilities_and_means(key):
    res, ref = _fit(key), REF[key]
    for table, name in ((res.class_probs, "lcprob"), (res.class_means, "lcmean")):
        est, se = ref[name]["values"]
        np.testing.assert_allclose(table["estimate"], est, rtol=1e-6)
        np.testing.assert_allclose(table["std_error"], se, rtol=1e-6)


@pytest.mark.parametrize("key", [k for k in sorted(CASES) if CASES[k][2]])
def test_margins(key):
    res, ref = _fit(key), REF[key]
    for i, call in enumerate(CASES[key][2], start=1):
        est, var = (np.array(v) for v in ref[f"margins{i}"]["values"])
        real = var > 0  # the base level of a factor is zero
        table = res.margins(**call)
        se = np.sqrt(var[real])
        np.testing.assert_allclose(table["estimate"], est[real], rtol=1e-6, atol=2e-8)
        np.testing.assert_allclose(table["std_error"], se, rtol=1.1e-5)


def test_probit_marginal_effect_is_the_analytic_one():
    from scipy import stats

    res = _fit("probit")
    df = pd.read_csv(_FIX / "fmm_families.csv")
    X = np.column_stack([df.x1, df.x2, np.ones(len(df))])
    terms = ["x1", "x2", "_cons"]
    total = np.zeros(2)
    for k in (1, 2):
        b = res.params[[f"yp:{k}.Class#{t}" for t in terms]].to_numpy()
        pi = res.prior[f"{k}.Class"].to_numpy()
        total += (pi * stats.norm.pdf(X @ b)).mean() * b[:2]
    ours = res.margins(dydx=["x1", "x2"])["estimate"]
    np.testing.assert_allclose(ours, total, atol=1e-9)


def test_mlogit_marginal_effect_se_is_the_hand_delta_method():
    """The SE on which Stata's numerical Jacobian is 1.04e-5 away."""
    res = _fit("mlogit")
    df = pd.read_csv(_FIX / "fmm_families.csv")
    X = np.column_stack([np.ones(len(df)), df.x1, df.x2])
    names = [f"ym:1.Class#[{j}]{t}" for j in (2, 3) for t in ("_cons", "x1", "x2")]
    b = res.params[names].to_numpy()

    def effect(b):
        B = b.reshape(2, 3)
        e = np.exp(X @ B.T)
        P = e / (1.0 + e.sum(axis=1, keepdims=True))
        return (P[:, 0] * (B[0, 1] - P @ B[:, 1])).mean()

    h = 1e-5 * np.eye(6)
    J = np.array([(effect(b + d) - effect(b - d)) / 2e-5 for d in h])
    V = res.vcov.loc[names, names].to_numpy()
    ours = res.margins(dydx="x1", predict="mu", cls=1, outcome=2).iloc[0]
    assert ours["estimate"] == pytest.approx(effect(b), rel=1e-8)
    assert ours["std_error"] == pytest.approx(np.sqrt(J @ V @ J), rel=1e-7)


def _margin_by_hand(family: str, names: list, df: pd.DataFrame):
    """``theta -> `` the average marginal effects of ``x1`` (and of ``x2``
    after the probit), written out with functions that take complex numbers."""
    x1, x2, z = (df[c].to_numpy() for c in ("x1", "x2", "z"))
    at = {name: i for i, name in enumerate(names)}

    def expit(v):
        return 1.0 / (1.0 + np.exp(-v))

    def effect(theta):
        def get(name):
            return theta[at[name]]

        p2 = expit(get("2.Class:_cons") + get("2.Class:z") * z)
        total = 0.0
        for k, prior in ((1, 1.0 - p2), (2, p2)):
            if family == "probit":
                b = [get(f"yp:{k}.Class#{t}") for t in ("x1", "x2", "_cons")]
                eta = b[0] * x1 + b[1] * x2 + b[2]
                density = np.exp(-(eta**2) / 2) / np.sqrt(2 * np.pi)
                parts = [density * b[0], density * b[1]]
            elif family == "cloglog":
                b = [get(f"ycl:{k}.Class#{t}") for t in ("x1", "_cons")]
                eta = b[0] * x1 + b[1]
                parts = [np.exp(eta - np.exp(eta)) * b[0]]
            elif family == "ologit":
                b = [get(f"yo:{k}.Class#{t}") for t in ("x1", "x2")]
                below = [
                    expit(get(f"/cut{j}#{k}.Class") - b[0] * x1 - b[1] * x2)
                    for j in (1, 2, 3)
                ]
                f = [0.0, *(p * (1 - p) for p in below), 0.0]
                parts = [(f[j] - f[j + 1]) * b[0] for j in range(4)]
            else:  # mlogit
                c = [
                    [get(f"ym:{k}.Class#[{j}]{t}") for t in ("x1", "x2", "_cons")]
                    for j in (2, 3)
                ]
                e = [np.exp(a[0] * x1 + a[1] * x2 + a[2]) for a in c]
                share = [v / (1.0 + e[0] + e[1]) for v in (1.0, *e)]
                slope = [0.0, c[0][0], c[1][0]]
                mean = share[1] * slope[1] + share[2] * slope[2]
                parts = [q * (g - mean) for q, g in zip(share, slope)]
            total = total + np.array([(prior * q).mean() for q in parts])
        return total

    return effect


@pytest.mark.parametrize("key", ["probit", "cloglog", "ologit", "mlogit"])
def test_margins_are_exact_where_stata_is_not(key):
    """The four fits whose margins are more than 1e-6 from Stata's (1.0e-5 in
    a standard error, 1.6e-8 in an effect of 0.003). Ours are the average
    marginal effects written out, with the delta method on their exact
    derivatives (complex step)."""
    res = _fit(key)
    names = list(res.params.index)
    effect = _margin_by_hand(key, names, pd.read_csv(_FIX / "fmm_families.csv"))
    theta = res.params.to_numpy()
    table = res.margins(**CASES[key][2][0])
    J = scores(effect, theta)
    se = np.sqrt(np.diag(J @ res.vcov.loc[names, names].to_numpy() @ J.T))
    np.testing.assert_allclose(table["estimate"], effect(theta), rtol=1e-9)
    np.testing.assert_allclose(table["std_error"], se, rtol=1e-7)
