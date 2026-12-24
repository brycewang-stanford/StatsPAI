"""Why ``sp.garch`` and Stata 18 ``arch`` differ in the fifth or sixth digit.

The parity tests of the GARCH variants (``test_garch_asymmetric_stata``,
``test_garch_extensions_stata``, ``test_garch_options``) compare two searches
that stop on their own. Here the cause of each remaining gap is located, model
by model, on a likelihood written out once more below and differentiated by
the complex step:

* at Stata's estimates it equals ``e(ll)`` (1e-9 relative), so both programs
  maximise this function;
* Newton steps from Stata's estimates lead to ours (1e-8 of a standard error;
  1e-6 for EGARCH), so the gap in the estimates is the distance at which
  ``arch`` stopped, and ours is the maximum;
* our standard errors are those of the exact Hessian (1e-7).

The threshold and EGARCH variances have a kink at a zero shock. The signs of
the shocks are held at our estimates, which is what ``hessian="exact"`` does.
"""

from __future__ import annotations

from pathlib import Path

import numba
import numpy as np
import pandas as pd
import pytest
from scipy.special import loggamma

import statspai as sp

from ._exact_derivs import gradient, hessian, scores

FIX = Path(__file__).parent / "_fixtures"


def _long(name):
    t = pd.read_csv(FIX / f"{name}_Stata.csv")
    return {m: g.set_index("name")["value"] for m, g in t.groupby("model")}


ASYM, EXT = _long("garch_asymmetric"), _long("garch_extensions")
OPT = pd.read_csv(FIX / "garch_options_Stata.csv", skipinitialspace=True)
DATA = {
    "asym": pd.read_csv(FIX / "garch_asymmetric.csv"),
    "ext": pd.read_csv(FIX / "garch_extensions.csv"),
    "opt": pd.read_csv(FIX / "mgarch_data.csv"),
}
VOL = ["alpha[1]", "beta[1]", "omega"]
EGARCH = ["theta[1]", "gamma[1]", "beta[1]", "omega"]
GJR = dict(model="gjr")
EG = dict(model="egarch")
M = dict(in_mean=True)
# model -> (sp.garch arguments, our names in Stata's order; "arch" / "tarch"
# are Stata's threshold parameterisation, "lndf" is ln(nu - 2))
ASYM_MODELS = {
    "gjr": (GJR, ["mu", "arch", "tarch", "beta[1]", "omega"]),
    "gjrt": (dict(GJR, dist="t"), ["mu", "arch", "tarch", "beta[1]", "omega", "lndf"]),
    "gjrar": (dict(GJR, ar=1), ["mu", "ar[1]", "arch", "tarch", "beta[1]", "omega"]),
    "eg": (EG, ["mu", *EGARCH]),
    "egt": (dict(EG, dist="t"), ["mu", *EGARCH, "lndf"]),
    "eg2": (
        dict(EG, q=2),
        ["mu", "theta[1]", "theta[2]", "gamma[1]", "gamma[2]", "beta[1]", "omega"],
    ),
    "mg": (M, ["mu", "archm", *VOL]),
    "mar": (dict(M, ar=1), ["mu", "archm", "ar[1]", *VOL]),
    "meg": (dict(M, model="egarch"), ["mu", "archm", *EGARCH]),
    "mgjr": (
        dict(M, model="gjr"),
        ["mu", "archm", "arch", "tarch", "beta[1]", "omega"],
    ),
    "mt": (dict(M, dist="t"), ["mu", "archm", *VOL, "lndf"]),
    "msd": (dict(in_mean="sd"), ["mu", "archm", *VOL]),
    "mlog": (dict(in_mean="log"), ["mu", "archm", *VOL]),
    "ml01": (dict(M, in_mean_lags=[0, 1]), ["mu", "archm", "archm[L1]", *VOL]),
    "ml1": (dict(M, in_mean_lags=[1]), ["mu", "archm[L1]", *VOL]),
    "ml012": (
        dict(M, in_mean_lags=[0, 1, 2]),
        ["mu", "archm", "archm[L1]", "archm[L2]", *VOL],
    ),
    "mgsd": (
        dict(GJR, in_mean="sd"),
        ["mu", "archm", "arch", "tarch", "beta[1]", "omega"],
    ),
}
VOL2 = ["alpha[1]", "beta[1]", "beta[2]", "omega"]
EXT_MODELS = {
    "g21": (dict(p=2), ["mu", *VOL2]),
    "ar1": (dict(ar=1), ["mu", "ar[1]", *VOL]),
    "ar1t": (dict(p=2, ar=1, dist="t"), ["mu", "ar[1]", *VOL2, "lndf"]),
}
TERMS = {
    "r1:_cons": "mu",
    "r1:x": "x",
    "HET:x": "het:x",
    "ARCH:_cons": "omega",
    "ARCH:L.arch": "alpha[1]",
    "ARCH:L.garch": "beta[1]",
    "ARCH:L.earch": "theta[1]",
    "ARCH:L.earch_a": "gamma[1]",
    "ARCH:L.egarch": "beta[1]",
    "lndfm2:_cons": "lndf",
}
OPT_MODELS = {
    "het": dict(variance_exog="x"),
    "het_t_x": dict(variance_exog="x", exog="x", dist="t"),
    "het_egarch": dict(variance_exog="x", model="egarch"),
    "het_gjr": dict(variance_exog="x", model="gjr"),
    "egarch": dict(model="egarch"),
}
AT_A_KINK = ("egt", "meg")
ALL = (
    [("asym", m) for m in ASYM_MODELS]
    + [("ext", m) for m in EXT_MODELS]
    + [("opt", m) for m in OPT_MODELS]
)


def _reference(family, name):
    """(arguments, estimates in our parameterisation, log-likelihood)."""
    if family == "opt":
        rows = OPT[OPT["case"] == name]
        part = rows[rows["kind"] == "b"].set_index("name")["value"].astype(float)
        names = dict(TERMS, **{"HET:_cons": "ln_omega"})
        if name == "het_egarch":
            names["HET:_cons"] = "omega"
        if name == "het_gjr":
            names.update({"ARCH:L.arch": "arch", "ARCH:L.tarch": "tarch"})
        b = part.rename(names)
        ll = float(rows[rows["kind"] == "ll"]["value"].iloc[0])
        kwargs = OPT_MODELS[name]
    else:
        models, ref = (ASYM_MODELS, ASYM) if family == "asym" else (EXT_MODELS, EXT)
        kwargs, order = models[name]
        b = pd.Series([ref[name][f"b{j + 1}"] for j in range(len(order))], order)
        ll = ref[name]["ll"]
    b = b.copy()
    if "tarch" in b:  # Stata's threshold term is on positive shocks
        b["alpha[1]"], b["gamma[1]"] = b["arch"] + b["tarch"], -b["tarch"]
    if "lndf" in b:
        b["nu"] = 2 + np.exp(b["lndf"])
    return kwargs, b.drop(["arch", "tarch", "lndf"], errors="ignore"), ll


@numba.njit
def _path(w, x_mean, omega, rho, psi, lags, how, al, ga, be, code, m, signs):
    n = w.size
    h, e, u = np.empty_like(omega), np.empty_like(omega), np.empty_like(omega)
    for t in range(n):
        v = omega[t]
        for i in range(al.size):
            k = t - 1 - i
            if code == 2:
                if k >= 0:
                    z = e[k] / np.sqrt(h[k])
                    v += al[i] * z + ga[i] * (signs[k] * z - np.sqrt(2 / np.pi))
            else:
                v += al[i] * (e[k] ** 2 if k >= 0 else m)
                if code == 1 and k >= 0 and signs[k] < 0:
                    v += ga[i] * e[k] ** 2
        for j in range(be.size):
            past = h[t - 1 - j] if t - 1 - j >= 0 else m
            v += be[j] * (np.log(past) if code == 2 else past)
        h[t] = np.exp(v) if code == 2 else v
        u[t] = w[t] - x_mean[t]
        for k in range(psi.size):
            past = h[t - lags[k]] if t >= lags[k] else m
            if how == 1:
                past = np.sqrt(past)
            elif how == 2:
                past = np.log(past)
            u[t] -= psi[k] * past
        e[t] = u[t] - (rho[0] * u[t - 1] if rho.size and t else 0)
    return h, e


def _likelihood(fit, kwargs, y, x, signs, m_held):
    """``theta -> log-likelihood of each date`` in the order of ``fit.params``."""
    names = list(fit.params.index)
    code = {"garch": 0, "gjr": 1, "egarch": 2}[kwargs.get("model", "garch")]
    how = {"sd": 1, "log": 2}.get(kwargs.get("in_mean"), 0)

    def parts(theta):
        p = dict(zip(names, np.asarray(theta, dtype=complex)))

        def block(stem):
            return np.array([p[k] for k in names if k.startswith(stem)], complex)

        psi = [k for k in names if k.startswith("archm")]
        lags = np.array([int(k[7:-1]) if "[" in k else 0 for k in psi], np.int64)
        level = p["ln_omega"] if "ln_omega" in p else p["omega"]
        omega = level + p.get("het:x", 0.0) * x
        if "ln_omega" in p:
            omega = np.exp(omega)
        w = y - p["mu"]
        x_mean = np.asarray(p.get("x", 0.0) * x, complex)
        rho = block("ar[")
        m = m_held
        if m is None:  # the mean squared innovation starts the recursion
            u = w - x_mean
            m = np.mean((u - np.r_[0, rho[0] * u[:-1]] if rho.size else u) ** 2)
        args = (
            w,
            x_mean,
            np.asarray(omega, complex) * np.ones(y.size),
            rho,
            block("archm"),
            lags,
            how,
            block("theta[") if code == 2 else block("alpha["),
            block("gamma["),
            block("beta["),
            code,
            complex(m),
        )
        if signs is not None:
            h, e = _path(*args, signs)
            return h, e, p
        own = np.where(w.real < 0, -1.0, 1.0)  # the signs of its own shocks
        while True:
            h, e = _path(*args, own)
            new = np.where(e.real < 0, -1.0, 1.0)
            if np.array_equal(new, own):
                break
            own = new
        return h, e, p

    def terms(theta):
        h, e, p = parts(theta)
        if "nu" not in p:
            return -0.5 * (np.log(2 * np.pi * h) + e**2 / h)
        nu = p["nu"]
        c = loggamma((nu + 1) / 2) - loggamma(nu / 2) - np.log(np.pi * (nu - 2)) / 2
        tail = (nu + 1) / 2 * np.log(1 + e**2 / ((nu - 2) * h))
        return c - np.log(h) / 2 - tail

    return terms


@pytest.mark.parametrize("family, name", ALL, ids=[m for _, m in ALL])
def test_gap_is_the_distance_at_which_arch_stopped(family, name):
    kwargs, b, ll = _reference(family, name)
    column = "r1" if family == "opt" else "r"
    fit = sp.garch(column, data=DATA[family], **kwargs)
    ours, se = fit.params.to_numpy(float), fit.std_errors.to_numpy(float)
    y = DATA[family][column].to_numpy(float)
    x = DATA[family]["x"].to_numpy(float) if family == "opt" else np.zeros(y.size)
    signs = np.where(fit.residuals < 0, -1.0, 1.0)
    # with the variance in the mean the pre-sample value is held where the
    # estimates put it (test_presample_value_is_held_fixed_as_in_stata)
    held = float(np.mean(fit.residuals**2)) if "in_mean" in kwargs else None
    theirs = b[fit.params.index].to_numpy(float)
    terms = _likelihood(fit, kwargs, y, x, signs, held)

    def f(theta):
        return np.sum(terms(theta))

    assert f(ours).real == pytest.approx(fit.log_likelihood, rel=1e-11)
    H = hessian(f, ours, scale=np.maximum(np.abs(ours), se))
    exact = np.sqrt(np.diag(np.linalg.inv(-H)))
    np.testing.assert_allclose(se, exact, rtol=1e-6)
    raw = np.max(np.abs(theirs - ours) / exact)
    if name in AT_A_KINK:
        # the maximum has a shock of zero, where the slope in mu changes
        # sign, so no Newton step ends there. Ours is the higher point
        assert np.min(np.abs(fit.residuals)) < 1e-7
        assert ll < fit.log_likelihood < ll + 1e-5
        assert raw < 1e-3
        return
    assert f(theirs).real == pytest.approx(ll, rel=3e-9)
    moved = theirs.copy()
    for _ in range(3):
        moved = moved - np.linalg.solve(H, gradient(f, moved))
    away = np.max(np.abs(moved - ours) / exact)
    assert away < (1e-6 if kwargs.get("model") == "egarch" else 1e-7)
    assert away < raw / 5 and 5e-6 < raw < 2e-3


def _opg_se(terms, theta):
    G = scores(terms, theta)
    return np.sqrt(np.diag(np.linalg.inv(G.T @ G)))


OPG = [f for f in ALL if f[0] != "opt"]


@pytest.mark.parametrize("family, name", OPG, ids=[m for _, m in OPG])
def test_opg_standard_errors_differ_by_the_point_they_are_taken_at(family, name):
    """``arch`` reports the outer product of the scores at the point where it
    stopped. Exact scores there give its standard errors, and exact scores at
    the maximum give ours."""
    kwargs, b, _ = _reference(family, name)
    fit = sp.garch("r", data=DATA[family], vce="opg", **kwargs)
    order = (ASYM_MODELS if family == "asym" else EXT_MODELS)[name][1]
    ref = (ASYM if family == "asym" else EXT)[name]
    y = DATA[family]["r"].to_numpy(float)
    signs = np.where(fit.residuals < 0, -1.0, 1.0)
    held = float(np.mean(fit.residuals**2)) if "in_mean" in kwargs else None
    terms = _likelihood(fit, kwargs, y, np.zeros(y.size), signs, held)
    names = list(fit.params.index)
    # numerical scores on our side; next to the kink of |z| their error
    # depends on which side rounding puts a shock of zero (1.7e-4 at most)
    np.testing.assert_allclose(_opg_se(terms, fit.params), fit.std_errors, rtol=5e-4)
    keep = [j for j, k in enumerate(order) if k != "arch"]
    theirs = np.array([ref[f"se{j + 1}"] for j in keep])
    start = b[names].to_numpy(float)

    def gap(G):
        at = pd.Series(np.sqrt(np.diag(np.linalg.inv(G.T @ G))), names)
        if "nu" in names:
            at["lndf"] = at["nu"] / (b["nu"] - 2)
        if "gamma[1]" in names:
            at["tarch"] = at["gamma[1]"]
        return np.abs(at[[order[j] for j in keep]].to_numpy() / theirs - 1).max()

    exact = gap(scores(terms, start))
    if kwargs.get("model") != "egarch" or name == "eg2":
        assert exact < 3e-6
        return
    own = _likelihood(fit, kwargs, y, np.zeros(y.size), None, held)
    G = scores(own, start)
    # an EGARCH score jumps where a shock crosses zero, and the smallest shock
    # is 2e-5 to 8e-5 here. Stata's central differences straddle it. A step of
    # 2.4e-4 in mu gives its six standard errors in both models without the
    # variance in the mean; with it, archm moves the same shock and its own
    # difference (step 1.7e-4) crosses as well
    for j, h in [(0, 2.4e-4)] + ([(1, 1.7e-4)] if name == "meg" else []):
        up, down = start.copy(), start.copy()
        up[j], down[j] = start[j] + h, start[j] - h
        G[:, j] = (own(up) - own(down)).real / (2 * h)
    if name == "meg":
        assert names[1] == "archm" and exact > 2e-5
        assert gap(G) < 2e-6
    else:
        assert exact > 1e-4 and gap(G) < 1e-5
