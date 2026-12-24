"""Stata side of the smoothers and of glm pieces given by the user.

Reference: irax, kdens (SSC), kcdf (Stata Journal st0404), vc_reg and
vc_preg (Stata Journal st0613) and the official lowess, kdensity, jackknife,
mean and glm. ``_fixtures/_generate_side_s3_smooth.do`` writes
``side_s3_smooth_Stata.csv``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
S = pd.read_csv(FIX / "side_s3_smooth_Stata.csv").set_index("key")["value"]


def read(name):
    return pd.read_csv(FIX / name)


def ref(key, n):
    return np.array([S[f"{key}.{i}"] for i in range(1, n + 1)], float)


def close(ours, ref, rtol=1e-6, atol=1e-8):
    ours, ref = np.asarray(ours, float), np.asarray(ref, float)
    np.testing.assert_allclose(ours, ref, rtol=rtol, atol=atol)


# -- isotonic: irax ----------------------------------------------------------


@pytest.mark.parametrize("x", ["a", "xr"])
@pytest.mark.parametrize("way", ["up", "down"])
def test_isotonic_matches_irax(x, way):
    d = read("np_semi_data.csv")
    # half-integers as in Stata's round(a, 0.5): ties in x
    d["xr"] = np.floor(d["a"] / 0.5 + 0.5) * 0.5
    fit = sp.isotonic(d, "y", x, increasing=way == "up")
    close(fit.predict(d[x]), ref(f"iso.{way}.{x}", len(d)))


# -- loess: lowess, and one weighted regression per point --------------------


@pytest.mark.parametrize("degree", [0, 1])
@pytest.mark.parametrize("key, bw", [("a", 0.3), ("b", 0.6)])
def test_loess_local_fits_match_lowess(key, bw, degree):
    """lowess takes the rows i-k..i+k and divides by 1.0001 times the largest
    distance. A loess with span above 1 uses every row it is given and the
    largest distance times sqrt(span), so it reproduces each local fit."""
    # Six values of x come twice, and a window that ends between the two takes
    # one of them. This is the order Stata's sort left them in; the default
    # sort of numpy orders them differently from one processor to the next.
    order = (
        np.argsort(read("smooth_basis_data.csv")["x"], kind="stable").to_numpy().copy()
    )
    order[[13, 14, 96, 97]] = order[[14, 13, 97, 96]]
    d = read("smooth_basis_data.csv").iloc[order].reset_index(drop=True)
    n = len(d)
    close(d["x"], ref("lowess.x", n))
    k = int((n * bw - 0.5) / 2)
    ours = []
    for i in range(n):
        rows = d.iloc[max(0, i - k) : i + k + 1]
        fit = sp.loess(rows, "y", "x", span=1.0001**2, degree=degree, surface="direct")
        ours.append(fit.predict([d["x"][i]]).iloc[0])
    close(ours, ref(f"lowess.{key}.{degree}", n))


@pytest.mark.parametrize("degree", [1, 2])
def test_loess_nearest_neighbours_match_weighted_regressions(degree):
    d = read("smooth_basis_data.csv")
    fit = sp.loess(d, "y", "x", span=0.5, degree=degree, surface="direct")
    close(fit.predict([0.7, 2.2, 5.1]), ref(f"loess.{degree}", 3))


# -- densities: kdensity, kdens, kcdf ----------------------------------------

AT = -2 + 0.4 * np.arange(11)


def test_npdensity_matches_kdensity_and_kcdf():
    d = read("np_kernel_data.csv")
    fit = sp.npdensity(d, "a", bandwidth=0.45)
    got = fit.predict(pd.DataFrame({"a": AT}), se=True)
    close(got["density"], ref("dens.f", 11))
    close(got["density"], ref("dens.f2", 11))
    close(got["se"], ref("dens.se_jack", 11))
    close(fit.cdf(pd.DataFrame({"a": AT})), ref("dens.F", 11))
    # kdens' plug-in standard error: f R(K)/h in place of the mean of K^2
    f, roughness = got["density"], 1 / (2 * np.sqrt(np.pi))
    close(np.sqrt((f * roughness / 0.45 - f**2) / len(d)), ref("dens.se", 11))


@pytest.mark.parametrize("ours, stata", [("epan", "epan"), ("epanechnikov", "epan2")])
def test_npdensity_epanechnikov_matches_kdensity(ours, stata):
    """Stata's epanechnikov has unit variance (our "epan", as in R np) and its
    epan2 the support [-1, 1] (our "epanechnikov")."""
    d = read("np_kernel_data.csv")
    fit = sp.npdensity(d, "a", bandwidth=0.45, kernel=ours)
    close(fit.predict(pd.DataFrame({"a": AT})), ref(f"dens.{stata}", 11))


@pytest.mark.parametrize("side, b0", [("lo", -0.5), ("hi", 1.2)])
def test_joint_density_matches_kernel_weighted_kdensity(side, b0):
    d = read("np_kernel_data.csv")
    fit = sp.npdensity(d, ["a", "b"], bandwidth=[0.45, 0.7])
    close(fit.predict(pd.DataFrame({"a": AT, "b": b0})), ref(f"joint.{side}", 11))


@pytest.mark.parametrize("side, b0", [("lo", -0.5), ("hi", 1.2)])
def test_npcdensity_matches_kernel_weighted_kdensity(side, b0):
    d = read("np_kernel_data.csv")
    fit = sp.npcdensity(d, "y", "b", bandwidth=[0.6, 0.7])
    new = pd.DataFrame({"y": AT, "b": b0})
    got, cdf = fit.predict(new, se=True), fit.cdf(new, se=True)
    close(got.iloc[:, 0], ref(f"cond.{side}", 11))
    for ours, key in ((got, "condmean"), (cdf, "condcdf")):
        for command, factor in (("_gmm", 1.0), ("", len(d) / (len(d) - 1))):
            stem = f"{key}{command}.{side}"
            b = [S[f"{stem}.{i}.b.1"] for i in range(1, 12)]
            se = [S[f"{stem}.{i}.se.1"] for i in range(1, 12)]
            close(ours.iloc[:, 0], b)
            # the sandwich of gmm; that of mean has the divisor n - 1
            close(ours["se"] * np.sqrt(factor), se)


# -- varying coefficients: vc_reg, vc_preg, vc_predict -----------------------


def test_smooth_coef_matches_vc_preg():
    d = read("np_kernel_data.csv")
    fit = sp.smooth_coef(d, "y", "b", "a", bandwidth=0.6, degree=1)
    close(fit.predict(), ref("vc.fitted", len(d)))
    z = pd.DataFrame({"a": [-0.8, 0.1, 1.3]})
    for name, pos in (("b", 1), ("Intercept", 4)):
        got = fit.curve(name, z)
        for kind in ("local.robust", "full.hc3"):
            close(got["b"], [S[f"vc.{kind}.{j}.b.{pos}"] for j in (1, 2, 3)])
        # leave-one-out errors of the full model are its HC3 standard errors
        close(got["se"], [S[f"vc.full.hc3.{j}.se.{pos}"] for j in (1, 2, 3)])


# -- glm: family(program) and link(program) ----------------------------------

ORDER = ["x1", "x2", "Intercept"]
V15 = dict(bounds=(0, None), default_link="log")


def glm_data():
    d = read("b7_glm_tweedie_data.csv")
    return d.assign(up=d["tw"] + 0.5, cl=np.arange(1, len(d) + 1) % 20)


def check_glm(fit, key):
    close(fit.params[ORDER], ref(f"{key}.b", 3))
    close(fit.std_errors[ORDER], ref(f"{key}.se", 3))
    close(fit.diagnostics["Deviance"], S[f"{key}.deviance"])
    close(fit.diagnostics["Pearson chi2"], S[f"{key}.pearson"])


def test_custom_family_matches_glm_user_family():
    d = glm_data()
    k = dict(data=d, information="expected", tol=1e-13)
    v15 = sp.custom_family(lambda m: m**1.5, **V15)
    check_glm(sp.glm("up ~ x1 + x2", family=v15, link="log", **k), "glm.v15")
    rob = dict(family=v15, link="log", **k)
    check_glm(sp.glm("up ~ x1 + x2", robust="robust", **rob), "glm.v15_rob")
    check_glm(sp.glm("up ~ x1 + x2", cluster="cl", **rob), "glm.v15_cl")
    one = sp.custom_family(lambda m: m**1.5, dispersion=1.0, **V15)
    check_glm(sp.glm("up ~ x1 + x2", family=one, link="log", **k), "glm.v15_one")
    wed = sp.custom_family(
        lambda m: (m * (1 - m)) ** 2, bounds=(0, 1), default_link="logit"
    )
    check_glm(sp.glm("prop ~ x1 + x2", family=wed, **k), "glm.wed")


def test_custom_link_matches_glm_user_link():
    d = glm_data()
    root = sp.custom_link(lambda m: 3 * np.sqrt(m), lambda e: (e / 3) ** 2)
    k = dict(data=d, tol=1e-13)
    pois = dict(family="poisson", link=root, **k)
    fit = sp.glm("wt ~ x1 + x2", information="expected", **pois)
    check_glm(fit, "glm.pois_root")
    fit = sp.glm("wt ~ x1 + x2", **pois)
    check_glm(fit, "glm.pois_root_oim")
    close(fit.diagnostics["Log-Likelihood"], S["glm.pois_root_oim.ll"])
    fit = sp.glm("wt ~ x1 + x2", robust="robust", **pois)
    check_glm(fit, "glm.pois_root_rob")
    v15 = sp.custom_family(lambda m: m**1.5, **V15)
    fit = sp.glm("up ~ x1 + x2", family=v15, link=root, information="expected", **k)
    check_glm(fit, "glm.both")
