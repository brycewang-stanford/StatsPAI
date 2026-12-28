"""Small-sample switches and the extended variances of ``sp.feols``,
``sp.fepois`` and ``sp.feglm`` on data that hurt.

``opt27_fixest.csv`` is an unbalanced firm-year panel with missing values,
singleton firms, eight industries that nest the firms, non-consecutive ids
and a regressor that is an exact combination of two others.

References
----------
* ``opt27_fixest_R.json`` (``_generate_opt27_fixest.R``): fixest 0.14.0,
  every combination of ``ssc(K.adj, K.fixef, G.adj, G.df)`` with iid,
  heteroskedastic, one-way and two-way clustered variances, with and without
  weights, for none, one and two absorbed effects.
* ``opt27_fixest_menu_R.json`` (``_generate_opt27_fixest_menu.R``):
  clubSandwich 0.6.2 for CR2 / CR3, fixest for the spatial errors of the
  Poisson and the logit.
* ``opt27_fepois_dummies_R.json`` (``_generate_opt27_fepois_dummies.R``): R
  ``glm`` with the effects written out as dummies, and sandwich.
* ``opt27_fixest_menu_Stata.csv`` (``_generate_opt27_fixest_menu_Stata.do``):
  ``regress [aw], vce(hc2 clustvar)``, ``acreg``, ``boottest``.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"
GRID = json.loads((FX / "opt27_fixest_R.json").read_text(encoding="utf-8"))["rows"]
DUMMIES = json.loads((FX / "opt27_fepois_dummies_R.json").read_text(encoding="utf-8"))
MENU = json.loads((FX / "opt27_fixest_menu_R.json").read_text(encoding="utf-8"))
STATA = {
    tuple(k.split(",")): float(v)
    for k, v in (
        line.rsplit(",", 1)
        for line in (FX / "opt27_fixest_menu_Stata.csv")
        .read_text(encoding="utf-8")
        .splitlines()[1:]
    )
}
VCOV = {
    "iid": "iid",
    "hetero": "hetero",
    "firm": {"CRV1": "firm"},
    "ind": {"CRV1": "ind"},
    "two": {"CRV1": "firm+year"},
    "two_ind": {"CRV1": "ind+year"},
}
FE = {"none": "", "firm": " | firm", "both": " | firm + year"}
X = ["x1", "x2"]


@pytest.fixture(scope="module")
def d():
    return pd.read_csv(FX / "opt27_fixest.csv")


def close(got, want, tol=1e-6):
    np.testing.assert_allclose(
        np.asarray(got, float), np.asarray(want, float), rtol=tol
    )


CASES = list(dict.fromkeys((r["est"], r["fe"], r["vcov"]) for r in GRID))


@pytest.mark.parametrize("est,fe,vcov", CASES)
def test_every_ssc_switch_matches_fixest(d, est, fe, vcov):
    rows = [r for r in GRID if (r["est"], r["fe"], r["vcov"]) == (est, fe, vcov)]
    assert len(rows) == 2 * 12 * (2 if vcov.startswith("two") else 1)
    y, opts = ("y", {}) if est == "feols" else ("c", dict(iwls_tol=1e-12))
    if est == "fepois":
        opts["iwls_maxiter"] = 100
    for r in rows:
        fit = getattr(sp, est)(
            f"{y} ~ x1 + x2 + x3{FE[fe]}",
            d,
            vcov=VCOV[vcov],
            weights=None if r["w"] == "none" else "w",
            ssc={k: r[k] for k in ("k_adj", "k_fixef", "G_adj", "G_df")},
            **opts,
        )
        names = [n for n in ("Intercept", "x1", "x2") if n in fit.params.index]
        close(fit.params[names], r["coef"], 1e-10)
        # Poisson and two-way fits stop their inner loops at 1e-7 relative
        close(fit.std_errors[names], r["se"])
        z = np.abs(np.asarray(r["coef"]) / np.asarray(r["se"]))
        p = pd.Series(np.asarray(fit.pvalues), index=fit.params.index)[names]
        # d log p = z^2 d log se in the tail: the bound on the standard
        # error, carried over to the p-value
        for got, want, zi in zip(p, r["p"], z):
            assert got == pytest.approx(want, rel=1e-6 * max(1.0, zi**2), abs=1e-300)


@pytest.mark.parametrize("ref", DUMMIES["rows"], ids=lambda r: f"{r['w']}-{r['fe']}")
def test_poisson_standard_errors_belong_to_the_estimate(d, ref):
    """At the default stopping rule. The information and the residualised
    regressors used to be those of the iterate before the last step: 8e-7 off
    here, 1.6e-5 in a robust error on other samples (fixest stops there too,
    so it is not the reference). 1e-8: R's glm keeps the weights of its last
    step but one (observed 4e-9)."""
    data = d.dropna(subset=["c", "x1", "x2", "firm", "ind", "year", "w"])
    for kind, vcov in (
        ("iid", "iid"),
        ("hetero", "hetero"),
        ("firm", {"CRV1": "firm"}),
    ):
        fit = sp.fepois(
            f"c ~ x1 + x2 | {ref['fe']}",
            data,
            vcov=vcov,
            weights=None if ref["w"] == "none" else "w",
            ssc={"k_adj": False, "G_adj": False},
        )
        assert fit.data_info["nobs"] == ref["n"]
        close(fit.params[X], ref["coef"], 1e-9)
        close(fit.std_errors[X], ref[kind], 1e-8)


@pytest.mark.parametrize("w", ["none", "w"])
@pytest.mark.parametrize("fe", ["none", "firm", "year"])
def test_bias_reduced_clusters_with_missing_rows(d, w, fe):
    fml = "y ~ x1 + x2" + ("" if fe == "none" else f" | {fe}")
    kw = dict(cluster="ind", weights=None if w == "none" else "w")
    for kind, ref in MENU["ols"][w].get(fe, {}).items():
        fit = sp.feols(fml, d, vce=kind, **kw)
        close(fit.params[X], ref["coef"], 1e-10)
        close(fit.std_errors[X], ref["se"], 1e-10)
    cr2 = sp.feols(fml, d, vce="CR2", **kw)
    close(cr2.std_errors[X], [STATA["cr2", w, fe, v] for v in X], 1e-10)


@pytest.mark.parametrize("model", ["poisson", "logit"])
def test_glm_bias_reduced_and_spatial_with_missing_rows(d, model):
    if model == "poisson":
        fit = lambda **k: sp.fepois("c ~ x1 + x2", d, **k)  # noqa: E731
    else:
        fit = lambda **k: sp.feglm("b ~ x1 + x2", d, family="logit", **k)  # noqa: E731
    ref = MENU[model]
    for kind in ("CR2", "CR3"):
        close(fit(vce=kind, cluster="ind").std_errors[X], ref[kind], 1e-7)
    out = fit(vce="conley", conley_lat="lat", conley_lon="lon", conley_cutoff=100.0)
    close(out.std_errors[X], ref["conley"], 1e-7)


def test_least_squares_spatial_errors_with_missing_rows_match_acreg(d):
    out = sp.feols(
        "y ~ x1 + x2",
        d,
        vce="conley",
        conley_lat="lat",
        conley_lon="lon",
        conley_cutoff=100.0,
    )
    close(out.std_errors[X], [STATA["conley", "none", "none", v] for v in X], 1e-9)


@pytest.mark.parametrize("fe", ["none", "firm"])
def test_rows_without_a_coordinate_leave_the_fit_as_in_fixest(d, fe):
    """This call was refused. ``acreg`` still stops here."""
    lat = d["lat"].where(np.arange(len(d)) % 9 != 0)
    out = sp.feols(
        "y ~ x1 + x2" + ("" if fe == "none" else " | firm"),
        d.assign(lat=lat),
        vce="conley",
        conley_lat="lat",
        conley_lon="lon",
        conley_cutoff=100.0,
    )
    ref = MENU["missing_lat"][fe]
    assert out.data_info["nobs"] == ref["n"]
    close(out.params[X], ref["coef"][-2:], 1e-10)
    close(out.std_errors[X], ref["se"][-2:], 1e-10)


@pytest.mark.parametrize("model", ["poisson", "logit"])
@pytest.mark.parametrize("weight", ["rademacher", "webb"])
def test_score_bootstrap_without_effects_matches_boottest(d, model, weight):
    """No absorbed effect: the constant is a coefficient and is tested too
    (this raised before). 2^8 Rademacher draws are enumerated; the 6^8 Webb
    draws are sampled by both programs, so there the bound is four standard
    errors of the difference of two simulated p-values."""
    n = 9999 if weight == "rademacher" else 99999
    kw = dict(cluster="ind", vce="wild", wild_reps=n, wild_weight_type=weight, seed=5)
    if model == "poisson":
        fit = sp.fepois("c ~ x1 + x2", d, **kw)
    else:
        fit = sp.feglm("b ~ x1 + x2", d, family="logit", **kw)
    p = pd.Series(np.asarray(fit.pvalues), index=fit.params.index)
    for v, name in (("x1", "x1"), ("x2", "x2"), ("Intercept", "_cons")):
        want = STATA[model, weight, "p", name]
        mc = 4 * np.sqrt(2 * want * (1 - want) / n)
        assert p[v] == pytest.approx(want, abs=1e-12 if weight == "rademacher" else mc)


def test_least_squares_wild_bootstrap_with_missing_rows_matches_boottest(d):
    """The confidence set is where the p-value crosses 5%: the ends are
    checked by the p-values of nearby null values, which boottest prints
    exactly (its own ends are the points where its search stopped)."""
    kw = dict(cluster="ind", vce="wild", wild_reps=9999)
    fit = sp.feols("y ~ x1 + x2 | firm", d, **kw)
    for v in X:
        assert float(fit.pvalues[v]) == STATA["within", "0", "p", v]
        for h in (".1", ".9"):
            inside = fit.conf_int_lower[v] <= float(h) <= fit.conf_int_upper[v]
            assert inside == (STATA["within", h, "p", v] > 0.05)


def test_what_a_variance_does_not_use_is_refused(d):
    """These were ignored: the weights by the CR2 / CR3 / spatial / wild
    variances of ``feglm`` (weighted coefficients beside the standard errors
    of the unweighted fit), ``ssc=`` by CR2 / CR3 / Conley. The wild bootstrap
    keeps the CRV1 standard error, which ``ssc=`` does rescale."""
    where = dict(conley_lat="lat", conley_lon="lon", conley_cutoff=100.0)
    for kind in ("CR2", "CR3", "wild", "conley"):
        kw = where if kind == "conley" else dict(cluster="ind")
        with pytest.raises(MethodIncompatibility, match="weights="):
            sp.feglm("b ~ x1 + x2", d, family="logit", vce=kind, weights="w", **kw)
        if kind == "wild":
            continue
        for f in (sp.feols, sp.fepois):
            with pytest.raises(MethodIncompatibility, match="ssc="):
                f("c ~ x1 + x2 | firm", d, vce=kind, ssc={"k_adj": False}, **kw)
        with pytest.raises(MethodIncompatibility, match="ssc="):
            sp.feglm(
                "b ~ x1 + x2", d, family="logit", vce=kind, ssc={"k_adj": False}, **kw
            )


def test_a_column_named_like_a_function_of_the_formula(d):
    """``C(year)`` does not use a column ``C``: its missing values cost no row.
    The rows are taken out before the CR2 fit, by the names in the formula."""
    fml, kw = "y ~ x1 + x2 + C(year)", dict(vce="CR2", cluster="ind")
    extra = d.assign(C=np.where(np.arange(len(d)) % 5, 1.0, np.nan))
    a, b = sp.feols(fml, d, **kw), sp.feols(fml, extra, **kw)
    assert a.data_info["nobs"] == b.data_info["nobs"]
    pd.testing.assert_series_equal(a.std_errors, b.std_errors)


def test_a_preset_by_name_says_how_to_pass_it(d):
    for f, y in ((sp.feols, "y"), (sp.fepois, "c")):
        with pytest.raises(MethodIncompatibility, match="not a name") as err:
            f(f"{y} ~ x1 + x2 | firm", d, vcov={"CRV1": "ind"}, ssc="areg")
        assert "sp.ssc('areg')" in err.value.recovery_hint
