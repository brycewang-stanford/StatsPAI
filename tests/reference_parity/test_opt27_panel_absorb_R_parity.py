"""``sp.hdfe_ols`` / ``sp.absorb_ols`` / ``sp.demean`` on data that hurt.

References: R fixest 0.14.0 (``feols``, ``demean``) and clubSandwich 0.6.2, from
``_fixtures/_generate_opt27_panel_absorb.R``. The panel is unbalanced, with
missing values, two firms of one row (one alone in its region) and a regressor
that is collinear with the others and the firm effects.

What was wrong before these comparisons:

* ``vce='robust'``, ``'CR2'``, ``'CR3'`` and ``'conley'`` inverted the bread with
  the omitted regressor in it: standard errors of 0 or 4e7;
* without fixed effects a collinear regressor was not omitted at all, and the
  coefficients returned were rounding noise;
* a cluster whose only rows were dropped as singletons still counted in the
  degrees of freedom of the p-values and intervals;
* rows of weight zero counted as observations;
* without fixed effects a regressor with mean 1e5 and spread 1 lost its digits.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "opt27_panel_absorb_R.json").read_text(encoding="utf-8"))
FE, ONE = "y ~ x1 + x2 + x3 | firm + year", "y ~ x1 + x2 | firm"
FITS = {
    "iid": (FE, {}, "iid"),
    "robust": (FE, dict(vce="robust"), "hc_robust"),
    "cluster": (FE, dict(vce="cluster region"), "cluster"),
    "firm": (FE, dict(cluster="firm"), "cluster"),
    "twoway": (FE, dict(cluster=["region", "year"]), "multiway_cluster"),
    "w_iid": (FE, dict(weights="w"), "iid"),
    "w_cluster": (FE, dict(weights="w", cluster="region"), "cluster"),
    "w_twoway": (FE, dict(weights="w", cluster=["region", "year"]), None),
    "zero_iid": (ONE, dict(weights="w0"), None),
    "zero_cluster": (ONE, dict(weights="w0", cluster="region"), None),
    "linear_iid": ("y ~ x1 + x2 + x4", {}, None),
    "linear_cluster": ("y ~ x1 + x2 + x4", dict(cluster="region"), None),
    "linear_zero": ("y ~ x1 + x2 + x4", dict(cluster="region", weights="w0"), None),
}


@pytest.fixture(scope="module")
def d():
    return pd.read_csv(FX / "opt27_panel_absorb.csv")


def _same(fit, key, rtol=1e-8):
    ref = pd.DataFrame(R["fits"][key]).set_index("term")
    names = [{"(Intercept)": "_const"}.get(v, v) for v in ref.index]
    np.testing.assert_allclose(fit.params[names], ref["b"], rtol=rtol)
    np.testing.assert_allclose(fit.std_errors[names], ref["se"], rtol=rtol)
    np.testing.assert_allclose(fit.pvalues[names], ref["p"], rtol=rtol)
    assert (fit.n_obs, fit.df_inference) == (ref["n"].iloc[0], ref["df"].iloc[0])
    dropped = [v for v in fit.params.index if v not in names]
    for out in (fit.params, fit.std_errors, fit.pvalues, fit.conf_int_lower):
        assert out[dropped].isna().all()
    return dropped


@pytest.mark.parametrize("key", list(FITS))
def test_fixed_effects_and_their_variances(d, key):
    formula, how, label = FITS[key]
    dropped = _same(sp.hdfe_ols(formula, d, tol=1e-12, **how), key)
    assert dropped == [v for v in ("x3", "x4") if v in formula]
    if label is not None:
        # se_type= is a label that has to agree, never a switch
        _same(sp.hdfe_ols(formula, d, tol=1e-12, se_type=label, **how), key)
        with pytest.raises(sp.MethodIncompatibility, match="se_type"):
            sp.hdfe_ols(formula, d, se_type="conley", **how)


def test_a_regressor_with_a_mean_far_above_its_spread(d):
    """Without fixed effects the raw cross-product left five digits."""
    d = d.assign(far=1e5 + d.e)
    names = ["_const", "x1", "x2", "far"]
    fit = sp.hdfe_ols("y ~ x1 + x2 + far", d)
    np.testing.assert_allclose(fit.params[names], R["far"]["b"], rtol=1e-8)
    np.testing.assert_allclose(fit.std_errors[names], R["far"]["se"], rtol=1e-8)
    fit = sp.hdfe_ols("y ~ x1 + x2 + far", d, cluster="region")
    ref = pd.DataFrame(R["fits"]["far_cluster"]).set_index("term")
    ref = ref.rename(index={"e": "far"}).loc[names[1:]]
    np.testing.assert_allclose(fit.params[ref.index], ref["b"], rtol=1e-8)
    np.testing.assert_allclose(fit.std_errors[ref.index], ref["se"], rtol=1e-8)
    np.testing.assert_allclose(fit.pvalues[ref.index], ref["p"], rtol=1e-8)


@pytest.mark.parametrize("key", ["w_iid", "w_cluster", "zero_cluster"])
def test_weights_as_an_array_and_a_repeated_index(d, key):
    formula, how, _ = FITS[key]
    twice = d.set_index(np.arange(len(d)) // 2)
    how = {**how, "weights": d[how["weights"]].to_numpy()}
    _same(sp.hdfe_ols(formula, twice, tol=1e-12, **how), key)


@pytest.mark.parametrize("solver", ["map", "lsmr", "lsqr"])
@pytest.mark.parametrize("key", ["zero_iid", "zero_cluster", "w_iid", "w_twoway"])
def test_absorb_ols(d, key, solver):
    formula, how, _ = FITS[key]
    x, fe = (v.strip().split(" + ") for v in formula.split("~")[1].split("|"))
    need = d.dropna(subset=["y", "w", *x])
    cl = how.get("cluster")
    cluster = [need[c].to_numpy() for c in np.atleast_1d(cl)] if cl else None
    fit = sp.absorb_ols(
        need.y.to_numpy(),
        need[x].to_numpy(),
        need[fe],
        weights=need[how["weights"]].to_numpy(),
        cluster=cluster,
        solver=solver,
        tol=1e-12,
        return_absorber=True,
    )
    ref = pd.DataFrame(R["fits"][key])
    np.testing.assert_allclose(fit["coef"][:2], ref["b"], rtol=1e-8)
    np.testing.assert_allclose(fit["se"][:2], ref["se"], rtol=1e-8)
    assert fit["n"] == ref["n"].iloc[0]
    # the absorber that comes back reproduces the fit on the full-length data
    ab = fit["absorber"]
    assert len(ab.keep_mask) == len(need) and ab.keep_mask.sum() == fit["n"]
    kept = [j for j in range(len(x)) if j not in fit["omitted"]]
    resid = ab.demean(need.y.to_numpy()) - ab.demean(need[x].to_numpy())[:, kept] @ (
        fit["coef"][kept]
    )
    np.testing.assert_allclose(resid, fit["resid"], atol=1e-10)


@pytest.mark.parametrize("vce", ["CR2", "CR3", "jackknife"])
def test_bias_reduced_variance_without_the_collinear_column(d, vce):
    """x3 is omitted by us; lm() would drop a firm dummy and keep x3."""
    if vce == "CR2":
        fit = sp.hdfe_ols(FE, d, vce=vce, cluster="region", tol=1e-12)
        ref = R["CR2"]
    else:
        fit = sp.hdfe_ols(
            "y ~ x1 + x2 + x3 | firm", d, vce=vce, cluster="year", tol=1e-12
        )
        ref = R["CR3_year"]
    np.testing.assert_allclose(fit.std_errors[["x1", "x2"]], ref, rtol=1e-9)
    assert np.isnan(fit.std_errors["x3"])
    assert sp.hdfe_ols(
        fit.formula, d, vce=vce, cluster=fit.cluster_info["cluster"][0], se_type=vce
    ).std_errors["x1"] == pytest.approx(ref[0], rel=1e-7)


def test_conley_without_the_collinear_column(d):
    """The compared one (test_hdfe_conley_panel_acreg_parity) is unchanged."""
    where = dict(vce="conley", conley_lat="lat", conley_lon="lon", conley_cutoff=150)
    geo = d.assign(lat=35 + d.firm % 7 + d.year / 1e3, lon=-100 + d.firm % 5)
    a = sp.hdfe_ols(FE, geo, tol=1e-12, **where)
    b = sp.hdfe_ols(
        "y ~ x1 + x2 | firm + year", geo, tol=1e-12, se_type="conley", **where
    )
    x = ["x1", "x2"]
    np.testing.assert_allclose(a.std_errors[x], b.std_errors[x], rtol=1e-10)
    np.testing.assert_allclose(a.pvalues[x], b.pvalues[x], rtol=1e-9)
    assert np.isnan(a.std_errors["x3"])


def test_a_region_left_without_rows_cannot_be_the_second_cluster(d):
    two = d[d.region.isin([11, 77])]
    with pytest.raises(sp.DataInsufficient, match="single value"):
        sp.hdfe_ols("y ~ x1 | firm", two, cluster="region")


@pytest.mark.parametrize("solver", ["map", "lsmr", "lsqr"])
@pytest.mark.parametrize("weighted", [False, True])
def test_demean(d, solver, weighted):
    need = d.dropna(subset=["y", "x1", "x2", "w"])
    how = dict(weights=need.w.to_numpy()) if weighted else {}
    got, keep = sp.demean(
        need[["y", "x1"]].to_numpy(),
        need[["firm", "year"]],
        drop_singletons=False,
        solver=solver,
        tol=1e-13,
        **how,
    )
    assert keep.all()
    ref = np.array(R["demean_w" if weighted else "demean"])
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-9)


@pytest.mark.parametrize("solver", ["map", "lsmr", "lsqr"])
def test_an_iteration_limit_does_not_move_the_answer(d, solver):
    """Two sweeps are not enough; the direct solve finishes the columns."""
    need = d.dropna(subset=["y", "x1", "x2", "w"])
    y, x = need.y.to_numpy(), need[["x1", "x2", "x3"]].to_numpy()
    fe = need[["firm", "year"]]
    short = sp.absorb_ols(y, x, fe, solver=solver, tol=1e-12, maxiter=2)
    full = sp.absorb_ols(y, x, fe, solver=solver, tol=1e-12)
    np.testing.assert_allclose(short["coef"], full["coef"], rtol=1e-9)
    np.testing.assert_allclose(short["se"], full["se"], rtol=1e-9)
    a, _ = sp.demean(y, fe, solver=solver, tol=1e-12, maxiter=2)
    b, _ = sp.demean(y, fe, solver=solver, tol=1e-12)
    np.testing.assert_allclose(a, b, atol=1e-10)
    f = "y ~ x1 + x2 | firm + year"
    a, b = (sp.hdfe_ols(f, d, tol=1e-12, maxiter=m) for m in (2, 10_000))
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-9)


@pytest.mark.parametrize("label", ["robust", "hc0", "hc1", "wild", "wild_cluster"])
def test_a_label_never_changes_the_variance(d, label):
    """``se_type=`` repeats what ``vce=`` / ``wild=`` ask for, or is refused."""
    if label.startswith("wild"):
        how = dict(cluster="region", wild=True, wild_n_boot=199, wild_seed=3)
        how = {**how, "vce": "wild"} if label == "wild" else how
    else:
        how = dict(vce=label)
    plain = sp.hdfe_ols(FE, d, **how)
    named = sp.hdfe_ols(FE, d, se_type=label, **how)
    x = ["x1", "x2"]
    np.testing.assert_array_equal(named.std_errors[x], plain.std_errors[x])
    np.testing.assert_array_equal(named.pvalues[x], plain.pvalues[x])
    with pytest.raises(sp.MethodIncompatibility, match="does not describe"):
        sp.hdfe_ols(FE, d, se_type=label)
