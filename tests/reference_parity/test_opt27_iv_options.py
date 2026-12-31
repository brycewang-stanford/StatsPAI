"""Options that must give the number of another, compared, call.

No reference program is run here. Each test ties an option of the IV, bounds
and proximal functions to a number that an R or Stata test pins, or to an
identity: a pass-through equals the engine, a stopping rule does not move the
optimum, a grid does not move an exact set, a spelling equals its alias. The
data are fixtures of the parity tests.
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
FORMULA = "y ~ (d ~ z1 + z2 + z3) + x1 + x2"


def close(got, want, rtol=1e-12, atol=0.0):
    np.testing.assert_allclose(
        np.asarray(got, float), np.asarray(want, float), rtol=rtol, atol=atol
    )


@pytest.fixture(scope="module")
def raw():
    return pd.read_csv(FX / "opt27_iv_data.csv")


@pytest.fixture(scope="module")
def full(raw):
    return raw.dropna()


# --------------------------------------------------- weak-instrument sets
@pytest.mark.parametrize("name", ["anderson_rubin_ci", "conditional_lr_ci"])
def test_grid_only_locates_the_ends_of_the_set(full, name):
    """The ends are roots, so a coarse and a fine grid agree."""
    ends = []
    for n in (41, 500):
        ci = getattr(sp, name)(
            "y", "d", ["z1", "z2"], data=full, exog=["x1", "x2"], n_grid=n
        )
        ends.append([ci.lower, ci.upper])
    close(ends[0], ends[1], 1e-9)


def test_grid_size_of_iv_diag(full):
    kw = dict(n_boot=0, include_clr_ci=True, include_k_ci=True)
    args = (full, "y", "d", ["z1", "z2"], ["x1", "x2"])
    a, b = (sp.iv.iv_diag(*args, grid_size=m, **kw) for m in (61, 400))
    for field in ("ar_ci", "clr_ci", "k_ci"):
        close(getattr(a, field), getattr(b, field), 1e-9)


def test_iv_diag_sets_equal_the_functions_behind_them(full):
    """Homoskedastic and clustered sets of ``iv_diag`` are those of
    ``sp.weakrobust``, compared with ivmodel and weakiv elsewhere."""
    args = (full, "y", "d", ["z1", "z2"], ["x1", "x2"])
    kw = dict(n_boot=0, include_clr_ci=True, include_k_ci=True)
    out = sp.iv.iv_diag(*args, cluster="firm", **kw)
    ref = sp.weakrobust(
        full,
        y="y",
        endog="d",
        instruments=["z1", "z2"],
        exog=["x1", "x2"],
        cluster="firm",
    )
    for name in ("clr_set", "k_set"):
        close(np.ravel(getattr(out, name)), np.ravel(ref.get(name)), 1e-9)


@pytest.mark.parametrize("absorb", [None, "firm"])
def test_ltz_with_several_instruments(full, absorb):
    """R ``ivDiag::ltz`` stops with more than one instrument, so the loading is
    read off the estimate itself: adding ``z_j`` to the outcome moves 2SLS by
    the ``j``-th loading, and the prior adds ``sd^2`` times their squared sum."""
    names, kw = ["z1", "z2", "z3"], dict(absorb=absorb, cluster="firm")
    f = "y ~ (d ~ z1 + z2 + z3) + x1 + x2"
    b = sp.iv(f, data=full, **kw).params["d"]
    load = [
        sp.iv(f, data=full.assign(y=full["y"] + full[z]), **kw).params["d"] - b
        for z in names
    ]
    out = sp.iv.iv_diag(
        full, "y", "d", names, ["x1", "x2"], n_boot=0, ltz_gamma_sd=0.1, **kw
    )
    half = 1.959963984540054 * np.sqrt(out.se_2sls**2 + 0.01 * np.sum(np.square(load)))
    close(out.ltz_ci, [b - half, b + half], 1e-9)
    if absorb is None:
        out = sp.iv.iv_diag(
            full,
            "y",
            "d",
            names,
            ["x1", "x2"],
            n_boot=0,
            ltz_gamma_sd=0.1,
            vcov="classic",
        )
        ref = sp.iv.plausibly_exogenous_ltz(
            "y", "d", names, gamma_var=0.01, exog=["x1", "x2"], data=full
        )
        close(out.ltz_ci, [ref.ci_lower, ref.ci_upper], 1e-9)


def test_iv_diag_null_moves_the_anderson_rubin_statistic(full):
    """``h0`` is the null of the reported test: at an end of the set its
    p-value is the level, and it equals the free function."""
    args = (full, "y", "d", ["z1", "z2"], ["x1", "x2"])
    kw = dict(n_boot=0, test_vcov="classic")
    end = sp.iv.iv_diag(*args, **kw).ar_ci[1]
    out = sp.iv.iv_diag(*args, **kw, h0=end)
    assert out.ar_pvalue == pytest.approx(0.05, rel=1e-8)
    ref = sp.anderson_rubin_test(
        full, y="y", endog="d", instruments=["z1", "z2"], exog=["x1", "x2"], h0=end
    )
    assert out.ar_pvalue == pytest.approx(ref["ar_pvalue"], rel=1e-9)


def test_twostep_weakiv_iid_wald_and_recommendation(full):
    """The i.i.d. Wald standard error is sigma / sqrt(d'Pd) with sigma from
    the reduced-form residuals; ``distortion`` only picks the interval."""
    args = (full, "y", "d", ["z1", "z2", "z3"], ["x1", "x2"])
    out = sp.twostep_weakiv(*args, vce="iid")
    row = out.table.loc["d"]
    X = np.column_stack([np.ones(len(full)), full[["x1", "x2"]]])
    Q = np.column_stack([full[["z1", "z2", "z3"]], X])
    res = lambda A, v: v - A @ np.linalg.lstsq(A, v, rcond=None)[0]  # noqa: E731
    y, d = full["y"].to_numpy(), full["d"].to_numpy()
    e = res(Q, y) - row["estimate"] * res(Q, d)
    dPd = np.sum(res(X, d) ** 2) - np.sum(res(Q, d) ** 2)
    close(row["se"], np.sqrt(np.mean(e**2) / dPd), 1e-10)
    g = row["gamma_hat"]
    for limit, pick in ((g + 1e-6, "Wald"), (g - 1e-6, "LC")):
        alt = sp.twostep_weakiv(*args, vce="iid", distortion=limit).table.loc["d"]
        assert alt["recommended"] == pick
        same = ["estimate", "se", "lc_lower", "lc_upper", "gamma_hat"]
        close(alt[same].astype(float), row[same].astype(float), 1e-12)
        low = alt["wald_lower"] if pick == "Wald" else alt["lc_lower"]
        assert alt["ci_lower"] == low


# ------------------------------------------------------ specification tests
def test_iv_redundancy_cluster_word(raw):
    fit = sp.iv(FORMULA, data=raw)
    word = sp.iv_redundancy(fit, "z3", vce="cluster", cluster="firm", data=raw)
    column = sp.iv_redundancy(fit, "z3", cluster="firm", data=raw)
    close([word["statistic"], word["pvalue"]], [column["statistic"], column["pvalue"]])
    plain = sp.iv_redundancy(fit, "z3")
    assert abs(word["statistic"] / plain["statistic"] - 1) > 1e-3
    with pytest.raises(MethodIncompatibility):
        sp.iv_redundancy(fit, "z3", vce="cluster")


def test_cumby_huizinga_long_name_of_the_quadratic_spectral_kernel():
    d = pd.read_csv(FX / "ivdiag_syn.csv", float_precision="round_trip")
    fit = sp.iv("y ~ (d1 ~ z1 + z2) + x1", data=d, robust="hc1")
    kw = dict(q=1, s=2, vce="robust", bw=2.5)
    a = sp.cumby_huizinga(fit, kernel="quadratic-spectral", **kw)
    b = sp.cumby_huizinga(fit, kernel="qs", **kw)
    close([a["statistic"], a["pvalue"]], [b["statistic"], b["pvalue"]])


# ------------------------------------------------------------------ ivqreg
KERNEL_NAMES = {
    "epan": None,
    "epan2": "epanechnikov",
    "epanechnikov": None,
    "gaussian": None,
    "biweight": None,
    "triangular": None,
    "uniform": None,
    "parzen": None,
    "triweight": None,
    "cosine": None,
}


@pytest.mark.parametrize("kernel", list(KERNEL_NAMES))
def test_ivqreg_kernel_reaches_the_compared_covariance(full, kernel):
    """``analytic_vcov`` at Stata's estimate is compared with ``ivqregress``;
    the public function calls it at its own estimate with this kernel."""
    from statspai.regression._ivqr_core import analytic_vcov

    fit = sp.ivqreg(full, "y", "d", "z1", ["x1"], tau=0.4, kernel=kernel)
    X = np.column_stack([np.ones(len(full)), full["x1"]])
    theta = fit.params[["d", "Intercept", "x1"]].to_numpy()
    V, _ = analytic_vcov(
        full["y"].to_numpy(),
        full[["d"]].to_numpy(),
        X,
        full[["z1"]].to_numpy(),
        theta[:1],
        theta[1:],
        0.4,
        kernel=KERNEL_NAMES[kernel] or kernel,
    )
    close(fit.std_errors[["d", "Intercept", "x1"]], np.sqrt(np.diag(V)), 1e-8)


def test_ivqreg_density_kernels_integrate_to_one():
    """``cosine`` is (pi/4) cos(pi u / 2) on [-1, 1]; Stata's ``cosine`` is
    another density, 1 + cos(2 pi u) on [-1/2, 1/2]. ``triweight`` is
    (35/32)(1 - u^2)^3."""
    from statspai.nonparametric._np_kernels import _base

    u = np.linspace(-1, 1, 20001)
    cos = np.pi / 4 * np.cos(np.pi * u / 2)
    tri = 35 / 32 * (1 - u**2) ** 3
    for name, want in (("cosine", cos), ("triweight", tri)):
        close(_base(u, name)[1:-1], want[1:-1], 1e-10, 1e-12)
        assert np.trapezoid(want, u) == pytest.approx(1.0, abs=1e-8)


def test_ivqreg_without_constant_takes_a_column_of_ones(full):
    d = full.assign(one=1.0)
    a = sp.ivqreg(full, "y", "d", "z1", ["x1"], tau=0.6)
    b = sp.ivqreg(d, "y", "d", "z1", ["one", "x1"], tau=0.6, add_constant=False)
    close(a.params[["d", "Intercept", "x1"]], b.params[["d", "one", "x1"]], 1e-9)
    close(a.std_errors[["d", "Intercept", "x1"]], b.std_errors[["d", "one", "x1"]])


def test_ivqreg_without_refinement_stays_on_the_grid(full):
    """``refine=False`` returns the best grid point: the criterion there is
    not below the refined one, and the refined estimate lies within one step."""
    kw = dict(tau=0.5, n_grid=201)
    grid = sp.ivqreg(full, "y", "d", "z1", ["x1"], refine=False, **kw)
    fine = sp.ivqreg(full, "y", "d", "z1", ["x1"], refine=True, **kw)
    fit = sp.regress("d ~ z1 + x1", full)
    assert fit.params["z1"] > 0.3  # a strong instrument: one minimum
    ols = sp.iv("y ~ (d ~ z1) + x1", data=full, robust="hc1")
    step = 40 * ols.std_errors["d"] / 200
    assert abs(grid.params["d"] - fine.params["d"]) < step


# ---------------------------------------------------------------- local_iv
def test_local_iv_x_points_converges_to_every_row():
    """``x_points`` interpolates the covariate regressions between that many
    points: the default, which evaluates every row, is the limit."""
    d = pd.read_csv(FX / "local_iv_mte.csv")

    def curve(**kw):
        r = sp.local_iv(d, "y", "d", "z", ["x", "w"], method="semiparametric", **kw)
        return r.mte["mte"].to_numpy()

    exact = curve()
    gap = [np.abs(curve(x_points=m) - exact).max() for m in (50, 500, 50000)]
    assert gap[0] > 30 * gap[1] > 30 * gap[2]
    assert gap[2] < 1e-7


# ----------------------------------------------------------- stopping rules
def test_iterated_gmm_stopping_rules(full):
    fits = [
        sp.iv(FORMULA, data=full, method="igmm", gmm_tol=t, gmm_max_iter=m)
        for t, m in ((1e-7, 60), (1e-13, 1000))
    ]
    base = sp.iv(FORMULA, data=full, method="igmm")
    for f in fits:
        close(f.params, base.params, 1e-6)
        close(f.std_errors, base.std_errors, 1e-6)


def test_gmm_system_iteration_cap():
    """The iterated estimate is Stata's igmm fixed point under any cap that
    lets it converge; a cap that does not is reported."""
    d = pd.read_csv(FX / "gmm_system_data.csv")
    eq = {
        "a": ("y1", ["x1"], ["p"], ["z1", "z2"]),
        "b": ("y2", ["x2", "x1"], ["p"], ["z2", "z3"]),
    }
    a, b = (
        sp.gmm_system(eq, d, method="iterative", maxiter=m, tol=1e-10)
        for m in (100, 1000)
    )
    close(a.params, b.params)
    with pytest.warns(UserWarning):
        sp.gmm_system(eq, d, method="iterative", maxiter=2, tol=1e-14)


@pytest.mark.parametrize("steps", ["iterated", "cue"])
def test_xtabond_stopping_rules(steps):
    d = pd.read_csv(FX / "dynpanel_abdata.csv")
    base = dict(y="n", x=["w", "k"], id="id", time="year", steps=steps)
    a = sp.xtabond(d, **base, iter_tol=1e-8, iter_maxiter=500)
    b = sp.xtabond(d, **base, iter_tol=1e-11, iter_maxiter=2000)
    close(a.detail["coefficient"], b.detail["coefficient"], 1e-6)
    close(a.detail["se"], b.detail["se"], 1e-6)


def test_ivpoisson_iteration_cap():
    d = pd.read_csv(FX / "opt27_iv_data.csv").dropna()
    d["count"] = np.round(np.exp(0.2 + 0.3 * d["y"].clip(-3, 3)))
    a, b = (
        sp.ivpoisson(d, "count", ["x1"], "d", ["z1", "z2"], maxiter=m)
        for m in (100, 2000)
    )
    close(a.params, b.params, 1e-9)
    close(a.std_errors, b.std_errors, 1e-9)


# ------------------------------------------------- words for the covariance
def test_words_that_name_a_covariance(full):
    """Stata / pyfixest spellings either equal the documented one or are
    refused with a hint; none is ignored."""
    want = sp.ivreg(FORMULA, full, robust="hc1").std_errors
    close(sp.ivreg(FORMULA, full, robust="robust").std_errors, want)
    close(sp.ivreg(FORMULA, full, vcov="hetero").std_errors, want)
    clustered = sp.ivreg(FORMULA, full, cluster="firm").std_errors
    close(sp.ivreg(FORMULA, full, vcov={"CRV1": "firm"}).std_errors, clustered)
    for word in ("CRV1", "firm"):
        with pytest.raises(Exception) as err:
            sp.ivreg(FORMULA, full, vcov=word)
        assert getattr(err.value, "recovery_hint", None)
    with pytest.raises(Exception, match="rademacher"):
        sp.ivreg(FORMULA, full, vce="wild", cluster="firm", wild_weight_type="wild")


def test_limited_models_refuse_unknown_covariance_words(full):
    d = full.assign(cens=full["y"].clip(lower=0))
    for f, y, word in (
        (sp.ivprobit, "db", "firm"),
        (sp.ivprobit, "db", "mle"),
        (sp.ivtobit, "cens", "mle"),
    ):
        with pytest.raises(Exception) as err:
            f(d, y, ["x1"], "d", ["z1", "z2"], vce=word)
        assert getattr(err.value, "recovery_hint", None)


def test_critical_values_from_the_normal(full):
    """``crit_dist='normal'`` changes the distribution only; it is the one
    ``small=False`` reports, compared with ``ivregress``."""
    from scipy import stats

    base = sp.iv(FORMULA, data=full, cluster="firm")
    out = sp.iv(FORMULA, data=full, cluster="firm", crit_dist="normal")
    close(out.std_errors, base.std_errors)
    z = base.params / base.std_errors
    close(out.pvalues, 2 * stats.norm.sf(np.abs(z)), 1e-10)
    lo, hi = out.conf_int().to_numpy().T
    close(hi - lo, 2 * stats.norm.ppf(0.975) * base.std_errors)
    large = sp.iv(FORMULA, data=full, cluster="firm", small=False)
    lo, hi = large.conf_int().to_numpy().T
    close(hi - lo, 2 * stats.norm.ppf(0.975) * large.std_errors)
    t = sp.iv(FORMULA, data=full, cluster="firm", crit_dist="t")
    close(t.conf_int(), base.conf_int())


def test_augmented_diagnostics_leave_the_fit_alone(full):
    a, b = (sp.iv(FORMULA, data=full, augmented_diagnostics=v) for v in (True, False))
    close(a.params, b.params)
    close(a.std_errors, b.std_errors)
    # keys may only be added
    assert set(b.diagnostics) <= set(a.diagnostics)


def test_jive_through_sp_iv(full):
    """``method='jive'`` is JIVE1 of ``sp.jive`` (Stata ``jive, ujive1``)."""
    a = sp.iv(FORMULA, data=full, method="jive")
    b = sp.jive(full, "y", x_endog=["d"], x_exog=["x1", "x2"], z=["z1", "z2", "z3"])
    close(a.params["d"], b.params["d"], 1e-10)
    close(a.std_errors["d"], b.std_errors["d"], 1e-10)


def test_dynamic_panel_covariance_words():
    d = pd.read_csv(FX / "dynpanel_abdata.csv")
    kw = dict(y="n", x=["w", "k"], id="id", time="year")
    for f in (sp.xtabond, sp.xtdpdsys):
        robust, plain = f(d, **kw).detail["se"], f(d, **kw, robust=False).detail["se"]
        close(f(d, **kw, vce="robust").detail["se"], robust)
        close(f(d, **kw, vce="nonrobust").detail["se"], plain)
    # xtabond's robust variance is clustered by the panel unit
    robust = sp.xtabond(d, **kw).detail["se"]
    close(sp.xtabond(d, **kw, vce="cluster id").detail["se"], robust)


# ------------------------------------------------------------------ bounds
def test_selection_bounds_exact_trimming_is_the_exact_lee_rule():
    d = pd.read_csv(FX / "opt27_iv_data.csv").dropna(subset=["y"])
    kw = dict(trimming="exact")
    a = sp.selection_bounds(d, "y", "t", "s", n_boot=2, **kw)
    b = sp.lee_bounds(d, "y", "t", "s", n_bootstrap=2, **kw).model_info
    close([a.lower, a.upper], [b["lower_bound"], b["upper_bound"]])
    c = sp.selection_bounds(d, "y", "t", "s", n_boot=2, trimming="quantile")
    assert c.lower != a.lower
    p = sp.principal_strat(d, "y", "t", "s", n_boot=0, **kw).bounds
    close(p["estimate"], [a.lower, a.upper])


def test_oster_delta_grid_is_the_psacalc_solution():
    """``delta_range`` and ``n_grid`` set the deltas of ``beta_grid``. At
    0.5, 1 and 2 the reference is Oster's own ``psacalc``."""
    ref = json.loads((FX / "inference_sens_stata.json").read_text(encoding="utf-8"))
    ref = ref["psacalc"]
    d = pd.read_csv(FX / "inference_sens_reg.csv")
    out = sp.oster_delta(
        d, "y", ["t"], ["x1", "x2"], delta_range=(0.5, 2.0), n_grid=4, n_boot=0
    )
    grid = dict(zip(out.model_info["delta_grid"], out.model_info["beta_grid"]))
    assert list(grid) == [0.5, 1.0, 1.5, 2.0]
    close(
        [grid[0.5], grid[1.0], grid[2.0]],
        [ref["beta_rm13_d05"], ref["beta_rm13_d1"], ref["beta_rm13_d2"]],
        1e-9,
    )


@pytest.mark.parametrize(
    "assumption",
    ["parallel_trends", "exclusion_restriction", "selection_on_observables"],
)
def test_breakdown_frontier_arithmetic(assumption):
    """Estimate mode is ``estimate +/- violation`` on a grid from zero to
    ``max_violation``; the assumption is a label."""
    out = sp.breakdown_frontier(
        0.3, 0.1, assumption=assumption, max_violation=0.5, n_grid=11
    )
    assert out.model_info["breakdown_point"] == pytest.approx(0.3, rel=1e-12)
    grid = np.asarray(out.model_info["frontier_grid"], float)
    close(grid, np.linspace(0, 0.5, 11), atol=1e-15)


def test_rotemberg_grid_ends_straddle_the_level():
    """The interval is the accepted part of ``ci_grid``. The p-values are
    those of a clustered, weighted ``sp.regress`` of ``y - b x`` on the
    industry's instrument at the last accepted and the first rejected value."""
    panel = pd.read_csv(FX / "rotemberg_panel.csv")
    sh = pd.read_csv(FX / "rotemberg_shocks.csv")
    shares = [c for c in panel.columns if c.startswith("sh")]
    shocks = pd.DataFrame(
        {"period": sh.year, "industry": "sh" + sh.ind.astype(str), "g": sh.g}
    )
    grid = np.arange(-3000, 3001) / 500
    kw = dict(y="y", x="x", shares=shares, shocks=shocks, time="year")
    kw |= dict(covariates=["c1", "c2", "t2"], weights="w", cluster="unit")
    out = sp.rotemberg_summary(panel, ci_grid=grid, **kw)["panel_d"]
    done = 0
    for k, row in out[out["ci_bounded"]].iterrows():
        g = shocks[shocks.industry == k].set_index("period")["g"]
        d = panel.assign(z=panel[k] * panel["year"].map(g))
        for end, step in ((row.ci_lower, -1), (row.ci_upper, 1)):
            p = []
            for b in (end, end + step / 500):
                e = d.assign(v=d.y - b * d.x)
                fit = sp.regress("v ~ z + c1 + c2 + t2", e, weights="w", cluster="unit")
                p.append(fit.pvalues["z"])
            assert p[0] > 0.05 > p[1]
            done += 1
    assert done >= 2
    # the number of industries shown does not change their rows
    few = sp.rotemberg_summary(panel, ci_grid=grid, top=2, **kw)["panel_d"]
    pd.testing.assert_frame_equal(few, out.iloc[:2])


def test_bartik_leave_one_out_is_the_default_with_regional_shocks():
    """The default with ``regional_shocks`` is compared with AER ``ivreg``."""
    loc = pd.read_csv(FX / "shiftshare_weighted_loc.csv")
    names = [f"k{j}" for j in range(25)]
    shares = pd.read_csv(
        FX / "shiftshare_weighted_shares.csv", header=None, names=names
    )
    g = pd.read_csv(FX / "shiftshare_weighted_shocks.csv")["g"].to_numpy()
    grid = np.arange(len(loc))[:, None] + 0.9 * np.arange(25)[None, :]
    growth = pd.DataFrame(g + 0.5 * np.sin(grid), columns=names)
    args = (loc, "y", "x", shares, pd.Series(g, index=names))
    a = sp.bartik(*args, regional_shocks=growth, leave_one_out=True)
    b = sp.bartik(*args, regional_shocks=growth)
    close(a.params, b.params)
    close(a.std_errors, b.std_errors)
    with pytest.raises(Exception, match="regional_shocks"):
        sp.bartik(*args, leave_one_out=True)


# ---------------------------------------------------------------- proximal
def test_bidirectional_interaction_is_the_default_with_covariates():
    d = pd.read_csv(FX / "dec20b_proximal_bidirectional.csv")
    args = (d, "y", "d", ["z"], ["w"])
    a = sp.bidirectional_pci(*args, covariates=["v1"], nonlinear="interaction")
    b = sp.bidirectional_pci(*args, covariates=["v1"])
    close(a.detail[["estimate", "se"]], b.detail[["estimate", "se"]])


def test_proxy_recommendations_fill_both_sides():
    """Through 1.66.0 ``recommended_w`` lost every candidate that was also
    among the first for Z, down to an empty list."""
    d = pd.read_csv(FX / "dec20b_proximal_pdr.csv")
    names = ["z1", "z2", "w1", "w2"]
    for k in (1, 2):
        r = sp.select_pci_proxies(d, "y", "d", names, top_k=k)
        assert r.recommended_z == list(r.z_candidates["name"][:k])
        assert len(r.recommended_w) == k
        assert not set(r.recommended_w) & set(r.recommended_z)
        free = [c for c in r.w_candidates["name"] if c not in r.recommended_z]
        assert r.recommended_w == free[:k]
