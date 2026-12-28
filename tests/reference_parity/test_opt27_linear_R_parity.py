"""Options of the linear and quasi-experimental estimators against R and Stata.

One data set (``_fixtures/opt27_linear.csv``) with 30 unequal clusters whose
ids are not consecutive and missing values in the outcome, a covariate, the
group and the weight. References, all from real runs:

* ``_generate_opt27_linear.R``: sandwich, clubSandwich, fixest, AIPW,
  interflex, sensemakr, and weighted regressions composed from base R;
* ``_generate_opt27_linear_Stata.do``: the likelihood models with clusters and
  probability weights, ``nlsur``, ``suest``, ``sureg``, and ``boottest``.

Where nothing else is said the two sides solve the same linear algebra and the
tolerance is ``1e-9``, three orders above what is measured. ``STOP`` is for
iterative fits: neither program's stopping rule goes further.
"""

from __future__ import annotations

import json
import pathlib
import warnings
from typing import Any, Callable, Dict

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

FIX = pathlib.Path(__file__).parent / "_fixtures"
D = pd.read_csv(FIX / "opt27_linear.csv", float_precision="round_trip")
R = json.loads((FIX / "opt27_linear_R.json").read_text(encoding="utf-8"))
STATA = pd.read_csv(FIX / "opt27_linear_Stata.csv", skipinitialspace=True)
X = ["x1", "x2"]
TX = ["t", "x1", "x2"]
EXACT = 1e-9
STOP = 1e-6

_full = D[["y", "x1", "x2"]].notna().all(axis=1)
# the outcomes that the do-file derives from y
M = D.assign(
    tob=D["y"].clip(lower=0),
    frac=1 / (1 + np.exp(-(D["y"] - 1) / 2)),
    lo=np.floor(D["y"]).where(~(D["y"] < -1)),
    hi=(np.floor(D["y"]) + 1).where(~(D["y"] > 3)),
    sub=D["g"] * 10 + (D["block"] > 4),
)


def _close(ours: Any, ref: Any, rtol: float = EXACT, **kw: Any) -> None:
    np.testing.assert_allclose(
        np.asarray(ours, float), np.asarray(ref, float), rtol=rtol, **kw
    )


# --------------------------------------------------------------------------
# sp.ancova / sp.negd: robust=, cluster=, group_value=, a missing group
# --------------------------------------------------------------------------

_TREATED: Dict[str, Any] = {"group_value": "treated"}
GROUPS: Dict[str, Callable[..., Any]] = {
    "ancova": lambda **k: sp.ancova(D, "y", "grp", X, **_TREATED, **k),
    "level_b": lambda **k: sp.ancova(
        D[D["grp"] != "treated"], "y", "grp", X, group_value="b", **k
    ),
    "negd_ancova": lambda **k: sp.negd(
        D, "grp", pre="pre", post="y", covariates=X, **_TREATED, **k
    ),
    "negd_gain": lambda **k: sp.negd(
        D,
        "grp",
        pre="pre",
        post="y",
        covariates=X,
        method="change_score",
        **_TREATED,
        **k,
    ),
}
SINGLE = {w: w for w in ("nonrobust", "hc0", "hc1", "hc2", "hc3", "hc4")}
SINGLE["robust"] = "hc1"
CLUSTERED = {"cr0": "cr0", "cr1": "cr1", "cluster": "cr1", "cr2": "cr2", "cr3": "cr3"}


@pytest.mark.parametrize("word", [*SINGLE, *CLUSTERED])
@pytest.mark.parametrize("model", list(GROUPS))
def test_group_contrast_covariances(model, word):
    ref = R["groups"][model]
    kw = {"cluster": "g"} if word in CLUSTERED else {}
    fit = GROUPS[model](robust=word, **kw)
    _close([fit.estimate, fit.se], ref[{**SINGLE, **CLUSTERED}[word]])
    # rows with no group are in neither group (they were controls before)
    assert fit.n_obs == ref["n"]


@pytest.mark.parametrize(
    "kw",
    [
        {"robust": "jackknife", "cluster": "g"},
        {"robust": "hac"},
        {"robust": "ewc"},
    ],
    ids=lambda k: k["robust"],
)
@pytest.mark.parametrize("model", ["ancova", "negd_ancova"])
def test_group_contrast_passes_the_other_covariances_to_regress(model, kw):
    """The engine is ``sp.regress``, whose jackknife, HAC and EWC are compared
    with R and Stata in ``test_vce_menu_parity.py`` and its neighbours."""
    d = D[D["grp"].notna()].assign(T=lambda q: (q["grp"] == "treated").astype(float))
    rhs = "T + x1 + x2" + (" + pre" if model == "negd_ancova" else "")
    direct = sp.regress(f"y ~ {rhs}", d, **kw)
    fit = GROUPS[model](**kw)
    _close([fit.estimate, fit.se], [direct.params["T"], direct.std_errors["T"]])


@pytest.mark.parametrize("model", ["ancova", "negd_ancova"])
def test_group_contrast_refuses_spatial_errors(model):
    with pytest.raises(sp.MethodIncompatibility, match="conley"):
        GROUPS[model](robust="conley")


def test_group_contrast_wild_bootstrap_is_regress():
    """Same draws from the same generator, so equal and not merely close."""
    np.random.seed(0)
    d = D[D["grp"].notna()].assign(T=lambda q: (q["grp"] == "treated").astype(float))
    direct = sp.regress("y ~ T + x1 + x2", d, robust="wild", cluster="g")
    fit = GROUPS["ancova"](robust="wild", cluster="g")
    assert fit.pvalue == pytest.approx(direct.pvalues["T"], abs=0.02)
    _close([fit.estimate, fit.se], [direct.params["T"], direct.std_errors["T"]])


# --------------------------------------------------------------------------
# sp.regress(vcov=)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("word", ["iid", "HC0", "HC3", "CRV1"])
def test_regress_vcov_spellings(word):
    fit = sp.regress(
        "y ~ t + x1 + x2", D, vcov={"CRV1": "g"} if word == "CRV1" else word
    )
    _close(fit.params, R["vcov"][word][0])
    _close(fit.std_errors, R["vcov"][word][1])


# --------------------------------------------------------------------------
# sp.ipw / sp.aipw: known propensity, cross-fitting
# --------------------------------------------------------------------------


@pytest.mark.parametrize("weights", ["none", "w"])
@pytest.mark.parametrize("estimand", ["ATE", "ATT", "ATC"])
@pytest.mark.parametrize("se", [{"se_method": "sandwich"}, {"vce": "robust"}], ids=str)
def test_ipw_known_propensity_is_a_weighted_regression(estimand, weights, se):
    ref = R["known"][f"{estimand} {weights}"]
    kw = {} if weights == "none" else {"weights": "w"}
    fit = sp.ipw(D, "y", "t", X, estimand=estimand, propensity="p", **se, **kw)
    _close([fit.estimate, fit.se], ref[:2])
    assert fit.n_obs == ref[2]


FOLDS = {"5": (5, 42), "3": (3, 7)}  # number of folds, seed


def test_fold_columns_are_the_draws_of_the_estimators():
    """The fixture carries the folds, so R fits the same nuisance models."""
    n = int(_full.sum())
    for name, (k, seed) in FOLDS.items():
        draws = np.random.default_rng(seed).choice(k, size=n)
        np.testing.assert_array_equal(D.loc[_full, f"f{name}"], draws)
        draws = np.random.RandomState(seed).choice(k, size=n)
        np.testing.assert_array_equal(D.loc[_full, f"r{name}"], draws)


@pytest.mark.parametrize("folds", list(FOLDS))
@pytest.mark.parametrize("known", [False, True], ids=["fitted", "propensity"])
def test_aipw_cross_fitting_matches_the_aipw_package(folds, known):
    k, seed = FOLDS[folds]
    kw = {"propensity": "p"} if known else {}
    fit = sp.aipw(D, "y", "t", X, n_folds=k, seed=seed, trim=0, **kw)
    ref = R["aipw"][("known_" if known else "") + "f" + folds]
    _close([fit.estimate, fit.se], ref[:2])
    # the package multiplies by 1.96, sp by the normal quantile
    z = stats.norm.ppf(0.975)
    _close(np.asarray(fit.ci) - fit.estimate, (np.array(ref[2:4]) - ref[0]) * z / 1.96)


def test_aipw_known_propensity_without_cross_fitting():
    fit = sp.aipw(D, "y", "t", X, propensity="p", cross_fit=False, trim=0)
    _close([fit.estimate, fit.se], R["aipw"]["known"][:2])


def test_aipw_vce_robust_is_the_influence_function():
    """The default, compared with R ``AIPW`` above. Stata's ``teffects aipw,
    vce(robust)`` is ``se_method='sandwich'``, which also carries the error of
    the two fitted models (``test_teffects_design_stata_parity.py``)."""
    fit = sp.aipw(D, "y", "t", X, vce="robust", n_folds=5, seed=42, trim=0)
    _close([fit.estimate, fit.se], R["aipw"]["f5"][:2])


@pytest.mark.parametrize("folds", ["whole", *FOLDS])
def test_ipw_learner_folds(folds):
    """An unpenalised logit as the learner is R's ``glm`` on the same rows."""
    linear_model = pytest.importorskip("sklearn.linear_model")
    logit = linear_model.LogisticRegression(
        C=np.inf, tol=1e-12, max_iter=5000, solver="newton-cholesky"
    )
    if folds == "whole":
        kw: Dict[str, Any] = {"cross_fit": False}
    else:
        kw = {"n_folds": FOLDS[folds][0], "seed": FOLDS[folds][1]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # in-sample scores: said by sp.ipw
        fit = sp.ipw(D, "y", "t", X, ps_learner=logit, n_bootstrap=0, **kw)
    ref = R["ipw"]["whole" if folds == "whole" else f"r{folds}"]
    _close(fit.estimate, ref)


# --------------------------------------------------------------------------
# randomisation tests
# --------------------------------------------------------------------------


@pytest.mark.parametrize("stat", ["ols", "ols_t"])
def test_ri_absorbed_effects_are_fixest_refits(stat):
    """Given assignments: each refit by ``feols(y ~ z + x1 | block)``."""
    ref = R["ri"][stat]
    draws = np.array(ref["draws"])
    perms = np.array(R["ri"]["perms"])
    assert R["ri"]["rows"] == D.loc[_full, "i"].tolist()
    kw = dict(stat=stat, covariates=["x1"], absorb="block", perms=perms)
    full = D[_full]
    fit = sp.ri_test(full, "y", "t", **kw)
    _close(fit["observed"], ref["obs"], rtol=1e-8)  # both sweeps iterate
    for j in range(0, draws.size, 10):  # each assignment as the observed one
        one = sp.ri_test(full.assign(t=perms[:, j]), "y", "t", **kw)
        _close(one["observed"], draws[j], rtol=1e-8, atol=1e-10)
        share = np.mean(np.abs(draws) >= abs(draws[j]) - 1e-9)
        assert one.p_two_sided == pytest.approx(share, abs=1e-12)


def test_ri_interacted_exposure_is_the_clustered_fit():
    """The observed statistic of an exposure that varies by cluster, times a
    column: ``feols(y ~ dose + x1 | block, cluster = ~g)``. The absorbed
    effects count in the small-sample factor (they did not: t was 1% high)."""
    d = D[_full].assign(exposure=np.cos(D["g"]))
    kw = dict(covariates=["x1"], absorb="block", interact="x2", cluster="g")
    ours = [
        sp.ri_test(d, "y", "exposure", stat=s, n_perms=2, seed=0, **kw)["observed"]
        for s in ("ols", "ols_t")
    ]
    _close(ours, R["ri"]["interacted"], rtol=1e-8)


def test_fisher_exact_on_residualised_outcomes():
    """All 792 assignments of twelve rows, ``combn`` in R."""
    d = D[_full].iloc[:12]
    fit = sp.fisher_exact(d, "y", "t", controls=X)
    _close([fit.statistic, fit.p_value, fit.p_one_sided, fit.n_perm], R["fisher"])


def test_ibragimov_mueller_group_size():
    """The groups of eight rows and more; ``t.test`` on their coefficients."""
    q = D.dropna(subset=["y", "x1"])
    kw: Dict[str, Any] = dict(cluster="g", coef="x1", min_group_size=8)
    size = q.groupby("g")["y"].transform("size")
    fit = sp.ibragimov_mueller(q[size >= 8], "y ~ x1", **kw)
    _close([fit.estimate, fit.se, *fit.ci, fit.pvalue], R["im"][:5], rtol=1e-8)
    with pytest.raises(sp.DataInsufficient, match="min_group_size=8"):
        sp.ibragimov_mueller(q, "y ~ x1", **kw)


# --------------------------------------------------------------------------
# sp.pate(trim=), sp.interflex(weights=), sp.spec_curve(y_transforms=)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("trim", ["0", "0.3", "0.45"])
def test_pate_clips_the_participation_probability(trim):
    """Composed in R: ``glm`` for participation, ``pmin`` / ``pmax``, weighted
    means, and ``lm`` for the augmentation."""
    ipw, aipw, clipped = R["pate"][trim]
    for method, ref in (("ipw", ipw), ("aipw", aipw)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # rows dropped for missing values
            fit = sp.pate(
                D[D["s"] == 1],
                D[D["s"] == 0],
                "y",
                "t",
                X,
                method=method,
                trim=float(trim),
                n_boot=2,
                seed=0,
            )
        _close(fit.estimate, ref)
        assert fit.model_info["n_participation_clipped"] == clipped


IFX: Dict[str, Any] = dict(z=["x2"], weights="w", treat_type="discrete")


@pytest.mark.parametrize(
    "estimator,kw", [("binning", {"nbins": 3}), ("linear", {}), ("kernel", {"bw": 1.2})]
)
def test_interflex_weights(estimator, kw):
    """With ``weights`` the density behind the adaptive bandwidth of the kernel
    estimator is weighted too; ``sp`` used the unweighted one (0.5% off at the
    first point of this curve, 80% at the last, where the effect is near 0)."""
    fit = sp.interflex(D, "y", "t", "x1", estimator=estimator, **IFX, **kw)
    ref = np.array(R["interflex"][estimator])
    cols = ["x", "me"] if estimator == "kernel" else ["x", "me", "se"]
    _close(fit.detail[cols], ref[:, : len(cols)])
    if estimator == "linear":  # printed to nine decimals by the package
        _close([fit.estimate, fit.se], R["interflex"]["linear_avg"], rtol=1e-8)


def _local_line(x0: float, density: Any, bw: float = 1.2) -> np.ndarray:
    """Effect at ``x0`` and its slope: the weighted regression of interflex."""
    q = D.dropna(subset=["y", "x1", "x2", "w"])
    at, dens, _ = density
    scale = np.exp(np.mean(np.log(dens[dens > 0])))
    h = bw * np.sqrt(scale / dens[np.argmin(np.abs(at - x0))])
    gap = q["x1"].to_numpy() - x0
    k = stats.norm.pdf(gap / h) * q["w"].to_numpy()
    Z = np.column_stack([q["t"], q["t"] * gap, np.ones(len(q)), gap, q["x2"]])
    r = np.sqrt(k)
    return np.linalg.lstsq(Z * r[:, None], q["y"].to_numpy() * r, rcond=None)[0][:2]


def test_interflex_kernel_average_differs_by_the_interpolation():
    """The curve is the same; its average over the treated is not.

    ``sp`` interpolates the curve between grid points. ``interflex`` follows
    the local line of each of the two nearest grid points to the observation
    and averages the two. Rebuilt here from the same local fits, that gives
    the package's printed average; the two rules differ by 0.1%.
    """
    from statspai.regression.interflex import r_density

    fit = sp.interflex(D, "y", "t", "x1", estimator="kernel", bw=1.2, **IFX)
    q = D.dropna(subset=["y", "x1", "x2", "w"])
    grid = fit.detail["x"].to_numpy()
    density = r_density(q["x1"], weights=q["w"])
    line = np.array([_local_line(x, density) for x in grid])
    _close(line[:, 0], fit.detail["me"])
    x, w = (q.loc[q["t"] == 1, c].to_numpy() for c in ("x1", "w"))
    gap = np.abs(x[:, None] - grid)
    near = np.argsort(gap, axis=1)[:, :2]
    d = np.take_along_axis(gap, near, axis=1)
    at = line[near, 0] + line[near, 1] * (x[:, None] - grid[near])
    theirs = (at[:, 0] * d[:, 1] + at[:, 1] * d[:, 0]) / d.sum(axis=1)
    ref = R["interflex"]["kernel_avg"][0]
    _close(np.average(theirs, weights=w), ref, rtol=1e-8)
    assert 5e-4 < abs(fit.estimate / ref - 1) < 2e-3


def test_spec_curve_outcome_transforms():
    out = sp.spec_curve(
        D.assign(pos=D["pos"]),
        "pos",
        "x1",
        controls=[["x2"]],
        se_types=["hc1"],
        y_transforms={"level": None, "log": np.log, "sqrt": np.sqrt},
    ).results_df
    assert len(out) == 3
    ours = {round(b, 6): (b, s) for b, s in out[["estimate", "se"]].to_numpy()}
    for ref in R["logs"].values():
        _close(ours[round(ref[0], 6)], ref)


# --------------------------------------------------------------------------
# sensitivity
# --------------------------------------------------------------------------


@pytest.mark.parametrize("target", [0.0, 0.25, 0.4, -0.1])
def test_confounding_strength_to_a_target(target):
    """``target_estimate`` moves the line that the adjusted estimates of
    ``sensemakr::ovb_bounds`` are read against, not the estimates."""
    s = R["sense"]
    fit = sp.calibrate_confounding_strength(
        *s["est"],
        observed_r2_outcome=s["r2"][0],
        observed_r2_treatment=s["r2"][1],
        dof=s["dof"],
        target_estimate=target,
        multipliers=s["k"],
    )
    _close(fit.curve["adjusted_estimate"], s["adj"])
    _close(fit.curve["adjusted_ci_low"], s["lo"])
    _close(fit.curve["adjusted_ci_high"], s["hi"])
    reached = [k for k, b in zip(s["k"], s["adj"]) if b <= target]
    assert fit.breakpoint == reached[0]


def test_unified_sensitivity_switches_leave_the_other_blocks_alone():
    fit = sp.regress("y ~ t + x1 + x2", D)
    kw: Dict[str, Any] = dict(
        term="t",
        r2_treated=0.3,
        r2_controlled=0.4,
        beta_uncontrolled=0.7,
        data=D[_full],
        y="y",
        treat="t",
        controls=X,
    )
    full = sp.unified_sensitivity(fit, **kw).to_dict()
    assert "oster" in full and "sensemakr" in full
    for block in ("oster", "sensemakr", "rosenbaum"):
        less = sp.unified_sensitivity(fit, **{f"include_{block}": False}, **kw)
        assert getattr(less, block) is None
        for key, value in less.to_dict().items():
            if key in ("oster", "sensemakr", "rosenbaum", "e_value_point"):
                assert value == full[key]


def test_wilcox_zero_method_drops_the_tied_pairs():
    """``rbounds::psens`` prints four decimals, which agree; to all digits the
    option is the default on the pairs that differ, and the default is
    compared with ``DOS2::senwilcox`` (``test_inference_sens_R_parity.py``)."""
    d = D.loc[_full, "y"].to_numpy()[:60] - 1
    d[::7] = 0
    grid = [1, 1.3, 2, 3]
    a = sp.rosenbaum_gamma(d, 0 * d, gamma_grid=grid, zero_method="wilcox")
    d = d[d != 0]
    b = sp.rosenbaum_gamma(d, 0 * d, gamma_grid=grid)
    _close(a.pvalue_upper, b.pvalue_upper)
    _close(a.pvalue_lower, b.pvalue_lower)


@pytest.mark.parametrize("treated", [1, 2])
def test_weighted_rank_power_long_format(treated):
    """Matrix input is compared with R ``estPower`` in
    ``test_rosenbaum_itos_parity.py``; here the long form, shuffled, and the
    number of leading columns of the matrix that are treated."""
    rng = np.random.default_rng(4)
    wide = rng.normal(size=(60, 5)) + 0.7 * (np.arange(5) < treated)
    long = pd.DataFrame(
        {
            "resp": wide.ravel(),
            "set": np.repeat(np.arange(60) * 3 + 7, 5),
            "arm": np.tile((np.arange(5) < treated).astype(int), 60),
        }
    ).sample(frac=1, random_state=1)
    gammas = [1, 1.5, 2, 3]
    a = sp.weighted_rank_power(wide, gammas, treated=treated)
    b = sp.weighted_rank_power("resp", gammas, data=long, treat="arm", block="set")
    _close(b.power["power"], a.power["power"])
    _close([b.mean, b.variance], [a.mean, a.variance])


WEAK: Dict[str, Any] = dict(y="y", endog="t", instruments=["x1", "z2"], exog=["x2"])


def _weak_data() -> pd.DataFrame:
    noise = np.random.default_rng(0).normal(size=len(D))
    return D.assign(z2=noise + 0.2 * D["t"])[_full]


def test_weak_iv_simulated_clr_law():
    """The exact conditional law is compared with ``ivmodel`` and ``weakiv``
    in ``test_weakiv_stata.py``; the simulated one agrees within four Monte
    Carlo standard errors."""
    d, draws = _weak_data(), 40000
    for h0 in (4.0, 4.6, 7.4):
        p = sp.weakrobust(d, h0=h0, **WEAK).to_dict()["clr_pvalue"]
        sim = sp.weakrobust(
            d,
            h0=h0,
            clr_method="simulate",
            clr_simulations=draws,
            random_state=3,
            **WEAK,
        ).to_dict()["clr_pvalue"]
        assert 1e-3 < p < 0.999
        assert abs(p - sim) <= 4 * np.sqrt(p * (1 - p) / draws)


def test_weak_iv_sets_do_not_depend_on_the_grid():
    """The grid finds the pieces; their ends are roots solved afterwards."""
    d = _weak_data()
    fine, coarse = (
        sp.weakrobust(d, grid_size=n, **WEAK).to_dict() for n in (2001, 101)
    )
    for key in ("clr_set", "k_set"):
        assert len(fine[key]) >= 1
        _close(coarse[key], fine[key], rtol=1e-8)


def test_inverted_wild_interval_does_not_depend_on_the_scan():
    """``grid_size`` and ``grid_span`` lay out the scan; the ends are then
    located exactly. The interval itself is compared with fwildclusterboot in
    ``test_inference_sens_R_parity.py``."""

    def ends(**kw: Any) -> Any:
        d = D.dropna(subset=["y", "x2"]).assign(c=lambda q: q["block"])
        return sp.wild_cluster_ci_inv(
            d, "y", TX, "c", test_var="t", n_boot=999, seed=1, **kw
        )["ci"]

    base = ends()
    for kw in ({"grid_size": 23}, {"grid_size": 301}, {"grid_span": 9.0}):
        _close(ends(**kw), base, 1e-9)


def test_dose_response_curve():
    """R ``lm`` and ``predict``, averaged over the sample."""
    fit = sp.g_computation(
        D[_full],
        "y",
        "cnt",
        X,
        estimand="dose_response",
        treat_values=[0, 1, 3, 6],
        n_boot=2,
        seed=0,
    )
    _close(fit.detail["estimate"], R["dose"])


def test_anova_f_is_the_default_comparison():
    """The default is compared with R in ``test_model_tools_r_parity.py``."""
    fits = [sp.regress(f, D[_full]) for f in ("y ~ t", "y ~ t + x1 + x2")]
    pd.testing.assert_frame_equal(sp.anova(*fits, test="F"), sp.anova(*fits))


def test_suest_vce_robust_is_the_default():
    """The default is compared in ``test_suest_Stata_parity.py``."""
    system = ["y ~ t + x1", "cnt ~ t + x2"]
    a, b = sp.suest(D, system, vce="robust"), sp.suest(D, system)
    pd.testing.assert_frame_equal(a.vcov, b.vcov)


# --------------------------------------------------------------------------
# estat of a VAR and a VECM
# --------------------------------------------------------------------------


def test_estat_varwle_and_vecstable():
    """Stata ``varwle`` and ``vecstable``, through the ``sp.estat`` words."""
    ts = pd.read_csv(FIX / "textbook_ts.csv")
    rows = pd.read_csv(FIX / "textbook_methods_Stata.csv", skipinitialspace=True)
    G = dict(zip(rows.iloc[:, 0], rows.iloc[:, 1].astype(float)))
    fit = sp.var(ts, ["z1", "z2"], lags=2)
    wle = sp.estat(fit, "varwle", print_results=False)["table"]
    chi2 = wle.set_index(["equation", "lag"])["chi2"]
    _close(chi2[("z1", 1)], G["varwle.z1_l1"])
    _close(chi2[("z1", 2)], G["varwle.z1_l2"])
    _close(chi2[("All", 2)], G["varwle.all_l2"])
    vec = sp.vec(ts, ["c1", "c2", "c3"], lags=1, rank=1)
    roots = sp.estat(vec, "vecstable", print_results=False)["table"]["modulus"]
    _close(roots[2], G["vecstable.m3"], rtol=1e-7)  # eigenvalue of a fitted matrix


# --------------------------------------------------------------------------
# likelihood models: clusters, probability weights, missing values
# --------------------------------------------------------------------------

LIKELIHOOD: Dict[str, Callable[..., Any]] = {
    "tobit": lambda **k: sp.tobit(M, "tob", TX, ll=0, **k),
    "intreg": lambda **k: sp.intreg(M[M["y"].notna()], "lo", "hi", TX, **k),
    "truncreg": lambda **k: sp.truncreg(M[M["y"] > 0], "y", TX, ll=0, **k),
    "fracreg": lambda **k: sp.fracreg(M, "frac", TX, **k),
    "betareg": lambda **k: sp.betareg(M, "frac", TX, **k),
    "glm": lambda **k: sp.glm("cnt ~ t + x1 + x2", M, family="poisson", tol=1e-12, **k),
    "glmpow": lambda **k: sp.glm(
        "pos ~ t + x1 + x2", M, family="gamma", link="power(0.5)", tol=1e-13, **k
    ),
}


def _stata(model: str, case: str) -> pd.DataFrame:
    rows = STATA[(STATA["model"] == model) & (STATA["case"] == case)]
    assert len(rows), (model, case)
    return rows.assign(name=rows["term"].str.split(":").str[-1])


@pytest.mark.parametrize(
    "model,case",
    [(m, "cl") for m in LIKELIHOOD] + [(m, "clw") for m in ("tobit", "intreg", "glm")],
)
def test_clustered_likelihood_models_match_stata(model, case):
    ref = _stata(model, case)
    slopes = ref[ref["name"].isin(TX)].set_index("name")
    kw = {"weights": "w"} if case == "clw" else {}
    fit = LIKELIHOOD[model](cluster="g", **kw)
    _close(fit.params[slopes.index], slopes["b"], rtol=STOP)
    _close(fit.std_errors[slopes.index], slopes["se"], rtol=STOP)


@pytest.mark.parametrize("model", ["tobit", "intreg"])
def test_cluster_inside_vce(model):
    a = LIKELIHOOD[model](cluster="g")
    b = LIKELIHOOD[model](vce="cluster g")
    _close(b.std_errors, a.std_errors, rtol=1e-12)


SYSTEM = ["y ~ {a} + {b}*x1", "pos ~ exp({c} + {b}*.3*x1)"]


@pytest.mark.parametrize(
    "case,kw",
    [("cl", {"vce": "cluster", "cluster": "g"}), ("ifgnls", {"method": "ifgnls"})],
)
def test_nlsur_from_other_starting_values(case, kw):
    """Stata starts at b = .5; the answer does not depend on it."""
    ref = _stata("nlsur", case)
    for start in ({"b": 0.5}, {"a": 2.0, "b": 0.1, "c": -1.0}, None):
        fit = sp.nlsur(SYSTEM, M, start=start, **kw)
        _close(fit.params, ref["b"], rtol=STOP)
        _close(fit.std_errors, ref["se"], rtol=STOP)


def test_sureg_iterated_to_the_end():
    system = {"y": ("y", ["t", "x1"]), "cnt": ("cnt", TX)}
    for case, method in (("isure", "iterative"), ("fgls", "fgls")):
        fit = sp.sureg(system, M, method=method, tol=1e-13)
        ref = _stata("sureg", case).set_index("term")
        names = {n: n.replace("Intercept", "_cons") for n in fit.params.index}
        _close(fit.params, ref.loc[list(names.values()), "b"], rtol=1e-8)
        _close(fit.std_errors, ref.loc[list(names.values()), "se"], rtol=1e-8)


# --------------------------------------------------------------------------
# stopping rules: a tight and a loose value end at the same optimum
# --------------------------------------------------------------------------

STOPPING: Dict[str, Callable[..., Any]] = {
    "truncreg": LIKELIHOOD["truncreg"],
    "fracreg": LIKELIHOOD["fracreg"],
    "betareg": LIKELIHOOD["betareg"],
    "gam": lambda **k: sp.gam("cnt ~ s(x1) + x2", M, family="poisson", **k),
    "nls": lambda **k: sp.nls(
        "pos ~ {a} + exp({c} + {b}*x1)", M, start={"a": 0.1, "c": 0.1, "b": 0.1}, **k
    ),
    "nlsur": lambda **k: sp.nlsur(SYSTEM, M, method="ifgnls", **k),
    "sureg": lambda **k: sp.sureg(
        {"y": ("y", ["t", "x1"]), "cnt": ("cnt", TX)}, M, method="iterative", **k
    ),
    "robreg": lambda **k: sp.robreg("y ~ t + x1 + x2", M, **k),
    "fepois": lambda **k: sp.fepois(
        "cnt ~ x1 + x2 | block", M, **{f"iwls_{a}": v for a, v in k.items()}
    ),
}


@pytest.mark.parametrize("model", list(STOPPING))
def test_stopping_rules_do_not_choose_the_answer(model):
    fit = STOPPING[model]
    end = fit(tol=1e-12, maxiter=2000)
    ref = np.r_[end.params, end.std_errors]
    # the default, and a limit far above what is needed; relative to the
    # largest standard error, a coefficient may be near zero
    scale = np.max(np.asarray(end.std_errors, float))
    for kw in ({}, {"maxiter": 5000}):
        other = fit(**kw)
        ours = np.r_[other.params, other.std_errors]
        np.testing.assert_allclose(ours, ref, rtol=1e-6, atol=1e-6 * scale)


@pytest.mark.parametrize("model", ["robreg", "nls", "fepois"])
def test_an_iteration_limit_that_bites_is_reported(model):
    with pytest.warns(Warning, match="(?i)converge|iteration"):
        STOPPING[model](maxiter=1)


def test_robust_search_options_find_the_same_minimum():
    """``n_resample`` and ``n_keep`` size the random search of the S and LTS
    estimates; its minimum is compared with ``robustbase`` elsewhere."""
    s = [
        sp.robreg("y ~ t + x1 + x2", D, **kw).params
        for kw in ({}, {"n_resample": 2000}, {"n_keep": 5}, {"n_keep": 100})
    ]
    lts = [
        sp.ltsreg("y ~ t + x1 + x2", D, **kw).params
        for kw in ({}, {"n_resample": 2000}, {"n_keep": 3}, {"n_keep": 100})
    ]
    for runs in (s, lts):
        for other in runs[1:]:
            _close(other, runs[0], rtol=1e-8)


def test_robreg_lts_is_ltsreg():
    a = sp.robreg("y ~ t + x1 + x2", D, method="lts")
    b = sp.ltsreg("y ~ t + x1 + x2", D, coverage=0.5)
    _close(np.r_[a.params, a.std_errors], np.r_[b.params, b.std_errors], rtol=1e-12)


def test_boxcox_formula_columns_and_bounds():
    """``y=`` / ``x=`` are the formula, and ``bounds`` only fences the search:
    an optimum that lies outside is announced, not returned as the estimate."""
    a = sp.boxcox("pos ~ x1 + x2", D)
    b = sp.boxcox(data=D, y="pos", x=X)
    _close([b.lambda_, *b.ci, b.loglik], [a.lambda_, *a.ci, a.loglik])
    for bounds in ((-1, 1), (-10, 10)):
        c = sp.boxcox("pos ~ x1 + x2", D, bounds=bounds)
        # a maximum is flat: its place is known to the root of the precision
        _close(c.lambda_, a.lambda_, rtol=STOP)
        _close(c.ci, a.ci, rtol=1e-8)
    with pytest.warns(sp.ConvergenceWarning, match="end of bounds"):
        c = sp.boxcox("pos ~ x1 + x2", D, bounds=(0.5, 2))
    assert c.lambda_ == pytest.approx(0.5, abs=1e-5)


def test_trim_and_fill_limit_is_reported():
    rng = np.random.default_rng(0)
    se = rng.uniform(0.1, 0.5, 25)
    effect = 0.3 + se * rng.normal(size=25) + 0.8 * se
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        full = sp.trim_and_fill(effect, se)
        assert sp.trim_and_fill(effect, se, maxiter=5).estimate == full.estimate
    with pytest.warns(sp.ConvergenceWarning, match="did not settle in 1 iter"):
        sp.trim_and_fill(effect, se, maxiter=1)


def test_huber_location_limit():
    y = D["y"].dropna().to_numpy()
    tight = sp.huber_location(y, tol=1e-13)
    # tol is the change of the location in units of the scale
    loose = sp.huber_location(y, max_iter=100000)
    assert abs(loose.mu - tight.mu) < 1e-5
    with pytest.raises(sp.DataInsufficient, match="no convergence"):
        sp.huber_location(y, max_iter=1)


# --------------------------------------------------------------------------
# bootstraps that draw their weights: a screen, not a match
# --------------------------------------------------------------------------

DRAWS = 9999


@pytest.mark.parametrize("weight", ["mammen", "webb"])
def test_wild_weights_agree_with_boottest_within_simulation_error(weight):
    """``boottest`` with 99,999 draws. Four Monte Carlo standard errors."""

    def gap(ours: float, model: str, null: str) -> None:
        rows = STATA[(STATA["model"] == model) & (STATA["case"] == weight)]
        p = float(rows.loc[rows["term"] == null, "b"].iloc[0])
        assert 0.01 < p < 0.99
        se = np.sqrt(p * (1 - p) * (1 / DRAWS + 1 / 99999))
        assert abs(ours - p) <= 4 * se, (model, null, ours, p)

    kw: Dict[str, Any] = dict(n_boot=DRAWS, weight_type=weight, seed=1)
    sub = sp.subcluster_wild_bootstrap(
        D.assign(sub=M["sub"]),
        "y",
        TX,
        "g",
        subcluster="sub",
        test_var="t",
        h0=0.3,
        **kw,
    )
    gap(sub["p_boot"], "wild_sub", ".3")
    iv = sp.ivreg("y ~ (t ~ x1) + x2", data=D, cluster="g")
    for null in ("4.5", "6.5"):
        fit = sp.iv_wild_bootstrap(
            iv, D, "g", "t", beta0=float(null), ci_range=0.0, **kw
        )
        gap(fit["p_boot"], "wild_iv", null)


@pytest.mark.parametrize("weight", ["mammen", "webb"])
def test_inverted_wild_interval_reads_the_p_values_of_boottest(weight):
    """``sp.wild_cluster_ci_inv`` prints no p-value, but ``h0`` is in its
    ``1 - a`` interval exactly when ``p(h0) > a``: the interval holds ``h0``
    at four Monte Carlo standard errors below boottest's p-value (99,999
    draws) and leaves it out at four above."""
    rows = STATA[(STATA["model"] == "wild_ols") & (STATA["case"] == weight)]
    for h0 in ("0", ".3"):
        p = float(rows.loc[rows["term"] == h0, "b"].iloc[0])
        se = np.sqrt(p * (1 - p) * (1 / DRAWS + 1 / 99999))
        if p < 5 * se:  # Webb, h0 = 0: 0.0004, below what the draws resolve
            assert (weight, h0) == ("webb", "0")
            continue
        for alpha, holds in ((p - 4 * se, True), (p + 4 * se, False)):
            lo, hi = sp.wild_cluster_ci_inv(
                D,
                "y",
                TX,
                "g",
                test_var="t",
                n_boot=DRAWS,
                weight_type=weight,
                alpha=alpha,
                seed=1,
            )["ci"]
            assert (lo <= float(h0) <= hi) is holds, (h0, alpha, lo, hi)


# --------------------------------------------------------------------------
# links whose mean can leave the range of the family
# --------------------------------------------------------------------------

_C = D.dropna(subset=["y", "x2"]).assign(bin=lambda d: (d["y"] > 1).astype(float))


def _names(ref: pd.DataFrame) -> list:
    short = ref["term"].str.split(":").str[-1]
    return ["Intercept" if t == "_cons" else t for t in short]


@pytest.mark.parametrize("link", ["identity", "power(1)"])
@pytest.mark.parametrize("family", ["gamma", "inverse_gaussian"])
def test_glm_identity_link_reaches_the_maximum(family, link):
    """The first step leaves the positive half line. The halved step used to
    land beside the edge and the fit stayed there (x1 0.350 for 0.473)."""
    ref = _stata(f"glm_{family.replace('inverse_', 'i')}", "identity")
    fit = sp.glm("pos ~ x1 + x2", _C, family=family, link=link)
    _close(fit.params.to_numpy()[[1, 2, 0]], ref["b"], 1e-7)
    # Stata's default for glm is the observed information, ours here too
    _close(fit.std_errors.to_numpy()[[1, 2, 0]], ref["se"], STOP)
    # crit_dist="normal" is the default; Stata prints z for every family
    for kw in ({}, {"crit_dist": "normal"}):
        fit = sp.glm("pos ~ x1 + x2", _C, family=family, link=link, **kw)
        z = np.abs(np.asarray(fit.params) / np.asarray(fit.std_errors))
        _close(fit.pvalues, 2 * stats.norm.sf(z))


@pytest.mark.parametrize("link", ["log", "identity"])
def test_binomial_risk_ratio_and_risk_difference(link):
    ref = _stata("glm_binomial", link)
    fit = sp.glm("bin ~ t + block", _C, family="binomial", link=link)
    _close(fit.params.to_numpy()[[1, 2, 0]], ref["b"], 1e-7)
    _close(fit.std_errors.to_numpy()[[1, 2, 0]], ref["se"], STOP)
    ref = _stata("glm_binomial_clw", link)
    fit = sp.glm(
        "bin ~ t + block", _C, family="binomial", link=link, weights="w", cluster="g"
    )
    _close(fit.params.to_numpy()[[1, 2, 0]], ref["b"], 1e-7)
    _close(fit.std_errors.to_numpy()[[1, 2, 0]], ref["se"], STOP)


GEE_LINKS = [
    ("gamma", "independent", "pos ~ x1 + x2", "identity"),
    ("gamma", "exchangeable", "pos ~ x1 + x2", "identity"),
    ("binomial", "log", "bin ~ t + block", "log"),
    ("binomial", "identity", "bin ~ t + block", "identity"),
]


@pytest.mark.parametrize("family, case, formula, link", GEE_LINKS)
def test_gee_links_that_can_leave_the_range(family, case, formula, link):
    """sp.gee iterated from the same broken start and returned the numbers
    without a word (x1 = 0 for 0.473, gamma, independence)."""
    ref = _stata(f"gee_{family}", case)
    fit = sp.gee(
        formula,
        _C,
        id="g",
        family=family,
        link=link,
        corstr="independence" if case == "independent" else "exchangeable",
        vce="model",
        dof_correction=False,
        scale=1.0 if family == "binomial" else None,  # xtgee's own rule
    )
    _close(fit.params.to_numpy()[[1, 2, 0]], ref["b"], 1e-7)
    _close(fit.std_errors.to_numpy()[[1, 2, 0]], ref["se"], STOP)


@pytest.mark.parametrize(
    "formula, family, link",
    [
        ("bin ~ x1 + x2", "binomial", "log"),
        ("bin ~ x1 + x2", "binomial", "identity"),
        ("cnt ~ x1 + x2", "poisson", "identity"),
    ],
)
def test_a_maximum_on_the_edge_is_announced(formula, family, link):
    """R's glm reports ``boundary = TRUE`` here and Stata "convergence not
    achieved": no maximum has every fitted mean inside the range."""
    with pytest.warns(sp.exceptions.ConvergenceWarning, match="has no maximum"):
        sp.glm(formula, _C, family=family, link=link)
    with pytest.raises(sp.exceptions.ConvergenceFailure, match="range of the family"):
        sp.gee(formula, _C, id="g", family=family, link=link)
