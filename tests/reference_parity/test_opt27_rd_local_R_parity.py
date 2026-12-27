"""Cutoffs, kernels and variances of the local-regression and
local-randomization RD functions, against R.

``_fixtures/_generate_opt27_rd_local.R`` writes ``opt27_rd_local_R.json``:
rdhte 0.2.0, rdlocrand 2.0, RDHonest 1.0.1.9000 and rdrobust 4.0.0 where they
have the option, ``lm(weights =)`` with the covariances of ``sandwich``
(3.1.1) where the function is a kernel-weighted regression of its own, and
glmnet 4.1 for the lasso stage. The data are ``rd_closure.csv`` with missing
outcomes, scores and covariates, 13 uneven clusters numbered with gaps, and a
cutoff of 0.1.

Everything is closed form (observed 1e-12 or better), except the selected
bandwidths (rdrobust's selector, 1e-8), the lasso paths (coordinate descent,
1e-8) and the RDHonest criterion (a one-dimensional search, 1e-6).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "opt27_rd_local_R.json").read_text(encoding="utf-8"))
C = 0.1
KERNELS = ["triangular", "uniform", "epanechnikov", "gaussian"]
SHORT = {"epa": "epanechnikov", "epan": "epanechnikov", "uni": "uniform"}
COVS = [f"z{j}" for j in range(1, 9)]


def _data():
    d = pd.read_csv(FX / "rd_closure.csv")
    i = np.arange(1, len(d) + 1)
    d.loc[i % 17 == 0, "y"] = np.nan
    d.loc[i % 41 == 0, "x"] = np.nan
    d.loc[i % 23 == 0, "z1"] = np.nan
    d["g"] = (i * i) % 97 // 8 * 5 + 3
    d["post"] = (i % 3 == 0).astype(int)
    d["m"] = (i * 7) % 5 // 2
    return d


D = _data()


def _close(got, want, rtol=1e-9):
    np.testing.assert_allclose(
        np.asarray(got, dtype=float), np.asarray(want, dtype=float), rtol=rtol
    )


def _z(p):
    """The statistic of a two-sided normal p-value: relative accuracy of a
    p-value of 1e-20 is not a property of either program."""
    return stats.norm.isf(np.asarray(p, dtype=float) / 2)


# --- kernel-weighted regressions ---------------------------------------------
@pytest.mark.parametrize("kernel", KERNELS)
@pytest.mark.parametrize("function", ["rd_multi_score", "multi_score_rd"])
def test_multi_score_kernels(function, kernel):
    ref = R["multi_score"][kernel]
    fit = getattr(sp, function)(
        D,
        y="y2",
        running_vars=["x", "x2"],
        cutoffs=[C, -0.15],
        bandwidth=0.5,
        kernel=kernel,
    )
    _close(
        [fit.boundary_effect, fit.se, fit.boundary_share],
        [ref["effect"], ref["se"], ref["share"]],
    )


@pytest.mark.parametrize("kernel", KERNELS)
def test_interference_kernels(kernel):
    ref = R["interference"][kernel]
    fit = sp.rd_interference(
        D,
        y="y",
        running="x",
        neighbour_running="xn",
        cutoff=C,
        bandwidth=0.5,
        kernel=kernel,
    )
    _close([fit.direct_effect, fit.direct_se], ref["direct"])
    _close([fit.spillover_effect, fit.spillover_se], ref["spillover"])


@pytest.mark.parametrize("cell", sorted(R["kink"]))
def test_kink_unified(cell):
    """The jump and the kink; and the excess mass over a polynomial fitted to
    the bin counts (a StatsPAI measure: the arithmetic is hist() and lm())."""
    ref = R["kink"][cell]
    fit = sp.kink_unified(
        D,
        y="y",
        running="x",
        cutoff=ref["c"],
        bandwidth=ref["h"],
        bin_width=ref["bin_width"],
        polynomial_order=ref["order"],
    )
    _close(
        [fit.rdd_effect, fit.rdd_se, fit.rkd_effect, fit.rkd_se],
        [ref["jump"], ref["se_jump"], ref["kink"], ref["se_kink"]],
    )
    _close(
        [fit.bunching_elasticity, fit.bunching_se],
        [ref["bunching"], ref["se_bunching"]],
    )


@pytest.mark.parametrize("cell", sorted(R["lasso"]))
def test_lasso(cell):
    ref = R["lasso"][cell]
    fit = sp.rd_lasso(
        D,
        y="y",
        x="x",
        c=C,
        covs=COVS,
        h=0.6,
        kernel=ref["kernel"],
        cv_folds=ref["folds"],
    )
    info = fit.model_info
    assert fit.n_obs == ref["n"]
    assert info["selected_covariates"] == ref["selected"]
    _close(
        [info["lasso_alpha_y"], info["lasso_alpha_d"], fit.estimate, fit.se],
        [ref["alpha_y"], ref["alpha_d"], ref["tau"], ref["se"]],
        1e-8,
    )


@pytest.mark.parametrize("cell", sorted(R["diff_in_disc"]))
def test_diff_in_disc(cell):
    ref = R["diff_in_disc"][cell]
    options = dict(
        y="y",
        x="x",
        post="post",
        c=C,
        h=0.5,
        p=ref["p"],
        kernel=ref["kernel"],
        covariates=["z1"] if ref["z"] else None,
    )
    fit = sp.rd_diff_in_disc(D, **options)
    _close([fit.estimate, fit.se], [ref["est"], ref["se"]])
    _close(sp.rd_diff_in_disc(D, cluster="g", **options).se, ref["se_cluster"])


def test_distribution_at_a_cutoff():
    ref = R["distribution"]
    where = dict(running="x", cutoff=C, bandwidth=0.5, quantiles=[0.2, 0.5, 0.9])
    a = sp.rd_distribution(D, "y", n_boot=5, **where)
    b = sp.rd_distributional_design(D, "y", **where)
    _close(a.y_at_quantile, [q["at"] for q in ref])
    _close(a.cdf_effect, [q["jump"] for q in ref])
    _close(a.cdf_se, [q["se"] for q in ref])
    _close(b.rdd_effect, [q["jump"] for q in ref])
    _close(b.rkd_effect, [q["kink"] for q in ref])


def test_extrapolation_at_a_cutoff():
    ref = R["extrapolate"]
    info = sp.rd_extrapolate(D, y="y", x="x", c=C, covs=["z1", "z2"]).model_info
    _close(info["effect_at_covariate_means"]["estimate"], ref["effect"])
    assert [info["n_control"], info["n_treated"]] == ref["n"]
    check = sp.rd_external_validity(D, y="y", x="x", c=C, covs=["z1", "z2"])["ci_test"]
    for tests in (info["conditional_independence_test"], check):
        for side in ("control", "treated"):
            got = tests[f"{side}_side"]
            _close([got["f_stat"], got["p_value"]], ref[side])


# --- local randomization -------------------------------------------------------
@pytest.mark.parametrize("cell", sorted(R["randinf"]))
def test_randinf_with_covariates(cell):
    ref = R["randinf"][cell]
    fit = sp.rdrandinf(
        D,
        y="y",
        x="x",
        c=C,
        wl=-0.15,
        wr=0.4,
        covs=ref["covs"] or None,
        p=ref["p"],
        kernel=SHORT.get(ref["kernel"], ref["kernel"]),
        statistic=ref["statistic"],
        vce="hc2",
        n_perms=20,
    )
    info = fit.model_info["results_by_stat"][ref["statistic"]]
    _close(info["observed_stat"], ref["stat"])
    _close(_z(info["pvalue_asymptotic"]), _z(ref["asy"]))
    if ref["statistic"] == "diffmeans":
        _close(abs(fit.estimate / fit.se), _z(ref["asy"]))


EDGE = json.loads((FX / "opt27_rd_edge_R.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("cell", EDGE["cells"], ids=lambda q: f"{q['kernel']}-{q['p']}")
def test_randinf_units_on_the_ends_of_the_window(cell):
    """Under a triangular or Epanechnikov kernel a unit at the end of the
    window has weight zero, so the fit and its HC2 standard error do not
    depend on it. Ours do not. R's standard error does: it comes from
    sandwich::vcovHC(), which stops short of the zero-weight rows of a
    weighted lm() ("longer object length is not a multiple of shorter object
    length"). Without those rows R prints our number."""
    d = pd.read_csv(FX / "opt27_rd_rd2d_lattice.csv")
    ends = d.x1.isin([-0.5, 0.75])
    assert ends.sum() == EDGE["n_ends"] > 0
    options = dict(wl=-0.5, wr=0.75, p=cell["p"], vce="hc2", n_perms=20)
    options["kernel"] = SHORT.get(cell["kernel"], cell["kernel"])
    ref, plain = cell["with_ends"], cell["without_ends"]
    for rows in (d, d[~ends]):
        fit = sp.rdrandinf(rows, y="y", x="x1", **options)
        _close(fit.estimate, ref["stat"])
        _close(abs(fit.estimate / fit.se), _z(plain["pvalue"]))
    _close(plain["stat"], ref["stat"])
    assert abs(_z(ref["pvalue"]) / _z(plain["pvalue"]) - 1) > 1e-3


def test_randinf_interval_flag():
    # ci=True asks for the default grid: the call without ci=
    where = dict(y="y", x="x", c=C, wl=-0.15, wr=0.4, n_perms=200, seed=3)
    a, b = sp.rdrandinf(D, ci=True, **where), sp.rdrandinf(D, **where)
    assert tuple(a.ci) == tuple(b.ci) and np.isfinite(a.ci).all()
    assert (a.estimate, a.se, a.pvalue) == (b.estimate, b.se, b.pvalue)


def test_sensitivity_at_a_cutoff():
    windows = [q["w"] for q in R["sensitivity"]]
    for name, p in (("means", 0), ("linear", 1)):
        table = sp.rdsensitivity(
            D, y="y", x="x", c=C, wlist=windows, p=p, vce="hc2", n_perms=20
        )
        ref = np.array([q[name] for q in R["sensitivity"]])
        _close(table["estimate"], ref[:, 0])
        _close(abs(table["estimate"] / table["se"]), _z(ref[:, 1]))


@pytest.mark.parametrize("kernel", ["uniform", "triangular"])
@pytest.mark.parametrize("vce", ["hc1", "hc2", "hc3"])
def test_window_selection_variance(vce, kernel):
    ref = R["winselect"][vce][kernel]
    table = sp.rdwinselect(
        D,
        x="x",
        c=C,
        covs=["z1", "z2"],
        wmin=0.1,
        wstep=0.08,
        nwindows=4,
        p=1,
        approx=True,
        vce=vce,
        kernel=kernel,
    )
    _close(table["window_right"] - C, [q["w"] for q in ref])
    assert table[["n_left", "n_right"]].to_numpy().tolist() == [q["n"] for q in ref]
    assert table["variable"].tolist() == [q["variable"] for q in ref]
    _close(_z(table["p_value"]), [q["z"] for q in ref])


# --- sp.rdhte -----------------------------------------------------------------
HTE = {
    "z1": dict(z="z1", h=0.4, b=0.6),
    "m": dict(z="m", h=0.5, b=0.4),
    "q3": dict(z="z1", h=0.4, b=0.7, q=3),
    "epa_hc2": dict(z="z1", h=0.4, b=0.6, kernel="epanechnikov", vce="hc2"),
    "cluster": dict(z="z1", h=0.4, b=0.6, cluster="g"),
}


@pytest.mark.parametrize("cell", sorted(HTE))
def test_rdhte_bias_bandwidth(cell):
    ref = R["rdhte_b"][cell]
    info = sp.rdhte(D, y="y", x="x", c=C, **HTE[cell]).model_info
    _close(info["coef"], ref["coef"])
    _close(info["coef_bc"], ref["bc"])
    _close(info["se_rb"], ref["se"])


BW = {
    "epa": dict(kernel="epanechnikov"),
    "epa_q3": dict(kernel="epanechnikov", q=3),
    "q3": dict(q=3),
    "hc3": dict(vce="hc3"),
    "hc2": dict(vce="hc2"),
    "hc0": dict(vce="hc0"),
    "uni_hc3_two": dict(kernel="uniform", vce="hc3", bwselect="msetwo"),
    "p2_q4": dict(p=2, q=4),
    "cluster_epa": dict(kernel="epanechnikov", cluster="g"),
    "cluster_q3": dict(q=3, cluster="g", bwselect="certwo"),
}


@pytest.mark.parametrize("cell", sorted(BW))
@pytest.mark.parametrize("moderator", ["z1", "group"])
def test_rdbwhte(moderator, cell):
    z = "z1" if moderator == "z1" else "mf"
    out = sp.rdbwhte(
        D.assign(mf=pd.Categorical(D.m)), y="y", x="x", z=z, c=C, **BW[cell]
    )
    if isinstance(out, pd.DataFrame):
        out = out[["h_left", "h_right"]].to_numpy().ravel()
    ref = np.ravel(R["rdbwhte"][moderator][cell])
    _close(np.broadcast_to(np.ravel(out), ref.shape), ref, 1e-8)


def test_rows_with_a_missing_value_are_dropped_and_counted():
    # rd_lasso, rd_forest and rd_boost used to stop inside scikit-learn or
    # LAPACK at the first missing value
    d = D.head(300)
    full = d.dropna(subset=["y", "x", "z1"])
    small = [
        (sp.rd_lasso, {}),
        (sp.rd_forest, dict(n_trees=20)),
        (sp.rd_boost, dict(n_estimators=10)),
    ]
    for function, more in small:
        where = dict(y="y", x="x", c=C, covs=["z1", "z2"], **more)
        with pytest.warns(UserWarning, match="missing or non-finite"):
            got = function(d, h=0.6, **where)
        want = function(full, h=0.6, **where)
        assert got.n_obs == want.n_obs
        _close([got.estimate, got.se], [want.estimate, want.se])
        # the automatic bandwidth was NaN as soon as one outcome was missing
        if function is sp.rd_lasso:  # the three share the rule
            auto = function(d, **where).model_info["bandwidth"]
            kept = d.dropna(subset=["y", "x"])
            known = function(kept, **where).model_info["bandwidth"]
            assert auto == pytest.approx(known, rel=1e-12)


# --- sp.rd_discrete ------------------------------------------------------------
DISCRETE = {
    "mse": dict(M=0.05),
    "flci": dict(M=0.05, opt_criterion="FLCI"),
    "oci": dict(M=0.05, opt_criterion="OCI"),
    "flci_uni": dict(M=0.05, opt_criterion="FLCI", kernel="uniform"),
    "oci_rot": dict(opt_criterion="OCI"),
}


@pytest.mark.parametrize("cell", sorted(DISCRETE))
def test_discrete_criterion(cell):
    ref = R["discrete"][cell]
    a = pd.read_csv(FX / "rd_open_discrete.csv")
    fit = sp.rd_discrete(a, y="y", x="age", c=18, method="bsd", **DISCRETE[cell])
    info = fit.model_info["discrete"]
    _close(
        [fit.estimate, fit.se, info["maximum_bias"], info["bandwidth"], info["M"]],
        [ref[k] for k in ("est", "se", "bias", "h", "M")],
        1e-6,
    )
    _close(fit.ci, [ref["lo"], ref["hi"]], 1e-6)


@pytest.mark.parametrize(
    "options, word",
    [
        (dict(method="bme", opt_criterion="FLCI"), "opt_criterion"),
        (dict(method="bme", kernel="epanechnikov"), "kernel"),
        (dict(method="bsd", order=1), "order"),
    ],
)
def test_discrete_refuses_the_options_of_the_other_class(options, word):
    a = pd.read_csv(FX / "rd_open_discrete.csv")
    with pytest.raises(sp.exceptions.MethodIncompatibility, match=word):
        sp.rd_discrete(a, y="y", x="age", c=18, **options)


@pytest.mark.parametrize("options", [dict(h=0.3), dict(p=2), dict(q=3)])
def test_interference_refuses_network_options_without_a_network(options):
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="neighbors="):
        sp.rd_interference(D, y="y", running="x", neighbour_running="xn", **options)


# --- tables of sp.rdrobust fits --------------------------------------------------
def test_bandwidth_sensitivity_at_a_cutoff():
    table = sp.rdbwsensitivity(D, y="y", x="x", c=C, bw_grid=[0.3, 0.55])
    _close(table["estimate"], [q["bc"] for q in R["bwsens"]])
    _close(table["se"], [q["se_rob"] for q in R["bwsens"]])


def test_robustness_table_with_clusters():
    table = sp.rd_robustness_table(
        D, "y", "x", c=C, cluster="g", vce="hc1", bwselects=["mserd", "certwo"]
    )
    cells = {
        (q["kernel"], q["p"], q["bwselect"]): q
        for by_p in R["robust_table"]
        for by_rule in by_p
        for q in by_rule
    }
    assert len(table) == len(cells) == 12
    for _, row in table.iterrows():
        ref = cells[row["kernel"], row["p"], row["bwselect"]]
        _close(
            row[["estimate_conv", "se_conv", "estimate_rbc", "se_rbc"]],
            [ref["conv"], ref["se_conv"], ref["bc"], ref["se_rob"]],
            1e-8,
        )
