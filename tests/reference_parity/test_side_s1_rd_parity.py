"""Regression-discontinuity functions against Stata; R is the first reference.

Fixture: ``side_s1_rd_Stata.json``, written by ``_generate_side_s1_rd.do``
from the data the R tests use: rdrobust 11.1.1 (``rdrobust``, ``rdplot``,
``rdbwselect``), rddensity 3.0, lprobust, rdpower 3.0, rdhte 0.2, rd2d and
rdhonest 0.2.

* StatsPAI's headline RD row is the bias-corrected estimate with the robust
  standard error.
* ``rdhonest`` (Stata, 2022) computes the nearest-neighbour variance with too
  few neighbours for two units at the upper end of each side; RDHonest in R
  does not. ``_stata_nn_se`` repeats that and reproduces its standard error.
* ``rd2d, cluster()`` with the default joint fit chooses its bandwidth as if
  no cluster lay on both sides of the boundary; R and ``sp.rd2d`` keep the
  cross terms. The two agree with ``fitmethod(separate)`` and, for the joint
  fit, at a given bandwidth. ``rd2d_dist, cluster()`` ignores the clusters
  when it chooses the bandwidth, so that case is compared at a given one.
* ``rdplot``: the quantile-spaced bins are cut at Stata's ``pctile`` (mean of
  the two order statistics at a jump) and at R's default quantile in R and
  here; with ``covs()`` Stata's ``rdplot_se_y`` leaves out the residuals.
  Both are shown below.
* After ``bwselect(cerrd)`` and ``kinkunknown(on)``, ``rd2d`` lists other
  bandwidths than the ones its estimates use; those columns are compared with
  R only (``test_rd_open_R_parity.py``).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp

from ._side_s1_util import FIX, close, load

plt = pytest.importorskip("matplotlib.pyplot")

S = load("side_s1_rd_Stata.json")
NAMES = "tau_cl tau_bc se_cl se_rb pv_cl pv_rb lo hi h_l h_r b_l b_r n_l n_r"
COLS = {k: i for i, k in enumerate(NAMES.split())}


def _ref(key, col):
    return S[key][0][COLS[col]]


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(FIX / "rd_closure.csv")


@pytest.fixture(scope="module")
def senate():
    return pd.read_csv(FIX / "rdsenate.csv")


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _table(tab, keys, rtol=1e-6):
    """Rows of rdrobust headlines; limits compared in standard errors."""
    se = np.array([_ref(k, "se_rb") for k in keys])
    close(tab["estimate"], [_ref(k, "tau_bc") for k in keys], rtol=rtol)
    close(tab["se"], se, rtol=rtol)
    close(tab["pvalue"], [_ref(k, "pv_rb") for k in keys], rtol=20 * rtol)
    for ours, theirs in (("ci_lower", "lo"), ("ci_upper", "hi")):
        if ours in tab:
            gap = (tab[ours].to_numpy() - [_ref(k, theirs) for k in keys]) / se
            assert np.max(np.abs(gap)) < rtol


def _headline(res, key, rtol=1e-6):
    close(res.estimate, _ref(key, "tau_bc"), rtol=rtol)
    close(res.se, _ref(key, "se_rb"), rtol=rtol)
    close(res.pvalue, _ref(key, "pv_rb"), rtol=20 * rtol)
    gap = np.subtract(res.ci, [_ref(key, "lo"), _ref(key, "hi")]) / res.se
    assert np.max(np.abs(gap)) < rtol


# -------------------------------------------------------------------- rdplot
PLOTS = {b: dict(binselect=b) for b in "es espr esmv esmvpr qs qspr".split()}
PLOTS.update({b: dict(binselect=b) for b in ("qsmv", "qsmvpr")})
PLOTS["custom"] = dict(kernel="triangular", p=2, h=0.5, nbins=(7, 9))
PLOTS["covs"] = dict(covs=["t"])
PLOTS["covs2"] = dict(covs=["t", "g2"])
PLOTS["covsqs"] = dict(covs=["t"], binselect="qs", nbins=(6, 5))
PLOTS["covsw"] = dict(covs=["t"], weights="wt")
PLOTS["w"] = dict(weights="wt")
PLOTS["senate"] = {}
_BIN_NAMES = ("mean_bin", "mean_x", "mean_y", "se_y", "ci_l", "ci_r")


def _kink():
    d = pd.read_csv(FIX / "rd_iv_kink.csv")
    obs = np.arange(1, len(d) + 1)
    return d.assign(g2=np.cos(obs), wt=1.0 + obs % 3)


def _plot(key, senate, **kw):
    if key == "senate":
        data, y, x = senate, "vote", "margin"
    else:
        data, y, x = _kink(), "y", "x"
    fig, _ = sp.rdplot(data, y=y, x=x, **PLOTS[key], **kw)
    plt.close(fig)
    return fig.rdplot_data


@pytest.mark.parametrize("key", list(PLOTS))
def test_rdplot_matches_rdplot(key, senate):
    """Every column of ``genvars``, missing values included."""
    out = _plot(key, senate, parity="stata")
    for side, name in enumerate(("coef_l", "coef_r")):
        close(out["coef"][:, side], np.array(S[f"plot_{key}_{name}"])[:, 0])
    np.testing.assert_array_equal(out["J"], S[f"plot_{key}_J"][0])
    bins = out["vars_bins"]
    np.testing.assert_array_equal(bins["rdplot_N"], S[f"plot_{key}_N"])
    for name in _BIN_NAMES:
        theirs = np.array(S[f"plot_{key}_{name}"], dtype=float)
        ours = np.asarray(bins[f"rdplot_{name}"], dtype=float)
        gone = np.isnan(theirs)
        np.testing.assert_array_equal(gone, np.isnan(ours))
        np.testing.assert_array_equal(bins["rdplot_N"][gone], 1)
        # rdplot shifts its bin edges by about 1e-8
        close(ours[~gone], theirs[~gone], rtol=2e-8 if name == "mean_bin" else 1e-9)


@pytest.mark.parametrize("key", ["es", "esmvpr", "custom", "w", "senate"])
def test_rdplot_default_differs_in_one_observation_bins_only(key, senate):
    """Evenly spaced bins without covariates: the default (R) has a zero
    standard error where Stata has a missing one, and nothing else."""
    r, stata = _plot(key, senate), _plot(key, senate, parity="stata")
    one = r["vars_bins"]["rdplot_N"] == 1
    assert np.all(r["vars_bins"]["rdplot_se_y"][one] == 0)
    for name, v in r["vars_bins"].items():
        keep = ~one if name[7:] in ("se_y", "ci_l", "ci_r") else slice(None)
        np.testing.assert_array_equal(v[keep], stata["vars_bins"][name][keep])


def test_rdplot_parity_is_checked():
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="parity"):
        sp.rdplot(_kink(), "y", "x", parity="python")
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="clustered"):
        sp.rdplot(_kink(), "y", "x", covs=["t"], cluster="g", parity="stata")


# ------------------------------------------------------- power and sample size
@pytest.mark.parametrize("tau", [1, 3, 5])
def test_rdpower_matches_rdpow(senate, tau):
    res = sp.rdpower(tau=tau, data=senate, y="vote", x="margin")
    close([res.se, res.power], S[f"power_{tau}"][0][:2])


@pytest.mark.parametrize("tau", [1, 3, 5])
def test_rdsampsi_matches_rdsampsi(senate, tau):
    res = sp.rdsampsi(tau=tau, data=senate, y="vote", x="margin")
    assert [res.n_left, res.n_right, res.n_total] == S[f"sampsi_{tau}"][0][:3]


# ------------------------------------------------- one rdrobust call per row
def test_rdbalance_matches_rdrobust(df):
    kw = dict(x="x", covs=["z1", "z2", "z3"])
    _table(sp.rdbalance(df, **kw), [f"balance_{j}" for j in (1, 2, 3)])
    fixed = sp.rdbalance(df, h=0.3, **kw)
    _table(fixed, [f"balance_h_{j}" for j in (1, 2, 3)], rtol=1e-9)


def test_rdbwsensitivity_matches_rdrobust(df):
    grid = [0.15, 0.25, 0.4, 0.6]
    tab = sp.rdbwsensitivity(df, y="y", x="x", bw_grid=grid)
    _table(tab, [f"bw_{i}" for i in range(4)], rtol=1e-9)
    auto = sp.rdbwsensitivity(df, y="y", x="x", n_grid=7)
    keys = [f"bwauto_{i}" for i in range(7)]
    close(auto["bandwidth"], [_ref(k, "h_l") for k in keys])
    _table(auto, keys)


def _worst_case_mse(x, y, M, h):
    """RDHonest's bandwidth criterion at ``h``."""
    from statspai.rd import _rdhonest as eng

    s2, _ = eng._prelim_variance(x, y, 0.0, "triangular")
    w = eng.honest_weights(x, 0.0, h, "triangular")
    return eng.honest_bias(w, x, 0.0, M) ** 2 + np.sum(w**2 * s2)


def _stata_nn_se(x, v, h, J=3, kernel="triangular"):
    """``rdhonest``'s standard error.

    The units ranked second and third from the top of each side (inside the
    bandwidth) use one and two neighbours instead of ``J``; everything else is
    RDHonest's estimator.
    """
    total = 0.0
    for side in (x < 0, x >= 0):
        side = side & (np.abs(x) <= h)
        o = np.argsort(x[side])
        xs, vs = x[side][o], v[side][o]
        m = len(xs)
        u = np.abs(xs) / h
        k = np.maximum(0, 1 - u) if kernel == "triangular" else 1.0 * (u <= 1)
        X = np.column_stack([np.ones(m), xs])
        w = k * (X @ np.linalg.inv((X * k[:, None]).T @ X)[:, 0])
        for i in np.flatnonzero(w):
            r = m - 1 - i
            use = r if 0 < r < J else J
            d = np.abs(xs - xs[i])
            d[i] = np.inf
            near = np.argsort(d)[:use]
            s2 = use / (use + 1) * (vs[i] - vs[near].mean()) ** 2
            total += w[i] ** 2 * s2
    return float(np.sqrt(total))


@pytest.fixture(scope="module")
def summary(df):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.rdsummary(
            df, y="y", x="x", covs=["z1", "z2", "z3"], verbose=False, full=True
        )


def test_rdsummary_matches_the_commands_it_calls(summary):
    _headline(summary["estimate"], "main")
    _table(summary["balance"], [f"balance_{j}" for j in (1, 2, 3)])
    _table(summary["bw_sensitivity"], [f"bwauto_{i}" for i in range(7)])
    dens, power = summary["density_test"], summary["power"]
    close([dens.estimate, dens.pvalue], [S["dens_t"], S["dens_p"]])
    close([power.se, power.power], S["power_closure"][0])
    tab = summary["bandwidth_comparison"].set_index("method")
    assert len(tab) == 10
    for name, row in tab.iterrows():
        close(row[["h_left", "h_right", "b_left", "b_right"]], S[f"bws_{name}"][0])


def test_rdsummary_honest_part_and_rdhonest(summary, df):
    """Same smoothness bound; the bandwidth criterion is flat at its minimum."""
    est, _, bias, _, _, h, M, *_ = S["honest"][0]
    ours = summary["honest_ci"]
    close(ours.model_info["M"], M)
    h_ours = ours.model_info["bandwidth"]
    close(h_ours, h, rtol=2e-6)
    x, y = df["x"].to_numpy(), df["y"].to_numpy()
    ratio = _worst_case_mse(x, y, M, h) / _worst_case_mse(x, y, M, h_ours)
    assert 1 <= ratio < 1 + 1e-9
    at = sp.rd_honest(df, y="y", x="x", M=M, h=h)
    close([at.estimate, at.model_info["bias_bound"]], [est, bias])
    close(_stata_nn_se(x, y, h), S["honest"][0][1])


@pytest.mark.parametrize("key, folds", [("flex_full", 1), ("flex_cf", 5)])
def test_rd_flex_matches_rdrobust_on_residuals(df, key, folds):
    """Linear learner; the ``fold`` column is scikit-learn's own split."""
    from sklearn.linear_model import LinearRegression

    res = sp.rd_flex(
        df,
        y="y",
        x="x",
        W=["z1", "z2", "z3"],
        sklearn_estimator=LinearRegression(),
        n_folds=folds,
        random_state=0,
    )
    _headline(res, key)


@pytest.mark.parametrize(
    "key, kw",
    [
        ("h05", dict(bandwidth=0.5)),
        ("epa", dict(bandwidth=0.4, kernel="epanechnikov")),
    ],
)
def test_rd_distributional_design_matches_rdrobust(df, key, kw):
    """Conventional jump and kink of 1{Y <= y_q}; no standard errors here."""
    res = sp.rd_distributional_design(df, y="y", running="x", **kw)
    jump = [_ref(f"dist_{key}_jump_{q}", "tau_cl") for q in range(5)]
    kink = [_ref(f"dist_{key}_kink_{q}", "tau_cl") for q in range(5)]
    close(res.rdd_effect, jump, rtol=1e-9)
    close(res.rkd_effect, kink, rtol=1e-9)


# ------------------------------------------------------------- extrapolation
@pytest.mark.parametrize("method", ["linear", "weighted", "polynomial"])
def test_rd_multi_extrapolate_matches_rdrobust_then_regress(df, method):
    cuts = [-0.6, -0.3, 0, 0.3, 0.6]
    grid = np.linspace(-0.8, 0.8, 9)
    res = sp.rd_multi_extrapolate(
        df, y="y", x="x", cutoffs=cuts, eval_points=grid, method=method
    )
    cut = res.model_info["cutoff_estimates"]
    close(cut["estimate"], [_ref(f"multi_{i}", "tau_bc") for i in range(5)])
    close(cut["se"], [_ref(f"multi_{i}", "se_rb") for i in range(5)])
    scale = max(abs(cut["estimate"]))
    fit = np.array(S[f"multi_{method}_fit"])
    assert np.max(np.abs(res.detail["cate_extrapolated"] - fit)) < 1e-6 * scale
    close(res.detail["se"], S[f"multi_{method}_se"])
    ate, ate_se = S[f"multi_{method}_ate"][0]
    assert abs(res.estimate - ate) < 1e-6 * scale
    close(res.se, ate_se)


def test_rd_multi_extrapolate_constant_bias_matches_lprobust():
    """Two groups with different cutoffs: four local fits, combined by hand."""
    d = pd.read_csv(FIX / "rd_extrapolate.csv")
    pts = [-0.2, 0, 0.1, 0.3, 0.5]
    res = sp.rd_multi_extrapolate(
        d, y="y", x="x", cutoff_var="cutoff", eval_points=pts, h=0.35
    )
    t, c, low = (np.array(S[f"lp_{k}"]) for k in "tcl")
    C = np.column_stack([np.ones(5), -np.eye(5)])
    det = res.detail
    for tag, est, se, cate, se_name in (
        ("us", 4, 6, "cate_conventional", "se_conventional"),
        ("rb", 5, 7, "cate_extrapolated", "se"),
    ):
        tau = t[:, est] - c[1:, est] - (low[0, est] - c[0, est])
        V = np.array(S[f"lp_t_{tag}"]) + low[0, se] ** 2
        V = V + C @ np.array(S[f"lp_c_{tag}"]) @ C.T
        close(det[cate], tau, rtol=1e-9)
        close(det[se_name], np.sqrt(np.diag(V)), rtol=1e-9)
    close(res.se, np.sqrt(V.mean()), rtol=1e-9)


# ------------------------------------------------------- heterogeneous effects
@pytest.mark.parametrize(
    "key, z, L", [("sub", "zb", [-1.0, 1.0]), ("cont", "z", [1.0, 1.0])]
)
def test_rdhte_lincom_matches_rdhte_lincom(key, z, L):
    d = pd.read_csv(FIX / "rd_iv_hte.csv")
    fit = sp.rdhte(d, y="y", x="x", z=z)
    close(fit.model_info["coef"], S[f"hte_{key}_hat"][0])
    close(fit.model_info["coef_bc"], S[f"hte_{key}_bc"][0])
    close(np.asarray(fit.model_info["vcov"]), S[f"hte_{key}_V"], atol=1e-10)
    out = sp.rdhte_lincom(fit, linfct=L)
    est, p, lo, hi = S[f"lincom_{key}"][0]
    close(np.ravel(out["estimate"])[0], est)
    close(np.ravel(out["ci"]), [lo, hi])
    close(np.ravel(out["pvalue"])[0], p)


# ----------------------------------------------------------- honest intervals
@pytest.mark.parametrize("key, kernel", [("tri", "triangular"), ("uni", "uniform")])
def test_rd_bias_aware_fuzzy_matches_rdhonest(key, kernel):
    d = pd.read_csv(FIX / "rd_iv_frd.csv")
    est, se, bias, lo, hi, h, *_, first = S[f"frd_{key}"][0]
    res = sp.rd_bias_aware_fuzzy(
        d, y="y", x="x", fuzzy="d", M_y=2.0, M_d=0.5, h=0.4, kernel=kernel
    )
    b = res.model_info["bias_aware"]
    ours = b["rdhonest"]
    close([ours["estimate"], ours["maximum.bias"]], [est, bias], rtol=1e-10)
    close(b["delta_d"], first, rtol=1e-10)
    # the neighbour count at the upper end of each side: see _stata_nn_se
    close(ours["std.error"], se, rtol=0.02)
    from statspai.rd._rdhonest import cv_bias

    v = (d["y"] - est * d["d"]).to_numpy() / first
    close(_stata_nn_se(d["x"].to_numpy(), v, h, kernel=kernel), se, rtol=1e-9)
    half = cv_bias(bias / se, 0.05) * se
    close([est - half, est + half], [lo, hi])


def test_rd_bias_aware_fuzzy_rule_of_thumb_bounds():
    d = pd.read_csv(FIX / "rd_iv_frd.csv")
    b = sp.rd_bias_aware_fuzzy(d, y="y", x="x", fuzzy="d").model_info["bias_aware"]
    row = S["frd_default"][0]
    close([b["M_y"], b["M_d"]], row[6:8])
    # the criterion RDHonest minimises is no lower at Stata's bandwidth
    from statspai.rd import _rdhonest as eng
    from statspai.rd.bias_aware import _prelim_cov

    x, Y = d["x"].to_numpy(), d[["y", "d"]].to_numpy(dtype=float)
    low, high, _ = _prelim_cov(x, Y, 0.0, None)

    def mse(h):
        w = eng.honest_weights(x, 0.0, h, "triangular")
        jump = w @ Y
        a = np.array([1.0, -jump[0] / jump[1]])
        var = np.sum(w**2 * np.where(x >= 0, a @ high @ a, a @ low @ a))
        return eng.honest_bias(w, x, 0.0, b["M_y"]) ** 2 + var

    assert 1 <= mse(row[5]) / mse(b["bandwidth"]) < 1 + 1e-9


# ----------------------------------------------------------- boundary designs
B = np.array([[-0.6, -0.18], [-0.3, -0.09], [0, 0], [0.3, 0.09], [0.6, 0.18]])
FITS = {
    "bd_default": dict(),
    "bd_user": dict(h=0.5, p=2, kernel="epa", vce="hc3", fitmethod="separate"),
    "bd_cluster": dict(cluster="g", fitmethod="separate"),
    "bd_cluster_h": dict(cluster="g", h=0.5),
    "bd_deriv": dict(p=2, deriv=(1, 0)),
    "bd_gau": dict(kernel="gau", bwselect="cerrd"),
    "bd_fuzzy": dict(y="yf", fuzzy="takeup"),
    "dist_default": dict(approach="distance"),
    "dist_kink": dict(approach="distance", kink_unknown=True),
    "dist_epa": dict(approach="distance", kernel="epa", bwselect="imsetwo"),
    "dist_cluster": dict(approach="distance", cluster="g", h=0.5),
}


def test_rd2d_dist_bandwidth_ignores_the_clusters():
    np.testing.assert_array_equal(
        np.array(S["dist_cluster_auto"])[:, 10], np.array(S["dist_hc0_auto"])[:, 10]
    )


@pytest.mark.parametrize("key", list(FITS))
def test_rd2d_matches_rd2d(key):
    d = pd.read_csv(FIX / "rd_open_bd.csv")
    kw = {"y": "y", "approach": "location", **FITS[key]}
    res = sp.rd2d(d, x1="x1", x2="x2", treatment="t", eval_points=B, **kw)
    ref, det = np.array(S[key]), res.detail
    bw = ["h01", "h02", "h11", "h12"]
    if kw["approach"] == "distance":
        bw = ["h0", "h1", "h0_rbc", "h1_rbc"]
    names = ["estimate_p", "std_err_p", "estimate_q", "std_err_q", "t_value"]
    names += ["p_value", "ci_lower", "ci_upper", *bw, "n_co", "n_tr"]
    ref = pd.DataFrame(ref[:, 2:], columns=names)
    if key in ("bd_gau", "dist_kink"):
        names = [n for n in names if n not in (bw if key == "bd_gau" else bw[2:])]
    close(det[names], ref[names], rtol=1e-8)
    close(res.model_info["cov_q"], S[f"{key}_V"], rtol=1e-8, atol=1e-12)
    if key == "bd_fuzzy":
        for tag in ("itt", "fs"):
            part = np.array(S[f"bd_fuzzy_{tag}"])
            for j, name in enumerate((f"{tag}_p", f"se_{tag}_p", f"{tag}_q")):
                close(res.model_info[name], part[:, 2 + j], rtol=1e-8)


# ------------------------------------------------- difference in discontinuities
def test_rd_diff_in_disc_matches_R():
    """rdrobust in each period and lm + sandwich on the pooled design."""
    R = load("side_s1_rd_R.json")
    d = pd.read_csv(FIX / "rd_diff_in_disc.csv")
    kw = dict(y="y", x="x", post="post", h=R["h"])
    cl = sp.rd_diff_in_disc(d, cluster="site", **kw)
    assert cl.n_obs == R["N"]
    close([cl.estimate, cl.se], [R["b"], R["se_cluster"]], rtol=1e-10)
    close(sp.rd_diff_in_disc(d, **kw).se, R["se_hc1"], rtol=1e-10)
    disc = cl.detail.set_index("period")["discontinuity"]
    close([disc["pre"], disc["post"]], [R["rd_pre"], R["rd_post"]], rtol=1e-10)
