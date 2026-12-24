"""Regression-discontinuity functions vs Stata, on the bytes R already read.

These functions were compared with R only. Stata side:
``_fixtures/_generate_side_s2_rd_Stata.do`` -- ``rdhte`` / ``rdbwhte``,
``rdbw2d`` / ``rdbw2d_distance``, ``rdhonest`` 0.2, ``rdrobust``,
``rddensity, plot``, ``rdrandinf`` / ``rdsensitivity`` / ``rdrbounds``, and
``regress`` + ``test`` + ``ksmirnov``.

Fixed-bandwidth numbers agree to 1e-9. Where rdrobust selects the bandwidth
the tolerance is 1e-6: StatsPAI follows rdrobust 4.0.0 by default and Stata
runs the 4.1 conventions, whose bandwidths are 8e-8 away.

Three facts about the references:

* Stata ``rdhte, vce(hc0)`` reports its ``vce(hc1)`` numbers (every digit), so
  it is compared with ``vce="hc1"``. R's HC0 is in test_rd_iv_rd_R_parity.py.
* Stata ``rdhonest`` stops its bandwidth search early (1e-6 to 1e-4 from the
  minimum). At its own bandwidth every number agrees; at ours the criterion
  is no larger.
* ``rdhonest`` with its default three neighbours does not average the three
  nearest ones when the score is continuous: its standard error is off by up
  to 0.4 per cent from a brute-force search, which R and StatsPAI match. With
  one neighbour, with ``se_method("EHW")`` and on a discrete score all agree.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

import statspai as sp  # noqa: E402
from statspai.rd import _rdhonest as eng  # noqa: E402

FIX = Path(__file__).parent / "_fixtures"
S = pd.read_csv(
    FIX / "side_s2_rd_Stata.csv",
    index_col="key",
    skipinitialspace=True,
    na_values=".",
)["value"].astype(float)


def data(name):
    return pd.read_csv(FIX / name)


def mat(key):
    """A stored Stata matrix as an array."""
    sub = S[[k for k in S.index if k.startswith(f"{key}[")]]
    ij = np.array([k[len(key) + 1 : -1].split(";") for k in sub.index], int) - 1
    out = np.empty(ij.max(axis=0) + 1)
    out[ij[:, 0], ij[:, 1]] = sub.to_numpy()
    return out


def close(ours, ref, rtol=1e-9, atol=0.0):
    np.testing.assert_allclose(
        np.asarray(ours, float), np.asarray(ref, float), rtol=rtol, atol=atol
    )


def quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


# --------------------------------------------------------------- rdhte, rdbwhte
HTE = {
    "cont_h04_hc1": dict(z="z", h=0.4, vce="hc1"),
    "cont_h04_hc3": dict(z="z", h=0.4),
    "cont_h04_hc0": dict(z="z", h=0.4, vce="hc0"),
    "cont_h04_hc2": dict(z="z", h=0.4, vce="hc2"),
    "cont_default": dict(z="z"),
    "cont_cluster": dict(z="z", cluster="cl"),
    "cont_p2_h05": dict(z="z", p=2, h=0.5),
    "cont_epa_h04": dict(z="z", kernel="epanechnikov", h=0.4),
    "cont_uni_h04": dict(z="z", kernel="uniform", h=0.4),
    "sub_default": dict(z="zb"),
    "sub_h04": dict(z="zb", h=0.4),
}


@pytest.mark.parametrize("key", list(HTE))
def test_rdhte(key):
    kw = dict(HTE[key])
    if key == "cont_h04_hc0":
        for m in ("V", "tau_se"):
            np.testing.assert_array_equal(mat(f"{key}.{m}"), mat(f"cont_h04_hc1.{m}"))
        kw["vce"] = "hc1"
    r = quiet(sp.rdhte, data("rd_iv_hte.csv"), y="y", x="x", **kw)
    mi, tol = r.model_info, 1e-9 if "h04" in key or "h05" in key else 1e-7
    close(mi["coef"], mat(f"{key}.tau_hat").ravel(), tol)
    close(mi["coef_bc"], mat(f"{key}.tau_bc").ravel(), tol)
    close(mi["se_rb"], mat(f"{key}.tau_se").ravel(), tol)
    close(mi["vcov"], mat(f"{key}.V"), tol, atol=1e-14)


def test_rdbwhte():
    d = data("rd_iv_hte.csv")
    h = quiet(sp.rdbwhte, d, y="y", x="x", z="z")
    close([h, h], mat("bwhte.cont")[0])
    hs = quiet(sp.rdbwhte, d, y="y", x="x", z="zb")
    close(hs[["h_left", "h_right"]], mat("bwhte.sub"), 1e-7)


# ---------------------------------------------------------------------- rd2d_bw
B = [[-0.6, -0.18], [-0.3, -0.09], [0, 0], [0.3, 0.09], [0.6, 0.18]]


@pytest.mark.parametrize(
    "key, kw",
    [
        ("BW_loc_default", {}),
        ("BW_loc_certwo_rad", dict(bwselect="certwo", kernel_type="rad")),
        ("BW_loc_fuzzy_itt", dict(y="yf", fuzzy="takeup", bwparam="itt")),
        ("BW_loc_nostd_sep", dict(stdvars=False, fitmethod="separate")),
        ("BW_dist_default", dict(approach="distance")),
        ("BW_dist_certwo", dict(approach="distance", bwselect="certwo")),
        ("BW_dist_cqt", dict(approach="distance", cqt=0.3, kernel="uni")),
    ],
)
def test_rd2d_bw(key, kw):
    kw = {"y": "y", **kw}
    bw = quiet(
        sp.rd2d_bw,
        data("rd_open_bd.csv"),
        x1="x1",
        x2="x2",
        treatment="t",
        eval_points=np.array(B, float),
        **kw,
    )
    cols = ["h0", "h1"] if "dist" in key else ["h01", "h02", "h11", "h12"]
    close(bw[cols], mat(key)[:, 2 : 2 + len(cols)])


# -------------------------------------------- rd_honest, rd_discrete, rd_compare
def check_honest(key, fit):
    """``fit(**kw)`` returns (estimate, se, bias, lower, upper)."""
    h = S[f"{key}.bandwidth"]
    ref = lambda *n: [S[f"{key}.{i}"] for i in n]  # noqa: E731
    got = fit(h=h)
    close([got[0], got[2]], ref("est", "bias"))
    for kw, tag in ((dict(se_method="ehw"), "ehw"), (dict(J=1), "j1")):
        got = fit(h=h, **kw)
        close(got[1], S[f"{key}.{tag}.se"])
        close(got[3:], sorted(ref(f"{tag}.TCiL", f"{tag}.TCiU")))


def criterion(x, y, M, h, kind):
    w = eng.honest_weights(x, 0.0, h)
    s2, _ = eng._prelim_variance(x, y, 0.0, "triangular")
    sd = np.sqrt(np.sum(w**2 * s2))
    bias = eng.honest_bias(w, x, 0.0, M, "H")
    return eng._criterion_value(bias, sd, kind, 0.05, 0.8)


HON = {
    "curved.f1": dict(M=2, h=0.25),
    "curved.f2": dict(M=6, h=0.5),
    "curved.uni": dict(M=3, h=0.25, kernel="uniform"),
    "curved.epa": dict(M=3, h=0.25, kernel="epanechnikov"),
    "curved.mse": dict(M=3),
    "curved.flci": dict(M=3, opt_criterion="FLCI"),
    "curved.oci": dict(M=3, opt_criterion="OCI"),
    "curved.free": {},
    "lee08.f1": dict(M=0.02, h=5),
    "lee08.mse": dict(M=0.02),
    "lee08.flci": dict(M=0.02, opt_criterion="FLCI"),
    "lee08.free": {},
}


@pytest.mark.parametrize("key", list(HON))
def test_rd_honest(key):
    d, kw = data(f"rdhonest_{key.split('.')[0]}.csv"), HON[key]
    own = sp.rd_honest(d, y="y", x="x", **kw).model_info
    close(own["M"], S[f"{key}.M"])

    def fit(**k):
        r = sp.rd_honest(d, y="y", x="x", **{**kw, **k})
        return [r.estimate, r.se, r.model_info["bias_bound"], *r.ci]

    check_honest(key, fit)
    if "h" not in kw:
        h = S[f"{key}.bandwidth"]
        close(own["bandwidth"], h, 1e-4)
        kind = kw.get("opt_criterion", "MSE")
        x, y = d["x"].to_numpy(), d["y"].to_numpy()
        ours, theirs = (
            criterion(x, y, own["M"], v, kind) for v in (own["bandwidth"], h)
        )
        assert ours <= theirs * (1 + 1e-13)


def brute_nn_se(d, h, J):
    """Standard error with the J nearest neighbours found by full search."""
    d = d[d["x"].abs() < h]
    w = eng.honest_weights(d["x"].to_numpy(), 0.0, h)
    v = 0.0
    for side in (d["x"] >= 0, d["x"] < 0):
        x, y, ws = d["x"][side].to_numpy(), d["y"][side].to_numpy(), w[side.to_numpy()]
        for i in range(len(x)):
            gap = np.abs(x - x[i])
            gap[i] = np.inf
            nb = np.argsort(gap)[:J]
            v += ws[i] ** 2 * J / (J + 1) * (y[i] - y[nb].mean()) ** 2
    return np.sqrt(v)


def test_rdhonest_three_neighbours_are_not_the_nearest():
    d = data("rdhonest_curved.csv")
    se3 = brute_nn_se(d, 0.25, 3)
    close(sp.rd_honest(d, y="y", x="x", M=2, h=0.25).se, se3)
    close(brute_nn_se(d, 0.25, 1), S["curved.f1.j1.se"])
    close(S["curved.f1.se"], se3 * 1.0029986, 1e-6)  # Stata's three-neighbour number


@pytest.mark.parametrize(
    "key, kw",
    [
        ("disc.fixed", dict(M=0.05, h=5)),
        ("disc.uni", dict(M=0.05, h=4, kernel="uniform")),
        ("disc.sel", {}),
    ],
)
def test_rd_discrete(key, kw):
    d = data("rd_open_discrete.csv")
    ref = [S[f"{key}.{n}"] for n in ("est", "se", "bias", "bandwidth", "M")]
    if key == "disc.sel":
        own = sp.rd_discrete(d, y="y", x="age", c=18, method="bsd")
        close(own.model_info["discrete"]["bandwidth"], ref[3], 1e-4)
        kw = dict(h=ref[3])
    r = quiet(sp.rd_discrete, d, y="y", x="age", c=18, method="bsd", **kw)
    info = r.model_info["discrete"]
    close([r.estimate, r.se, info["maximum_bias"], info["bandwidth"], info["M"]], ref)
    close(r.ci, sorted([S[f"{key}.TCiL"], S[f"{key}.TCiU"]]))


def test_rd_compare():
    tab = quiet(
        sp.rd_compare,
        data("rd_closure.csv"),
        y="y",
        x="x",
        methods=("rdrobust", "honest"),
    )
    rd = tab.iloc[0]
    close(
        rd[["estimate", "se", "pvalue", "ci_lower", "ci_upper"]],
        [
            S[f"main.{n}"]
            for n in ("tau_bc", "se_tau_rb", "pv_rb", "ci_l_rb", "ci_r_rb")
        ],
        1e-6,
    )

    def fit(**k):
        t = sp.rd_compare(
            data("rd_closure.csv"),
            y="y",
            x="x",
            methods=("honest",),
            method_kwargs={"honest": k},
        )
        r = t.iloc[0]
        assert r["status"] == "ok"
        return [r["estimate"], r["se"], S["honest.bias"], r["ci_lower"], r["ci_upper"]]

    check_honest("honest", fit)


# --------------------------------------------- rd_robustness_table, rdplacebo
def test_rd_robustness_table():
    d = data("rd_closure.csv")
    tab = quiet(
        sp.rd_robustness_table,
        d,
        y="y",
        x="x",
        kernels=("triangular", "epanechnikov", "uniform"),
        bwselects=("mserd", "msetwo", "cerrd"),
        polynomials=(1, 2),
        donuts=(0.0, 0.05),
    )
    assert len(tab) == 36
    names = {
        "estimate_conv": "tau_cl",
        "se_conv": "se_tau_cl",
        "pvalue_conv": "pv_cl",
        "ci_conv_lo": "ci_l_cl",
        "ci_conv_hi": "ci_r_cl",
        "estimate_rbc": "tau_bc",
        "se_rbc": "se_tau_rb",
        "pvalue_rbc": "pv_rb",
        "ci_rbc_lo": "ci_l_rb",
        "ci_rbc_hi": "ci_r_rb",
        "n_left": "N_l",
        "n_right": "N_r",
        "n_eff_left": "N_h_l",
        "n_eff_right": "N_h_r",
    }
    for _, row in tab.iterrows():
        k = f"rob.{row['kernel'][:3]}.{row['bwselect']}.{row['p']}.{row['donut']:g}"
        h = row["h"] if isinstance(row["h"], tuple) else (row["h"],) * 2
        close(h, [S[f"{k}.h_l"], S[f"{k}.h_r"]], 1e-6)
        for ours, ref in names.items():
            # a limit can be near zero: its error is read against the SE
            tol = 1e-6 * row["se_conv"] if ours.startswith("ci_") else 0.0
            close(row[ours], S[f"{k}.{ref}"], 1e-6, atol=tol)


def test_rd_robustness_table_covariates():
    row = quiet(
        sp.rd_robustness_table,
        data("rd_closure.csv"),
        y="y",
        x="x",
        kernels=("triangular",),
        bwselects=("mserd",),
        polynomials=(1,),
        covs=["z1", "z2"],
        vce="hc1",
    ).iloc[0]
    close(
        row[["estimate_conv", "se_conv", "estimate_rbc", "se_rbc"]],
        [S[f"rob.covs.{n}"] for n in ("tau_cl", "se_tau_cl", "tau_bc", "se_tau_rb")],
        1e-6,
    )


def test_rdplacebo():
    cuts = [-0.5, -0.25, 0.25, 0.5]
    tab = quiet(
        sp.rdplacebo, data("rd_closure.csv"), y="y", x="x", placebo_cutoffs=cuts
    )
    tab = tab[~tab["is_true_cutoff"]]
    for (_, row), c in zip(tab.iterrows(), cuts):
        close(
            row[["estimate", "se", "pvalue", "ci_lower", "ci_upper"]],
            [
                S[f"plc.{c:g}.{n}"]
                for n in ("tau_bc", "se_tau_rb", "pv_rb", "ci_l_rb", "ci_r_rb")
            ],
            1e-6,
        )


# --------------------------------------------------------- rd_external_validity
def test_rd_external_validity():
    """Everything but the KS p-value: the local sample is part of the target,
    and Stata's exact p-value conditions on those ties (R's tie-free
    ``psmirnov`` is matched in test_rd_closure_rdrobust_R_parity.py)."""
    r = quiet(
        sp.rd_external_validity, data("rd_closure.csv"), y="y", x="x", covs=["z1", "z2"]
    )
    for side in ("control", "treated"):
        got = r["ci_test"][f"{side}_side"]
        close([got["f_stat"], got["p_value"]], [S[f"ext.{side}.F"], S[f"ext.{side}.p"]])
    assert r["overlap"]["n_local"] == S["ext.n1"]
    for z in ("z1", "z2"):
        g = r["overlap"]["covariate_diagnostics"][z]
        close(
            [g["std_mean_diff"], g["local_mean"], g["target_mean"]],
            [S[f"ext.{z}.{n}"] for n in ("smd", "local", "target")],
        )
        close(g["ks_statistic"], S[f"ext.{z}.ks.D"])


# --------------------------------------------------------------- rdplotdensity
@pytest.mark.parametrize(
    "key, name, col",
    [("dens.x", "rd_iv_density.csv", "x"), ("dens.senate", "rdsenate.csv", "margin")],
)
def test_rdplotdensity(key, name, col):
    fig, _ = quiet(sp.rdplotdensity, data(name), x=col, n_grid=10)
    out = fig.rdplotdensity_data
    plt.close(fig)
    ref = pd.DataFrame(
        {
            c: [S[f"{key}._t_{c}[{i}]"] for i in range(1, 21)]
            for c in ("grid", "bw", "f", "cil", "cir", "group")
        }
    )
    for side, g in (("Estl", 0), ("Estr", 1)):
        r = ref[ref["group"] == g].reset_index(drop=True)
        est = out[side]
        close(est["grid"], r["grid"])
        close(est["bw"], r["bw"])
        close(est["f_p"], r["f"])
        half = 1.959963984540054 * est["se_q"]
        close(est["f_q"] - half, r["cil"])
        close(est["f_q"] + half, r["cir"])


# ------------------------------------------------------ rdsensitivity, rdrbounds
def mc_close(ours, theirs, reps=4000):
    """Within 4 pooled binomial standard errors; both sides draw at random."""
    p = max((ours + theirs) / 2, 1.0 / reps)
    assert abs(ours - theirs) <= 4 * np.sqrt(2 * p * (1 - p) / reps), (ours, theirs)


def test_rdsensitivity():
    w = [0.1, 0.15, 0.25, 0.4]
    out = sp.rdsensitivity(
        data("rd_iv_locrand.csv"), y="y", x="x", wlist=w, n_perms=4000, seed=1
    )
    close(out["estimate"], [S[f"sens.{v}.obs_stat"] for v in w])
    for ours, ref in zip(out["pvalue"], mat("sens.grid").ravel()):
        mc_close(ours, ref)


def test_rdrbounds():
    tab = sp.rdrbounds(
        data("rd_iv_locrand.csv"),
        y="y",
        x="x",
        wl=-0.15,
        wr=0.15,
        gamma_list=[1.2, 1.5, 2],
        n_perms=4000,
        seed=1,
    )
    for ours, ref in zip(tab["pvalue_upper"], mat("rb.ubound").ravel()):
        mc_close(ours, ref)
    for ours, ref in zip(tab["pvalue_lower"], mat("rb.lbound").ravel()):
        mc_close(ours, ref)
