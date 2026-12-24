"""Weights, balance, experiment, weak-IV and shift-share functions vs Stata.

Their other reference is R. Generator:
``_fixtures/_generate_side_s2_design_Stata.do`` -- ``logit`` / ``probit``,
``teffects ipw`` with ``tebalance``, ``psweight``, ``ebalance``, ``pstest``,
``gmm``, ``chitest``, ``evalue``, ``weakiv``, ``cluster kmeans``, ``ttest``,
``newey``, ``ivregress``, ``ivreg2`` and ``reg_ss``.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
S = pd.read_csv(
    FIX / "side_s2_design_Stata.csv",
    index_col="key",
    skipinitialspace=True,
    na_values=".",
)["value"].astype(float)
COV = ["x1", "x2", "x3"]


def mat(key):
    sub = S[[k for k in S.index if k.startswith(f"{key}[")]]
    ij = np.array([k[len(key) + 1 : -1].split(";") for k in sub.index], int) - 1
    out = np.empty(ij.max(axis=0) + 1)
    out[tuple(ij.T)] = sub.to_numpy()
    return out


def close(ours, ref, rtol=1e-9, atol=0.0):
    np.testing.assert_allclose(
        np.asarray(ours, float), np.asarray(ref, float), rtol=rtol, atol=atol
    )


def quiet(fn, *a, **k):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*a, **k)


@pytest.fixture(scope="module")
def w():
    return pd.read_csv(FIX / "weightit_cobalt_data.csv")


# ------------------------------------------ propensity_score, ps_weights, weightit
def test_propensity_score(w):
    close(sp.propensity_score(w, "bin", COV), mat("ps.e"), 1e-8)
    close(sp.propensity_score(w, "bin", COV, method="probit"), mat("ps.eprobit"), 1e-8)


@pytest.mark.parametrize("name", ["ate", "att", "atu", "atm", "ato"])
def test_ps_weights(w, name):
    got = sp.ps_weights(mat("ps.e"), w["bin"], name.upper())
    close(got, mat(f"ps.{name}"), 1e-13)
    if name == "ate":
        close(
            sp.ps_weights(mat("ps.e"), w["bin"], "ATE", stabilize=True),
            mat("ps.sate"),
            1e-13,
        )
        # teffects ipw's potential-outcome means are means under these weights
        pom = [np.average(w["dose"], weights=got * (w["bin"] == g)) for g in (0, 1)]
        close(pom, mat("te.pom")[0, :2], 1e-8)


def by_arm(x, d):
    """Weights scaled to sum to one in each arm."""
    x = np.asarray(x, float)
    return x / np.array([x[d == g].sum() for g in (0, 1)])[d]


@pytest.mark.parametrize(
    "key, method, estimand",
    [
        ("ipw.ate", "glm", "ATE"),
        ("ipw.atet", "glm", "ATT"),
        ("ipw.ateu", "glm", "ATC"),
        ("cbps.ate", "cbps", "ATE"),
        ("cbps.atet", "cbps", "ATT"),
        ("ebal.att", "ebal", "ATT"),
    ],
)
def test_weightit(w, key, method, estimand):
    """The programs scale their weights differently; within an arm the
    weights are the same up to a constant."""
    d = w["bin"].to_numpy()
    r = quiet(sp.weightit, w, "bin", COV, method=method, estimand=estimand)
    close(by_arm(r.weights, d), by_arm(mat(key), d), 1e-6)


# --------------------------------------------------------------------- bal_tab
def test_bal_tab(w):
    b = sp.bal_tab(
        w,
        "bin",
        COV,
        weights=mat("ps.att"),
        estimand="ATT",
        s_d_denom="pooled",
        binary="std_sample",  # pstest takes the n - 1 variance of a dummy too
    ).table
    for v in COV:
        # pstest: per cent, absolute, standardised by the raw pooled SD
        close(abs(b.loc[v, "diff_un"]), S[f"pstest.raw.{v}.bias"] / 100)
        close(abs(b.loc[v, "diff_adj"]), S[f"pstest.att.{v}.bias"] / 100, 1e-8)
        close(b.loc[v, "ks_un"], S[f"ks.{v}"])
    a = sp.bal_tab(w, "bin", COV, weights=mat("ps.att"), estimand="ATT").table
    for v in ("x1", "x2"):
        g = {k: S[f"bal.{v}.{k}"] for k in ("0.m", "1.m", "0.v", "1.v", "0.wm", "0.wv")}
        close(a.loc[v, "diff_un"], (g["1.m"] - g["0.m"]) / np.sqrt(g["1.v"]))
        close(a.loc[v, "diff_adj"], (g["1.m"] - g["0.wm"]) / np.sqrt(g["1.v"]), 1e-8)
        close(a.loc[v, "vr_un"], g["1.v"] / g["0.v"])


# ------------------------------------------------------- overlap_weighted_did
@pytest.mark.parametrize("m", ["x1_x2", "x1"])
def test_overlap_weighted_did(m):
    r = quiet(
        sp.overlap_weighted_did,
        pd.read_csv(FIX / "overlap_did_panel.csv"),
        y="y",
        treat="treat",
        time="post",
        covariates=m.split("_"),
        id="id",
    )
    close(r.estimate, S[f"owdid.{m}.b"], 1e-7)
    k = f"owdid.{m}.gmm"
    # the stacked GMM stops within 1e-7 of its root
    close(
        [r.estimate, r.se, *r.ci],
        [S[f"{k}.{i}"] for i in ("estimate", "se", "lb", "ub")],
        1e-7,
    )


# ------------------------------------------------------------ srm_test, evalue_rr
@pytest.mark.parametrize(
    "key, x, p",
    [
        ("two_equal", [5000, 5300], None),
        ("two_unequal", [8123, 1877], [0.8, 0.2]),
        ("three_ratio", [5210, 2480, 2310], [2, 1, 1]),
        ("four_design", [412, 395, 801, 392], [1, 1, 2, 1]),
    ],
)
def test_srm_test(key, x, p):
    arms = [f"a{i}" for i in range(len(x))]
    r = sp.srm_test(
        dict(zip(arms, x)), expected=None if p is None else dict(zip(arms, p))
    )
    close([r.statistic, r.p_value], [S[f"srm.{key}.chi2"], S[f"srm.{key}.p"]], 1e-12)
    assert r.df == S[f"srm.{key}.df"]


@pytest.mark.parametrize(
    "key, rr",
    [
        ("a", (2.5, 1.8, 3.2)),
        ("b", (0.6, 0.4, 0.9)),
        ("c", (1.5, 0.8, 2.4)),
        ("d", (10.73, 8.02, 14.36)),
    ],
)
def test_evalue_rr(key, rr):
    r = sp.evalue_rr(*rr)
    close(
        [r["evalue_estimate"], r["evalue_ci"]],
        [S[f"ev.{key}.eval_est"], S[f"ev.{key}.eval_ci"]],
        1e-12,
    )


# --------------------------------------------------------------- conditional_lr_ci
def test_conditional_lr_ci():
    d = pd.read_csv(FIX / "weakiv_data.csv")
    cs = sp.conditional_lr_ci(d["y"], d["d"], d[["z1", "z2"]], exog=d[["w"]])
    close([cs.lower, cs.upper], [S["clr.end-1"], S["clr.end1"]], 1e-6)


# ------------------------------------------------------- mad_sd, CATE tables, cuped
def test_mad_sd_and_cate_summary():
    tau = pd.read_csv(FIX / "cate_tools_data.csv")["tau"].to_numpy()
    close(sp.mad_sd(tau), 1.4826 * S["mad.raw"], 1e-12)
    t = sp.cate_summary(tau)["CATE"]
    ref = {
        "Mean": "mean",
        "Std. Dev.": "sd",
        "Min": "min",
        "Max": "max",
        "Median": "p50",
        "N": "N",
        "Frac. Positive": "pos",
        "Q25": "q25",
        "Q75": "q75",
    }
    close([t[k] for k in ref], [S[f"cate.{v}"] for v in ref.values()], 1e-12)
    close(t["IQR"], S["cate.q75"] - S["cate.q25"], 1e-12)


def test_cluster_cate():
    d = pd.read_csv(FIX / "cate_tools_data.csv")
    r = sp.cluster_cate(d, y="yc", treat="d", covariates=["c1", "c2"], n_clusters=3)
    t = r.cluster_table.sort_values("n")
    got = t[["n", "cate", "se"]]
    ref = [[S[f"km.{g}.{k}"] for k in ("n", "b", "se")] for g in (1, 2, 3)]
    # normal limits; ttest, unequal prints Welch-t limits
    close((t["ci_high"] - t["ci_low"]) / (2 * t["se"]), np.full(3, 1.959963984540054))
    close(got, sorted(ref), 1e-10)


def test_cuped():
    d = pd.read_csv(FIX / "dec20_design1_cuped.csv")
    for key, xs in (("one", ["pre1"]), ("two", ["pre1", "pre2"])):
        r = sp.cuped(d, "y", "d", xs)
        close(
            list(r.model_info["theta"].values()),
            [S[f"cup.{key}.theta.{x}"] for x in xs],
        )
        close(
            [r.estimate, r.se, r.model_info["df"], r.pvalue, *r.ci],
            [S[f"cup.{key}.{k}"] for k in ("b", "se", "df", "p", "lo", "hi")],
        )
    r = sp.cuped(d, "yc", "dc", ["pre1", "pre2"], cluster="cl")
    ref = mat("cup.cluster.t").ravel()
    close([r.estimate, r.se, r.pvalue, *r.ci], ref[[0, 1, 3, 4, 5]])
    r = sp.cuped(d, "y", "d", ["pre1", "pre2"], method="lin")
    ref = mat("cup.lin").ravel()
    close([r.estimate, r.se, r.pvalue, *r.ci], ref[[0, 1, 3, 4, 5]])


# ------------------------------------------------- marginal_policy_effect, pci_mtp
@pytest.mark.parametrize("which", ["known", "logit"])
def test_marginal_policy_effect(which):
    d = pd.read_csv(FIX / "dec20_graph2_mdp.csv")
    r = sp.marginal_policy_effect(
        d, "y", "a", ["x"], horizon=3, propensity="p" if which == "known" else None
    )
    k = f"mpe.{which}"
    close([r.estimate, r.per_treatment], [S[f"{k}.b"], S[f"{k}.per"]], 1e-8)
    # newey multiplies the variance by n / (n - 1)
    kw = dict(horizon=3, propensity="p" if which == "known" else None)
    s = sp.marginal_policy_effect(d, "y", "a", ["x"], small_sample=True, **kw)
    assert s.estimate == r.estimate and s.n_obs == S[f"{k}.n"] and r.se < s.se
    close(s.se, S[f"{k}.se"], 1e-8)
    with pytest.raises(Exception, match="small_sample"):
        sp.marginal_policy_effect(d, "y", "a", ["x"], small_sample="yes", **kw)


def test_pci_mtp():
    d = pd.read_csv(FIX / "dec20_graph2_pci.csv")
    for key, z, wv in (
        ("two", ["z1", "z2"], ["w1", "w2"]),
        ("one", ["z1"], ["w1"]),
        ("over", ["z1", "z2"], ["w1"]),
    ):
        for delta in (1.0, 0.5):
            r = sp.pci_mtp(
                d, "yc", "dc", z, wv, delta, covariates=["x1", "x2"], n_boot=20
            )
            close(r.estimate, delta * S[f"pci.{key}.b"])


# ---------------------------------------------------------------- distributional_te
def test_distributional_te():
    d = pd.read_csv(FIX / "dq_iv.csv")
    for x, key in ((None, "raw"), (["x1", "x2"], "ipw")):
        r = quiet(sp.distributional_te, d, y="y", treatment="d", x=x, n_boot=2, seed=0)
        close(r.grid, mat("dte.grid"), 1e-12)
        close(r.cdf_treated, mat("dte.f1"), 0, 1e-12)
        close(r.cdf_counterfactual, mat(f"dte.{key}"), 0, 1e-9)
        gap = np.abs(mat("dte.f1") - mat(f"dte.{key}")).max()
        close(r.ks_stat, gap, 0, 1e-9)


# --------------------------------------------------------------------- shift-share
def ss_tables():
    sh = pd.read_csv(FIX / "synth_rest_ss_shares.csv").set_index("unit")
    return sh, pd.read_csv(FIX / "synth_rest_ss_shocks.csv").set_index("time")


def test_shift_share_political():
    sh, sk = ss_tables()
    pan = pd.read_csv(FIX / "synth_rest_ss_panel.csv")
    r = sp.shift_share_political(
        pan[pan.time.isin([1, 5])],
        unit="unit",
        time="time",
        outcome="y",
        endog="x",
        shares=sh,
        shocks=sk.loc[5] - sk.loc[1],
        covariates=["c1"],
        leave_one_out=False,
    )
    close([r.estimate, r.se], [S["ss.b"], S["ss.se"]])
    close(r.diagnostics["akm_se"], S["ss.akm.rf"] / S["ss.akm.fs"])
    b = r.share_balance.iloc[0]
    close([b.F, b.pvalue, b.R2_on_shares], [S[f"ss.bal.{k}"] for k in ("F", "p", "r2")])


@pytest.mark.parametrize("data", ["pan", "unb"])
@pytest.mark.parametrize(
    "fe, cluster, key",
    [
        ("two-way", "unit", "tw.unit"),
        ("two-way", "time", "tw.time"),
        ("two-way", "twoway", "tw.unit_time"),
        ("unit", "unit", "unit.unit"),
        ("time", "unit", "time.unit"),
    ],
)
def test_shift_share_political_panel(data, fe, cluster, key):
    sh, sk = ss_tables()
    name = "synth_rest_ss_panel" + ("_unbal" if data == "unb" else "")
    r = sp.shift_share_political_panel(
        pd.read_csv(FIX / f"{name}.csv"),
        unit="unit",
        time="time",
        outcome="y",
        endog="x",
        shares=sh,
        shocks=sk,
        cluster=cluster,
        fe=fe,
    )
    k = f"ssp.{data}.{key}"
    close([r.estimate, r.se], [S[f"{k}.b"], S[f"{k}.se"]])
