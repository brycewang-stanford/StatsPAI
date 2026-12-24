"""Mendelian randomization and pooled effects vs Stata.

These functions were compared with R only. Stata side:
``_fixtures/_generate_side_s4_evidence_Stata.do`` -- the mrrobust package
(``mregger``, ``mrmedian``, ``mrmodal``, ``mrmvivw``) on the LDL-C / CHD
summary statistics of ``mr_ldl.csv``, and the official ``meta summarize`` /
``meta trimfill`` on ``gaps_meta.csv``.

Tolerance 1e-9 relative, except the heterogeneity Q of ``mregger``, which it
hands to ``heterogi`` rounded to nine digits (2.4e-9 off). The bootstrap
standard errors of the median and mode estimators are random on both sides
and are not compared.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
S = pd.read_csv(
    FIX / "side_s4_evidence_Stata.csv",
    index_col="key",
    skipinitialspace=True,
)["value"].replace(".", np.nan)
S = S.astype(float)
D = pd.read_csv(FIX / "mr_ldl.csv")
BX, BY, SX, SY = (D[c].to_numpy() for c in ("bx", "by", "bxse", "byse"))
META = pd.read_csv(FIX / "gaps_meta.csv")


def close(ours, ref, rtol=1e-9, atol=0.0):
    np.testing.assert_allclose(
        np.asarray(ours, float), np.asarray(ref, float), rtol=rtol, atol=atol
    )


def col(key, j=1, n=3):
    return [S[f"{key}[{i};{j}]"] for i in range(1, n + 1)]


def test_mr_ivw():
    r = sp.mr_ivw(BX, BY, SX, SY)
    close([r["estimate"], r["se"]], [S["ivw.b[1;1]"], S["ivw.se[1]"]])
    close([r["p_value"], r["ci_lower"], r["ci_upper"]], col("ivw.p_lo_hi"))
    close(r["rse"], S["ivw.phi"])
    f = sp.mr_ivw(BX, BY, SX, SY, model="fixed")
    close([f["estimate"], f["se"]], [S["ivw_fe.b[1;1]"], S["ivw_fe.se[1]"]])


def test_mr_egger_and_intercept():
    r = sp.mr_egger(BX, BY, SX, SY)
    close(
        [r["estimate"], r["se"], r["intercept"], r["intercept_se"]],
        [S["egger.b[1;1]"], S["egger.se[1]"], S["egger.b[1;2]"], S["egger.se[2]"]],
    )
    # mregger's default is the normal distribution; ours is its tdist option
    close([r["p_value"], r["ci_lower"], r["ci_upper"]], col("egger_t.p_lo_hi"))
    i = sp.mr_pleiotropy_egger(BX, BY, SY)
    close(
        [i.intercept, i.se, i.p_value],
        [S["egger.b[1;2]"], S["egger.se[2]"], S["egger_t.p_lo_hi[1;2]"]],
    )


@pytest.mark.parametrize("method", ["ivw", "egger"])
def test_mr_heterogeneity(method):
    r = sp.mr_heterogeneity(BX, BY, SY, method=method)
    close([r.Q, r.Q_df], [S[f"{method}.Q"], S[f"{method}.df"]], rtol=1e-8)
    close(r.I2 / 100, S[f"{method}.I2"], rtol=1e-8)
    # heterogi: 1 - chi2(Q), so ~1e-16 absolute at p = 3e-10
    close(r.Q_p, S[f"{method}.pval"], rtol=0, atol=2.3e-16)
    # exact once Q comes from the residual scale instead of heterogi
    close(r.Q, S[f"{method}.phi"] ** 2 * S[f"{method}.df"])


def test_mr_median():
    kw = dict(n_boot=20, seed=0)
    close(sp.mr_median(BX, BY, SX, SY, **kw)["estimate"], S["median_weighted.b[1;1]"])
    r = sp.mr_median(BX, BY, SX, SY, weighting="simple", **kw)
    close(r["estimate"], S["median_.b[1;1]"])


def test_mr_median_penalized_centre():
    """mrmedian measures heterogeneity from the IVW estimate, the R package
    from the weighted median."""
    kw = dict(n_boot=20, seed=0, weighting="penalized")
    r = sp.mr_median(BX, BY, SX, SY, penalty_center="ivw", **kw)
    close(r["estimate"], S["median_penweighted.b[1;1]"])
    d = sp.mr_median(BX, BY, SX, SY, **kw)
    assert abs(d["estimate"] / r["estimate"] - 1) > 5e-5
    with pytest.raises(ValueError, match="penalty_center"):
        sp.mr_median(BX, BY, SX, SY, penalty_center="mean", **kw)


def test_mr_mode():
    kw = dict(n_boot=20, seed=0)
    for se, tag in (("delta", ""), ("simple", "nome")):
        r = sp.mr_mode(BX, BY, SX, SY, method="simple", stderror=se, **kw)
        close(r.estimate, S[f"mode_{tag}.b[1;1]"])
        w = sp.mr_mode(BX, BY, SX, SY, method="weighted", stderror=se, **kw)
        close(w.estimate, S[f"mode_weighted{'_' + tag if tag else ''}.b[1;1]"])


def test_mr_multivariable():
    d = pd.DataFrame(
        {"ldl": BX, "hdl": D["hdl"], "tg": D["tg"], "beta_y": BY, "se_y": SY}
    )
    e = sp.mr_multivariable(d, exposures=["ldl", "hdl", "tg"]).direct_effect
    close(e["estimate"], [S[f"mvivw.b[1;{j}]"] for j in (1, 2, 3)])
    close(e["se"], [S[f"mvivw.se[{j}]"] for j in (1, 2, 3)])
    for j in (1, 2, 3):
        row = e.iloc[j - 1]
        close(
            [row["p_value"], row["ci_low"], row["ci_high"]],
            col("mvivw.p_lo_hi", j),
        )


def test_mr_leave_one_out():
    t = sp.mr_leave_one_out(BX, BY, SY).table
    n = len(D)
    close(t["estimate"].iloc[:n], [S[f"loo{i}.b[1;1]"] for i in range(1, n + 1)])
    close(t["se"].iloc[:n], [S[f"loo{i}.se[1]"] for i in range(1, n + 1)])


def test_mendelian_randomization():
    r = sp.mendelian_randomization(D, "bx", "by", "bxse", "byse", seed=1)
    e = r.estimates.set_index("method")
    close(e.loc["IVW", ["estimate", "se"]], [S["ivw.b[1;1]"], S["ivw.se[1]"]])
    close(e.loc["IVW", ["p_value", "ci_lower", "ci_upper"]], col("ivw.p_lo_hi"))
    close(e.loc["MR-Egger", ["estimate", "se"]], [S["egger.b[1;1]"], S["egger.se[1]"]])
    close(
        e.loc["MR-Egger", ["p_value", "ci_lower", "ci_upper"]], col("egger_t.p_lo_hi")
    )
    close(e.loc["Weighted Median", "estimate"], S["median_weighted.b[1;1]"])
    close(r.pleiotropy["p_value"], S["egger_t.p_lo_hi[1;2]"])


@pytest.mark.parametrize(
    "key, kw",
    [
        ("fixed", dict(method="fixed")),
        ("dl", dict(method="DL")),
        ("dl_kh", dict(method="DL", hksj=True)),
        ("reml", dict(method="REML")),
        ("ml", dict(method="ML")),
    ],
)
def test_meta_analysis(key, kw):
    r = sp.meta_analysis(META["yi"], META["sei"], **kw)
    names = ("theta", "se", "lo", "hi", "Q", "pQ")
    ref = [S[f"{key}.{c}"] for c in names]
    close([r.estimate, r.se, *r.ci, r.q, r.q_pvalue], ref)
    if key == "dl_kh":
        close(r.p_value, S["dl_kh.p"])
    else:
        # meta stores 2 * (1 - normal(z)): only ~1e-16 absolute is left at z = 7
        close(r.estimate / r.se, S[f"{key}.z"])
        close(r.p_value, S[f"{key}.p"], rtol=0, atol=2.3e-16)
    if key.startswith("dl"):
        close([r.tau2, r.i2 * 100, r.h2], [S[f"dl.{c}"] for c in ("tau2", "I2", "H2")])
    elif key != "fixed":
        close(r.tau2, S[f"{key}.tau2"], rtol=1e-8)


def test_heterogeneity_of_effect():
    r = sp.heterogeneity_of_effect(META["yi"], META["sei"])
    close([r.tau2, r.q_stat, r.q_pvalue], [S[f"dl.{c}"] for c in ("tau2", "Q", "pQ")])
    close(r.i2 * 100, S["dl.I2"])


def test_synthesise_evidence():
    r = sp.synthesise_evidence(
        rct_estimate=0.35, rct_se=0.12, rwd_estimate=0.22, rwd_se=0.05
    )
    close(
        [r.pooled_estimate, r.pooled_se, *r.pooled_ci],
        [S[f"two.{c}"] for c in ("theta", "se", "lo", "hi")],
    )


@pytest.mark.parametrize("est, tag", [("L0", "linear"), ("R0", "run")])
@pytest.mark.parametrize("method, m", [("fixed", "fixed"), ("DL", "rando")])
def test_trim_and_fill(est, tag, method, m):
    key = f"tf.{tag}_{m}"
    r = sp.trim_and_fill(META["yi"], META["sei"], estimator=est, method=method)
    assert r.k0 == S[f"{key}.k0"]
    close([r.estimate, *r.ci], [S[f"{key}.{c}"] for c in ("theta", "lo", "hi")])
    k = int(r.k0)
    order = np.argsort(-np.asarray(r.filled_effects))
    ref = np.array(
        [[S[f"{key}.imputed[{i};{j}]"] for j in (1, 2)] for i in range(1, k + 1)]
    )
    ref = ref[np.argsort(-ref[:, 0])]
    close(np.asarray(r.filled_effects)[order], ref[:, 0])
    close(np.asarray(r.filled_se)[order], ref[:, 1])
