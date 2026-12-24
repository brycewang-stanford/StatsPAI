"""Classical tests, reliability, resampling and stacked OLS vs R.

These functions were compared with Stata only. The R numbers come from
``_fixtures/_generate_side_s4_classic.R``: ``stats`` (``ks.test``,
``kruskal.test``, ``wilcox.test``, ``cor.test``, ``chisq.test``), car 3.1-5,
coin, psych 2.6.5, DescTools 0.99.60, randtests and bootstrap; ``sp.suest``,
``sp.moulton`` and ``sp.summary_index`` have no packaged R command, so their
R side is composed (influence functions stacked, ANOVA pieces, ``cov`` /
``solve``). Inputs are committed csv files read by both programs.

Tolerance 1e-9 relative (closed forms) unless a line says otherwise.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
_raw = pd.read_csv(
    FIX / "side_s4_classic_R.csv",
    index_col="key",
)["value"]


def R(key):
    """One value, or the vector stored as key[0], key[1], ..."""
    if key in _raw.index:
        return float(_raw[key])
    n = sum(k.startswith(key + "[") for k in _raw.index)
    assert n, key
    return np.array([_raw[f"{key}[{i}]"] for i in range(n)], dtype=float)


def close(ours, ref, rtol=1e-9, atol=0.0):
    np.testing.assert_allclose(
        np.asarray(ours, float), np.asarray(ref, float), rtol=rtol, atol=atol
    )


KK = pd.read_csv(FIX / "kk_syllabus.csv")
INF = pd.read_csv(FIX / "inference_dec20.csv")
OVB = pd.read_csv(FIX / "misc_sens_ovb.csv")


def test_ksmirnov_two_sample():
    r = sp.ksmirnov(KK, "y", by="f")
    close([r.statistic, r.pvalue], R("ks2.two.sided"), atol=1e-12)
    t = r.table
    close(t.iloc[0][["D", "pvalue"]], R("ks2.greater"))
    close(np.abs(t.iloc[1][["D", "pvalue"]]), R("ks2.less"))
    e = sp.ksmirnov(INF, "y", by="d", exact=True)
    close([e.statistic, e.pvalue], R("ks2.exact"))


def test_ksmirnov_one_sample():
    r = sp.ksmirnov(KK, "y", cdf="normal", cdf_params=(50, 10))
    close([r.statistic, r.pvalue], R("ks1.two.sided"))
    close(r.table.iloc[0], R("ks1.greater"))
    close(np.abs(r.table.iloc[1]), R("ks1.less"))


def test_kwallis():
    r = sp.kwallis(KK, "y", "g")
    close([r.statistic, r.df, r.pvalue], R("kw"))


def test_ranksum():
    r = sp.ranksum(KK, "y", "f")
    n1 = r.table["obs"].iloc[0]
    # wilcox.test reports the Mann-Whitney U of the first sample
    close(r.table["rank_sum"].iloc[0] - n1 * (n1 + 1) / 2, R("rs")[0])
    close(r.pvalue, R("rs")[1])
    close(r.statistic, R("rs.coin_z"))


def test_robvar():
    r = sp.robvar(KK, "y", "g")
    close([r.statistic, r.pvalue, *r.df], R("robvar.mean"))
    close([r.estimates["W50"], r.estimates["p_W50"]], R("robvar.median")[:2])
    close([r.estimates["W10"], r.estimates["p_W10"]], R("robvar.trim2"))


def test_spearman():
    r = sp.spearman(KK, "x1", "y")
    close([r.statistic, r.pvalue], R("spearman"))


def test_median_test():
    r = sp.median_test(KK, "y", "g")
    close([r.statistic, r.df, r.pvalue], R("median"))
    # coin standardises by the permutation variance: chi2 (n - 1) / n
    stat, n = R("median.coin")
    close(r.statistic * (n - 1) / n, stat)
    two = sp.median_test(KK[KK["g"] != 3], "y", "g")
    close([two.statistic, two.pvalue], R("median2"))


def test_cronbach_alpha():
    d = pd.read_csv(FIX / "estopt_alpha.csv")
    items = ["i1", "i2", "i3", "i4"]
    r = sp.cronbach_alpha(d, items)
    s = sp.cronbach_alpha(d, items, standardized=True)
    close([r.alpha, s.alpha, s.average_interitem], R("alpha"))
    close(r.items["alpha_if_deleted"], R("alpha.drop"))
    close(s.items["alpha_if_deleted"], R("alpha.drop_std"))
    close(r.items["item_test_corr"], R("alpha.item_test"))
    close(r.items["item_rest_corr"], R("alpha.item_rest"))


def test_loneway():
    r = sp.loneway(INF, "y", "g")
    e = r.estimates
    close([r.statistic, r.pvalue, e["ss_between"], e["ss_within"]], R("lw.F"))
    close(e["icc"], R("lw.icc"))
    m, icc, f, df1, df2, p, lo, hi = R("lw.bal")
    bal = INF.groupby("g").head(int(m))
    b = sp.loneway(bal, "y", "g", exact=True)
    close([b.estimates["icc"], b.statistic, *b.df, b.pvalue], [icc, f, df1, df2, p])
    # psych's ICC1 interval is the exact F interval
    close(b.estimates["icc_ci"], [lo, hi])


def test_moulton():
    fit = sp.regress("y ~ x + w", INF)
    r = sp.moulton(fit, data=INF, cluster="g", icc="anova")
    info = r.diagnostics["moulton"]
    rho = [info["rho_e"], info["rho_x"]["x"], info["rho_x"]["w"]]
    close(rho, R("moulton.rho"))
    close(r.std_errors[["x", "w"]], R("moulton.se"))


def test_runtest():
    r = sp.runtest(INF, "y")
    close([r.statistic, r.pvalue], R("runs"))
    c = sp.runtest(INF, "y", continuity=True)
    close([c.statistic, c.pvalue], R("runs.cc"))
    z = sp.runtest(INF, "y", threshold=0.0)
    close([z.statistic, z.pvalue, z.n_runs], R("runs.zero"))


def _corr(d):
    return d["y"].corr(d["x"])


def test_jackknife():
    r = sp.jackknife(INF, _corr)
    close(r.se, R("jack")[0])
    # the bias is a difference of numbers near 0.48, times n - 1
    close(r.bias, R("jack")[1], rtol=1e-6)
    close(r.replicates[:5], R("jack.reps5"))
    close(sp.jackknife(INF, _corr, mse=True).se, R("jack.mse"))
    c = sp.jackknife(INF, _corr, cluster="g")
    close([c.se, c.bias], R("jack.cluster"))


@pytest.mark.parametrize("cluster, key", [(None, "suest.V"), ("g", "suest.Vcl")])
def test_suest(cluster, key):
    r = sp.suest(INF, ["y ~ x", "y2 ~ x + w"], cluster=cluster)
    order = ["y:Intercept", "y:x", "y2:Intercept", "y2:x", "y2:w"]
    close(r.params[order], R("suest.b"))
    V = r.vcov.loc[order, order].to_numpy()
    close(V, R(key).reshape(5, 5), atol=1e-14)


@pytest.mark.parametrize("v, robust", [("hc1", "hc1"), ("ols", "nonrobust")])
def test_subgroup_analysis(v, robust):
    r = sp.subgroup_analysis(OVB, "y ~ d + x1 + x2", "d", {"X3": "x3"}, robust=robust)
    close([r.overall_estimate, r.overall_se], R(f"sub.{v}.overall"))
    for (_, row), lev in zip(r.results_df.iterrows(), sorted(OVB["x3"].unique())):
        cols = ["estimate", "se", "ci_lower", "ci_upper"]
        close(row[cols].astype(float), R(f"sub.{v}.level{lev}"))
    h = r.het_tests["X3"]
    close([h["F"], h["pvalue_F"], h["chi2"], h["pvalue"]], R(f"sub.{v}.F"))


def _row(r):
    return [r.estimate, r.se, r.pvalue, *r.ci]


def test_ancova():
    x = ["pre", "x2", "region"]
    close(_row(sp.ancova(OVB, "post", "grp", x)), R("ancova.hc1"))
    r = sp.ancova(OVB, "post", "grp", x, robust="nonrobust")
    close(_row(r), R("ancova.ols"))
    close(_row(sp.ancova(OVB, "post", "grp", x, cluster="cl")), R("ancova.cl"))


def test_negd():
    kw = dict(pre="pre", post="post")
    close(_row(sp.negd(OVB, "grp", **kw)), R("negd.hc1"))
    close(_row(sp.negd(OVB, "grp", cluster="cl", **kw)), R("negd.cl"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        r = sp.negd(OVB, "grp", covariates=["x2"], method="change_score", **kw)
    close(_row(r), R("negd.change"))


SI = pd.read_csv(FIX / "summary_index_input.csv")


@pytest.mark.parametrize(
    "key, kw",
    [
        ("K_none", {}),
        ("K_ref", dict(rescale=True)),
        ("K_miss_avail", dict(missing="available")),
        ("A_norescale", dict(method="anderson", rescale="none")),
        ("A_ref", dict(method="anderson")),
    ],
)
def test_summary_index(key, kw):
    p = "m" if "miss" in key else "y"
    cols = [f"{p}{i}" for i in range(1, 6)]
    r = sp.summary_index(SI, cols, treat="treat", reverse=[f"{p}5"], **kw)
    ref = R(f"si.{key}" + (".all" if key.startswith("A") else ""))
    close(r.index, ref, atol=1e-12)
    if key.startswith("A"):
        w = R("si.w_all")
        close(r.components["weight"] / r.components["weight"].sum(), w / w.sum())
