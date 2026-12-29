"""Joint tests on variances that are zero in exact arithmetic, and the rank
statistics of ``ivreg2`` on a singular covariance.

A dummy of a cluster has a cluster-robust variance of zero, which floating
point returns as 1e-30. Stata's ``test`` drops it; taking it at face value
gave F statistics of 1e30. The same happens to the event times of a cohort
that is one cluster (``eventstudyinteract``).

Fixtures: ``_fixtures/_generate_zero_variance_tests_Stata.do`` and
``_fixtures/_generate_htz_units_R.R`` on the data of
``test_singular_joint_tests_Stata_parity.py``.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.fast.inference import cluster_wald_htz

FIX = Path(__file__).parent / "_fixtures"
STATA = pd.read_csv(
    FIX / "zero_variance_tests_Stata.csv",
    index_col="case",
    na_values=["."],
    skipinitialspace=True,
)
ZS = ["z1", "z2", "z3", "z4", "z5"]


@pytest.fixture()
def data():
    df = pd.read_csv(FIX / "singular_joint_tests_wald.csv")
    df["h"] = (df["id"] - 1) // 2 + 1
    df["hh"] = df["id"] % 8
    for k in (2, 3, 4):
        df[f"g{k}"] = (df["g"] == k).astype(int)
    df["z1u"] = 1000 * df["z1"]
    return df


def _quiet(f, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*args, **kwargs)


def test_sp_test_on_cluster_dummies(data):
    fit = sp.regress("y ~ g2 + g3 + g4", data, cluster="g")
    assert np.isnan(STATA.loc["test_dummies", "statistic"])
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="singular"):
        sp.test(fit, "g2 g3 g4")

    want = STATA.loc["test_dummies_x"]
    fit = sp.regress("y ~ g2 + g3 + g4 + x1", data, cluster="g")
    with pytest.warns(RuntimeWarning, match="rank 1"):
        got = sp.test(fit, "g2 g3 g4")
    assert got["df"] == (want["df"], want["df_r"])
    np.testing.assert_allclose(got["statistic"], want["statistic"], rtol=1e-9)
    np.testing.assert_allclose(got["pvalue"], want["p"], rtol=1e-8)


@pytest.mark.parametrize(
    "case, exog, extra",
    [
        ("only", "", ""),
        ("", "x1 + ", ""),
        ("z1", "x1 + ", " + z1"),
        ("z1z2", "x1 + ", " + z1 + z2"),
    ],
)
def test_first_stage_on_cluster_dummies(data, case, exog, extra):
    want = STATA.loc[f"first_dummies_{case}"]
    r = _quiet(
        sp.ivreg, f"y ~ {exog}(d ~ g2 + g3 + g4{extra})", data, cluster="g"
    ).model_info["first_stage"][0]
    assert r["f_df"] == (want["df"], want["df_r"])
    np.testing.assert_allclose(r["f_statistic"], want["statistic"], rtol=1e-9)
    np.testing.assert_allclose(r["f_pvalue"], want["p"], rtol=1e-8)


def test_other_tests_of_cluster_dummies_are_blank(data):
    dummies = ["g2", "g3", "g4"]
    with pytest.warns(RuntimeWarning, match="AR F .*is not reported"):
        ar = sp.anderson_rubin_test(data, "y", "d", dummies, cluster="g")
    assert np.isnan(ar["ar_stat"])
    with pytest.warns(RuntimeWarning, match="None can be tested"):
        cns = sp.cnsreg(
            "y ~ g2 + g3 + g4",
            data,
            [f"{g} = 0" for g in dummies],
            vce="cluster",
            cluster="g",
        ).model_info["constraint_test"]
    assert np.isnan(cns["chi2"]) and cns["df"] == 0
    fit = sp.regress("y ~ g2 + g3 + g4", data, cluster="g")
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="zero variance"):
        sp.hypotheses(fit, joint=dummies)
    iv = _quiet(sp.ivreg, "y ~ (d ~ g2 + g3 + g4)", data, cluster="g")
    assert np.isnan(iv.diagnostics["Olea-Pflueger effective F"])


@pytest.mark.parametrize("order", ["zs", "rev", "unit"])
@pytest.mark.parametrize("cluster", [["g"], ["h"], ["g", "t"], ["hh", "t"]])
def test_rank_statistics_match_ivreg2(data, cluster, order):
    """Four clusters (singular), twelve, and two-way ones (indefinite)."""
    names = {
        "zs": ZS,
        "rev": ["z5", "z3", "z1", "z4", "z2"],
        "unit": ["z1u", *ZS[1:]],
    }[order]
    k = _quiet(
        sp.iv.kleibergen_paap_rk,
        data[["d"]],
        data[names],
        data[["x1"]],
        cov_type="cluster",
        cluster=data[cluster],
    )
    tag = f"{''.join(cluster)}_{order}"
    wald, lm = STATA.loc[f"kp_wald_{tag}"], STATA.loc[f"kp_lm_{tag}"]
    np.testing.assert_allclose(k.rk_f, wald["statistic"], rtol=1e-9)
    np.testing.assert_allclose(k.rk_lm, lm["statistic"], rtol=1e-9)
    np.testing.assert_allclose(k.rk_lm_pvalue, lm["p"], rtol=1e-9)


@pytest.mark.parametrize("cluster", ["g", "h"])
def test_rank_wald_counts_the_instruments_it_uses(data, cluster):
    want = STATA.loc[f"ranktest_{cluster}"]
    k = _quiet(
        sp.iv.kleibergen_paap_rk,
        data[["d"]],
        data[ZS],
        data[["x1"]],
        cov_type="cluster",
        cluster=data[cluster],
        small=False,
    )
    # small=False still has the factor G/(G-1), which ranktest does not apply
    G = data[cluster].nunique()
    np.testing.assert_allclose(k.rk_wald * G / (G - 1), want["statistic"], rtol=1e-9)
    p = stats.chi2.sf(k.rk_wald, want["df"])
    np.testing.assert_allclose(k.rk_wald_pvalue, p, rtol=1e-12)


@pytest.mark.parametrize("cluster", ["g", "h"])
def test_hdfe_rank_statistics_match_ivreghdfe(data, cluster):
    iv = _quiet(
        sp.hdfe_ols,
        f"y ~ x1 | id | d ~ {' + '.join(ZS)}",
        data,
        cluster=cluster,
        tol=1e-12,
    ).iv_diagnostics
    wald, lm = STATA.loc[f"hdfe_wald_{cluster}"], STATA.loc[f"hdfe_lm_{cluster}"]
    np.testing.assert_allclose(iv["kp_rk_wald_F"], wald["statistic"], rtol=1e-9)
    np.testing.assert_allclose(iv["kp_rk_lm"], lm["statistic"], rtol=1e-9)
    np.testing.assert_allclose(iv["kp_rk_lm_p"], lm["p"], rtol=1e-9)


def test_the_rank_wald_f_on_part_of_the_instruments_is_explained(data):
    with pytest.warns(RuntimeWarning, match="uses 3 of the 5 instruments"):
        sp.iv.kleibergen_paap_rk(
            data[["d"]],
            data[ZS],
            data[["x1"]],
            cov_type="cluster",
            cluster=data["g"],
        )


@pytest.mark.parametrize("states", [(1, 2, 4), (1, 2, 4, 5), (1, 3, 5)])
def test_sun_abraham_pretrends_match_eventstudyinteract(states):
    """Each cohort is one state, so its own event times have no variance."""
    df = pd.read_csv(FIX / "singular_joint_tests_did.csv")
    df = df[df["state"].isin(states)]
    r = _quiet(sp.sun_abraham, df, y="y", g="cohort", t="t", i="id", cluster="state")
    got = r.model_info["pretrend_test"]
    want = STATA.loc["sunab_" + "".join(map(str, states))]
    assert got["df"] == want["df"]
    np.testing.assert_allclose(got["statistic"], want["statistic"], rtol=1e-7)


@pytest.mark.parametrize("units", [(1, 1, 1, 1, 1), (1, 1e3, 1e-3, 1e5, 10)])
def test_htz_does_not_depend_on_the_units(data, units):
    R = pd.read_csv(FIX / "htz_units_R.csv", skipinitialspace=True)
    X = np.column_stack([np.ones(len(data)), data[["x1", "x2", "x3", "x4", "x5"]]])
    X[:, 1:] *= units
    y = data["y"].to_numpy()
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    for _, want in R.iterrows():
        q = int(want["q"])
        got = cluster_wald_htz(
            X,
            y - X @ b,
            data[want["cluster"]].to_numpy(),
            R=np.eye(6)[1 : q + 1],
            beta=b,
        )
        np.testing.assert_allclose(got.F_stat, want["F"], rtol=1e-8)
        np.testing.assert_allclose(got.eta - q + 1, want["df_denom"], rtol=1e-8)
        np.testing.assert_allclose(got.p_value, want["p"], rtol=1e-8)
