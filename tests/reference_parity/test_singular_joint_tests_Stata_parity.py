"""Joint tests with fewer clusters than restrictions, against Stata 18.

The data have 240 rows in four clusters (``g``) and in twelve (``h``). With
four, no five coefficients can be tested jointly: Stata's ``test`` keeps as
many as it can and counts those, a header is left blank, and ``ivreg2``
reports its LM statistics but no Wald or AR statistic. With twelve everything
is of full rank, which checks that nothing else moved. The panel of the
event-study cases has five states.

Fixtures: ``_fixtures/_generate_singular_joint_tests_Stata.do``.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
STATA = pd.read_csv(
    FIX / "singular_joint_tests_Stata.csv",
    index_col="case",
    na_values=["."],
    skipinitialspace=True,
)
XS = ["x1", "x2", "x3", "x4", "x5"]
ZS = ["z1", "z2", "z3", "z4", "z5"]
RHS = " + ".join(XS)
NAN = float("nan")


def _wald_data():
    df = pd.read_csv(FIX / "singular_joint_tests_wald.csv")
    df["h"] = (df["id"] - 1) // 2 + 1
    return df


def _did_data():
    df = pd.read_csv(FIX / "singular_joint_tests_did.csv")
    df["first"] = df["cohort"].where(df["cohort"] > 0)
    df["cl2"] = 1 + (df["state"] > 3)
    df["cl3"] = np.minimum(df["state"], 3)
    df["D1"] = ((df["state"] <= 2) & (df["t"] >= 6)).astype(int)
    return df


def _info(result, prefix="wald"):
    m = result.model_info
    return m[f"{prefix}_chi2"], m[f"{prefix}_df"], None, m[f"{prefix}_pvalue"]


def _box(box):
    return box["chi2"], box["df"], None, box.get("pvalue", box.get("p_value"))


def _header(result):
    d = result.diagnostics
    i = result.data_info
    return (
        d["F-statistic"],
        i["df_model"],
        i["df_inference"],
        d["Prob (F-statistic)"],
    )


def _first_stage(rhs, which):
    def fit(df, c):
        r = sp.ivreg(f"y ~ {rhs} ~ {'+'.join(ZS)})", df, cluster=c)
        s = r.model_info["first_stage"][which]
        return s["f_statistic"], *s["f_df"], s["f_pvalue"]

    return fit


def _cnsreg_test(df, c):
    r = sp.cnsreg(
        f"y ~ {RHS}", df, [f"{x}=0" for x in XS[:4]], vce="cluster", cluster=c
    )
    return _box(r.model_info["constraint_test"])


def _cnsreg_model(df, c):
    r = sp.cnsreg(f"y ~ {RHS}", df, "x1=x2", vce="cluster", cluster=c)
    return r.diagnostics["F-statistic"], None, None, None


def _xtivreg(method):
    def fit(df, c):
        r = sp.xtivreg(
            df, "y", XS[:4], "d", ZS, id="id", time="t", method=method, cluster=c
        )
        m = r.model_info
        return m["chi2"], m["df_m"], None, m["chi2_p"]

    return fit


def _xthtaylor(df, c):
    r = sp.xthtaylor(
        "y ~ x1+x2+x3+x4+d+w1", df, id="id", endog=["d"], vce="robust", cluster=c
    )
    d = r.diagnostics
    return d["Wald chi2"], r.data_info["df_model"], None, d["Prob > chi2"]


def _cox(df, c):
    r = sp.cox(data=df, duration="dur", event="ev", x=XS, cluster=c, ties="breslow")
    d = r.diagnostics
    return d["Wald chi2"], None, None, d["Wald chi2 p-value"]


def _mundlak(df, c):
    d = sp.panel(
        df, f"y ~ {RHS}", entity="id", time="t", method="mundlak", cluster=c
    ).diagnostics
    return d["CRE Wald chi2"], d["CRE Wald df"], None, d["CRE Wald p-value"]


def _xtoverid(df, c):
    r = sp.xtoverid(df, "y", XS, id="id", cluster=c)
    return r["statistic"], r["df"], None, r["pvalue"]


def _mixed(df, c):
    r = sp.mixed(df, "y", XS, "id", method="ml", vce="cluster", cluster=c)
    return _box(r.wald_test(XS))


def _suest(df, c):
    r = sp.suest(df, [f"y ~ {RHS}", f"yt ~ {RHS}"], names=["a", "b"], cluster=c)
    out = r.wald([{f"a:{x}": 1.0, f"b:{x}": -1.0} for x in XS])
    return _box(out)


def _rk(df, c):
    r = sp.iv.kleibergen_paap_rk(
        df[["d", "d2"]], df[ZS], df[["x1"]], cov_type="cluster", cluster=df[c]
    )
    return r.rk_lm, None, None, r.rk_lm_pvalue


def _ar(df, c):
    r = sp.anderson_rubin_test(df, "y", ["d", "d2"], ZS, ["x1"], cluster=c)
    return r["ar_stat"], None, None, r["ar_pvalue"]


def _hansen(df, c):
    d = sp.ivreg(f"y ~ x1 + (d + d2 ~ {'+'.join(ZS)})", df, cluster=c).diagnostics
    p = d.get("Hansen J p-value", NAN)
    return d["Hansen J statistic"], d["Hansen J df"], None, p


def _redundant(df, c):
    fit = sp.ivreg(f"y ~ x1 + (d ~ {'+'.join(ZS)})", df, cluster=c)
    r = sp.iv.iv_redundancy(fit, ZS[1:], data=df)
    return r.statistic, r.df, None, r.pvalue


def _orthog(df, c):
    fit = sp.ivreg(f"y ~ x1 + (d ~ {'+'.join(ZS)})", df, cluster=c)
    r = sp.iv.c_statistic(fit, ["z4", "z5"], data=df)
    return r["statistic"], r["df"], None, r["pvalue"]


def _gmm(df, c):
    Z = np.column_stack([df["x1"], df[ZS], np.ones(len(df))])
    X = np.column_stack([np.ones(len(df)), df["x1"], df["d"]])
    y = df["y"].to_numpy()
    return sp.gmm(
        lambda b, _: Z * (y - X @ b)[:, None],
        np.zeros(3),
        W=np.linalg.inv(Z.T @ Z / len(df)),
        vcov="cluster",
        cluster=df[c].to_numpy(),
        sandwich_weight="estimation",
        param_names=["_cons", "x1", "d"],
    )


def _ivpoisson(df, c):
    return sp.ivpoisson(df, "yc", ["x1"], "d", ZS, vce="cluster", cluster=c)


def _gmm_j(r):
    d = r.diagnostics
    return d["J_stat"], d["J_df"], None, d["J_p"]


def _ivpoisson_j(r):
    m = r.model_info
    return m["j_stat"], m["j_df"], None, m["j_pvalue"]


# case -> (function of data and cluster column, relative tolerance)
CASES = {
    "regress": (lambda df, c: _header(sp.regress(f"y ~ {RHS}", df, cluster=c)), 1e-9),
    "slogit": (
        lambda df, c: _info(sp.slogit(data=df, y="ym", x=XS, base=1, cluster=c)),
        1e-6,
    ),
    "hetprobit": (
        lambda df, c: _box(
            sp.hetprobit(data=df, y="yb", x=XS, het=["x1", "x2"], cluster=c).model_info[
                "wald"
            ]
        ),
        1e-6,
    ),
    "hetprobit_het": (
        lambda df, c: _box(
            sp.hetprobit(data=df, y="yb", x=XS, het=["x1", "x2"], cluster=c).model_info[
                "het_test_wald"
            ]
        ),
        1e-6,
    ),
    "hetregress": (
        lambda df, c: _box(
            sp.hetregress(data=df, y="y", x=XS, het=XS, cluster=c).model_info["wald"]
        ),
        1e-6,
    ),
    "hetregress_het": (
        lambda df, c: _box(
            sp.hetregress(data=df, y="y", x=XS, het=XS, cluster=c).model_info[
                "het_test_wald"
            ]
        ),
        1e-6,
    ),
    "ivreg_first": (_first_stage("x1 + x2 + x3 + x4 + (d", 0), 1e-9),
    "ivreg_first_d": (_first_stage("x1 + (d + d2", 0), 1e-9),
    "ivreg_first_d2": (_first_stage("x1 + (d + d2", 1), 1e-9),
    "cnsreg_test": (_cnsreg_test, 1e-9),
    "cnsreg_model": (_cnsreg_model, 1e-9),
    "ivprobit": (
        lambda df, c: _info(
            sp.ivprobit(df, "yb", XS[:4], "d", ["z1", "z2"], cluster=c)
        ),
        1e-6,
    ),
    "ivtobit": (
        lambda df, c: _info(sp.ivtobit(df, "yt", XS[:4], "d", ["z1", "z2"], cluster=c)),
        1e-6,
    ),
    "intreg_het": (
        lambda df, c: _info(
            sp.intreg(df, "ylo", "yhi", XS, cluster=c, het=["x1", "x2"])
        ),
        1e-6,
    ),
    "cox": (_cox, 1e-9),
    "xthtaylor": (_xthtaylor, 1e-9),
    "xtivreg_fe": (_xtivreg("fe"), 1e-9),
    "xtivreg_re": (_xtivreg("re"), 1e-9),
    "xtivreg_fd": (_xtivreg("fd"), 1e-9),
    "mundlak": (_mundlak, 1e-9),
    "xtoverid": (_xtoverid, 1e-9),
    "mixed": (_mixed, 1e-6),
    "suest": (_suest, 1e-9),
    "ivreg2_rklm": (_rk, 1e-9),
    "ivreg2_ar": (_ar, 1e-9),
    "ivreg2_j": (_hansen, 1e-9),
    "ivreg2_redundant": (_redundant, 1e-9),
    "ivreg2_orthog": (_orthog, 1e-9),
}


def _check(got, case, rtol):
    want = STATA.loc[case]
    stat, df, df_r, p = got
    np.testing.assert_allclose(stat, want["statistic"], rtol=rtol, err_msg=case)
    if np.isnan(want["statistic"]):
        assert p is None or np.isnan(p), case
        return
    if df is not None:
        assert df == want["df"], case
    if df_r is not None:
        assert df_r == want["df_r"], case
    if p is not None:
        # far out in the tail a p-value moves by statistic / 2 times as much
        tail = max(1.0, abs(want["statistic"]))
        np.testing.assert_allclose(p, want["p"], rtol=rtol * tail, err_msg=case)


@pytest.mark.parametrize("cluster", ["g", "h"])
@pytest.mark.parametrize("name", list(CASES))
def test_joint_test_matches_stata(name, cluster):
    fit, rtol = CASES[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = fit(_wald_data(), cluster)
    _check(got, f"{name}_{cluster}", rtol)


@pytest.mark.parametrize("cluster", ["g", "h"])
@pytest.mark.parametrize(
    "name, fit, j_test",
    [("gmm", _gmm, _gmm_j), ("ivpoisson", _ivpoisson, _ivpoisson_j)],
)
def test_gmm_weights_the_moments_stata_weights(name, fit, j_test, cluster):
    """Seven moments, four clusters: the estimate itself rests on the choice."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = fit(_wald_data(), cluster)
    # With four clusters the ivpoisson criterion is nearly flat: both programs
    # reach its value to 1e-10 and stop 1e-6 apart in the coefficient.
    flat = name == "ivpoisson" and cluster == "g"
    for part, value in (("b", r.params["d"]), ("se", r.std_errors["d"])):
        want = STATA.loc[f"{name}_{part}_{cluster}", "statistic"]
        np.testing.assert_allclose(value, want, rtol=2e-5 if flat else 1e-6)
    _check(j_test(r), f"{name}_j_{cluster}", 1e-6)


@pytest.mark.parametrize("cluster", ["g", "h"])
@pytest.mark.parametrize("base", [1, 2, 3])
def test_mlogtest_wald_matches_stata(base, cluster):
    df = _wald_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.mlogit(
            formula=f"ym ~ {RHS}", data=df, base_value=base, cluster=cluster
        )
        out = sp.mlogtest(fit, ["wald", "combine"], sets={"all": XS, "a": XS[:3]})
    wald = out["wald"].set_index("term")
    for name in ("all", "a"):
        row = wald.loc[name]
        _check(
            (row["chi2"], row["df"], None, row["pvalue"]),
            f"mlogit_{name}_b{base}_{cluster}",
            1e-6,
        )
    if base == 1:
        for _, row in out["combine"].iterrows():
            _check(
                (row["chi2"], row["df"], None, row["pvalue"]),
                f"mlogit_combine_{row['outcome1']}{row['outcome2']}_{cluster}",
                1e-6,
            )


@pytest.mark.parametrize("cluster", ["g", "h"])
def test_suest_iia_matches_stata(cluster):
    df = _wald_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.mlogit(formula=f"ym ~ {RHS}", data=df, cluster=cluster, tol=1e-12)
        out = sp.mlogtest(fit, "suest")["suest"]
    assert len(out) == 3
    for k, (_, row) in enumerate(out.iterrows(), start=1):
        _check(
            (row["chi2"], row["df"], None, row["pvalue"]),
            f"mlogit_iia_{k}_{cluster}",
            1e-6,
        )


@pytest.mark.parametrize(
    "case, leads, cluster",
    [("bjs5", 5, "state"), ("bjs5", 5, "id"), ("bjs4", 4, "cl2"), ("bjs4", 4, "cl3")],
)
def test_bjs_pretrend_matches_did_imputation(case, leads, cluster):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.did_imputation(
            _did_data(),
            y="y",
            group="id",
            time="t",
            first_treat="first",
            horizon=[0, 1, 2],
            pretrends=leads,
            cluster=cluster,
        )
    t = r.model_info["pretrend_test"]
    got = (t["f_statistic"], None, t["df_denom"], t["f_pvalue"])
    _check(got, f"{case}_{cluster}", 1e-9)


@pytest.mark.parametrize("cluster", ["state", "cl3", "id"])
def test_event_study_pretrend_matches_reghdfe(cluster):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.event_study(
            _did_data(),
            y="y",
            treat_time="first",
            time="t",
            unit="id",
            window=(-7, 3),
            cluster=cluster,
        )
        again = sp.pretrends_test(r)
    t = r.model_info["pretrend_test"]
    got = (t["statistic"], t["df"], t["df_denom"], t["pvalue"])
    _check(got, f"event_study_{cluster}", 1e-9)
    assert again["statistic"] == pytest.approx(t["statistic"], rel=1e-9)
    assert again["df"] == t["df"]


def test_didregress_granger_matches_xtdidregress():
    df = _did_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.didregress(
            df[df["state"] <= 4], y="y", treat="D1", group="state", time="t", id="id"
        )
    t = r.model_info["granger"]
    _check((t["F"], t["df"], t["df_denom"], t["pvalue"]), "granger_state", 1e-9)
