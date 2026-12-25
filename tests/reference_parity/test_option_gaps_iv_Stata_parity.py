"""IV kernels, weights and variances, IV count / binary / censored outcomes,
finite mixtures and the tests after ``mlogit``, by option value, against Stata.

References: ``_fixtures/_generate_option_gaps_iv_Stata.do`` (Stata 18,
``ivregress``, ``ivreg2``, ``weakiv``, ``weakivtest``, ``ivpoisson``,
``ivprobit``, ``ivtobit``, ``fmm``, SPost's ``mlogtest`` and ``listcoef``).
Closed forms and well converged maxima, so the tolerance is 1e-6 throughout.
"""

import csv
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
TOL = 1e-6


def _num(v):
    v = v.strip()
    return np.nan if v in ("", ".") else float(v)


REF = {}
with open(FX / "option_gaps_iv_Stata.csv", encoding="utf-8") as _fh:
    for _row in csv.DictReader(_fh):
        REF.setdefault(_row["key"], {})[_row["coef"]] = (
            _num(_row["b"]),
            _num(_row["se"]),
        )


@pytest.fixture(scope="module")
def df():
    d = pd.read_csv(FX / "option_gaps_ldv.csv")
    d["z2"] = d.z**2
    return d


def _check(key, params, std_errors, names):
    """Coefficients in units of their standard error or size, and standard
    errors, for the terms ``{Stata name: our name}``."""
    ref = {k: v for k, v in REF[key].items() if np.isfinite(v[1]) and v[1] > 0}
    if names is not None:
        assert set(names) <= set(ref), (key, sorted(ref))
        ref = {k: ref[k] for k in names}
    for stata, (b, se) in ref.items():
        ours = names[stata]
        assert abs(params[ours] - b) <= TOL * max(abs(b), se), (key, stata)
        assert std_errors[ours] == pytest.approx(se, rel=TOL), (key, stata)


LINEAR = {"w": "w", "x1": "x1", "_cons": "Intercept"}
KERNELS = {"bar": "bartlett", "par": "parzen", "qs": "quadraticspectral"}
FORMULA = "yc ~ x1 + (w ~ z + z2)"


@pytest.mark.parametrize("kernel", list(KERNELS))
@pytest.mark.parametrize(
    "key,kwargs",
    [
        ("h2", dict(small=False)),
        ("hs", dict(small=True)),
        ("hl", dict(method="liml", small=False)),
        # ivreg2's gmm2s prints the efficient-GMM variance, ivregress gmm
        # the sandwich (sp's default, compared below)
        ("hg", dict(method="gmm", small=False, gmm_vcov="efficient")),
    ],
)
def test_hac_kernels(df, key, kwargs, kernel):
    # ivreg2's bw(4) is hac_lags + 1
    r = sp.iv(
        FORMULA,
        df,
        robust="hac",
        hac_kernel=KERNELS[kernel],
        hac_lags=3,
        **kwargs,
    )
    _check(f"{key}_{kernel}", r.params, r.std_errors, LINEAR)


VCE = {
    "un": {},
    "ro": dict(robust="robust"),
    "cl": dict(cluster="g"),
}


@pytest.mark.parametrize("vce", list(VCE))
@pytest.mark.parametrize("method", ["2sls", "liml", "gmm"])
@pytest.mark.parametrize("small", [False, True])
def test_ivregress_variances(df, method, vce, small):
    kw = dict(VCE[vce])
    if method == "gmm" and vce == "un":
        # an explicit vce(unadjusted) keeps the robust weights and prints the
        # efficient variance; without vce() ivregress prints the sandwich
        kw["gmm_vcov"] = "efficient"
    r = sp.iv(FORMULA, df, method=method, small=small, **kw)
    _check(f"{'is' if small else 'iv'}_{method}_{vce}", r.params, r.std_errors, LINEAR)


@pytest.mark.parametrize(
    "key,kwargs",
    [
        ("gw_unro", dict(wmatrix="unadjusted", robust="robust")),
        ("gw_hacbar", dict(wmatrix="hac", hac_lags=3)),
        ("gw_hacpar", dict(wmatrix="hac", hac_lags=3, hac_kernel="parzen")),
        ("gw_hacqs", dict(wmatrix="hac", hac_lags=3, hac_kernel="quadraticspectral")),
        ("gw_ro", dict(robust="robust", gmm_vcov="efficient")),
    ],
)
def test_gmm_weight_matrices(df, key, kwargs):
    r = sp.iv(FORMULA, df, method="gmm", small=False, **kwargs)
    _check(key, r.params, r.std_errors, LINEAR)


def test_gmm_iterated(df):
    r = sp.iv(FORMULA, df, method="igmm", small=False, robust="robust")
    _check("gw_igmm", r.params, r.std_errors, LINEAR)


def test_fuller_robust(df):
    r = sp.iv(FORMULA, df, method="fuller", small=False, robust="robust")
    _check("iv_fuller", r.params, r.std_errors, LINEAR)


@pytest.mark.parametrize("key,vce", [("wf_robust", "HC1"), ("wf_cluster", None)])
def test_effective_f(df, key, vce):
    kw = dict(vcov=vce) if vce else dict(cluster="g")
    r = sp.effective_f_test(df, "w", ["z", "z2"], ["x1"], **kw)
    assert r["F_eff"] == pytest.approx(REF[key]["scalar"][0], rel=TOL)


@pytest.mark.parametrize(
    "key,kwargs",
    [
        ("iid", dict(test_vcov="classic")),
        ("ro", dict(test_vcov="robust")),
        ("cl", dict(test_vcov="cluster", cluster="g")),
    ],
)
def test_weak_instrument_tests(df, key, kwargs):
    r = sp.weakrobust(df, "yc", "w", ["z", "z2"], ["x1"], h0=0.3, **kwargs).to_dict()
    for ours, stata in {
        "ar_stat": "ar_chi2",
        "clr_stat": "clr_stat",
        "k_stat": "k_chi2",
        "j_stat": "j_chi2",
        "ar_pvalue": "ar_p",
        "k_pvalue": "k_p",
        "clr_pvalue": "clr_p",
    }.items():
        want = REF[f"wk_{key}_{stata}"]["scalar"][0]
        assert r[ours] == pytest.approx(want, rel=TOL), (key, stata)


COUNT = {"cntp:w": "w", "cntp:x1": "x1", "cntp:_cons": "_cons"}


@pytest.mark.parametrize("errors", ["additive", "multiplicative"])
@pytest.mark.parametrize("method", ["onestep", "twostep", "igmm"])
@pytest.mark.parametrize(
    "key,kwargs",
    [
        ("ip", {}),
        ("ic", dict(vce="cluster", cluster="g")),
        ("iw", dict(wmatrix="cluster", cluster="g", vce="robust")),
        ("iu", dict(wmatrix="unadjusted", vce="unadjusted")),
    ],
)
def test_ivpoisson(df, errors, method, key, kwargs):
    if method == "onestep" and key in ("iw", "iu"):
        pytest.skip("one-step GMM has no second-step weight matrix")
    r = sp.ivpoisson(
        df,
        "cntp",
        ["x1"],
        ["w"],
        ["z", "z2"],
        errors=errors,
        method=method,
        tol=1e-13,
        **kwargs,
    )
    _match(f"{key}_{errors}_{method}", r)


def _match(key, r):
    """As :func:`_check`, by the order-free nearest coefficient: every Stata
    row needs one of ours with the same estimate *and* standard error."""
    p = np.asarray(r.params, float)
    s = np.asarray(r.std_errors, float)
    rows = {k: v for k, v in REF[key].items() if np.isfinite(v[1]) and v[1] > 0}
    assert len(rows) >= 3
    used = set()
    for name, (b, se) in rows.items():
        hit = np.flatnonzero(
            (abs(p - b) <= TOL * max(abs(b), se)) & (abs(s - se) <= TOL * se)
        )
        assert len(hit) == 1, (key, name, b, se)
        used.add(int(hit[0]))
    assert len(used) == len(rows)


LDV_VCE = {
    "oi": {},
    "ro": dict(vce="robust"),
    "cl": dict(vce="cluster", cluster="g"),
    "two": dict(method="twostep"),
}


@pytest.mark.parametrize("vce", list(LDV_VCE))
def test_ivprobit(df, vce):
    r = sp.ivprobit(df, "ivb", ["x1"], ["w"], ["z", "z2"], **LDV_VCE[vce])
    _match(f"vp_{vce}", r)


@pytest.mark.parametrize("vce", list(LDV_VCE))
def test_ivtobit(df, vce):
    r = sp.ivtobit(df, "ivt", ["x1"], ["w"], ["z", "z2"], ll=0, **LDV_VCE[vce])
    _match(f"vt_{vce}", r)


FMM = {
    "oim": {},
    "robust": dict(vce="robust"),
    "cluster": dict(cluster="g"),
    "fw": dict(weights="fw", weights_as="frequency"),
    "pw": dict(weights="pw", weights_as="sampling"),
    "pois": dict(outcome="cntp", family="poisson"),
    "logit": dict(class_covariates="z"),
}


@pytest.mark.parametrize("key", list(FMM))
def test_fmm(df, key):
    kw = dict(FMM[key])
    y = kw.pop("outcome", "yc")
    r = sp.fmm(f"{y} ~ x1", df, 2, tol=1e-12, seed=1, **kw)
    ref = {k: v for k, v in REF[f"fm_{key}"].items() if v[1] > 0}

    # The classes have no intrinsic order: ours are sorted by mean, Stata's by
    # its starting values. Swapping them flips the sign of the class logit.
    def ours(swap):
        out = {}
        for name in ref:
            to = name.replace("1bn.", "1.").replace("1b.", "1.")
            if to.startswith("2.Class:"):
                term = to.split(":")[1]
                out[name] = (f"2.Class:{term}", -1.0 if swap else 1.0)
                continue
            j = 1 if "1.Class" in to else 2
            c = 3 - j if swap else j
            if to.startswith("/var"):
                out[name] = (f"/var(e.yc)#{c}.Class", 1.0)
            else:
                term = "x1" if "c.x1" in to else "_cons"
                out[name] = (f"{y}:{c}.Class#{term}", 1.0)
        return out

    def gap(m):
        return max(
            max(
                abs(sg * r.params[o] - ref[n][0]) / max(abs(ref[n][0]), ref[n][1]),
                abs(r.std_errors[o] / ref[n][1] - 1),
            )
            for n, (o, sg) in m.items()
        )

    assert min(gap(ours(False)), gap(ours(True))) <= TOL


@pytest.fixture(scope="module")
def multinomial(df):
    return sp.mlogit("wo ~ x1 + x2 + z", data=df)


@pytest.mark.parametrize(
    "stata,test",
    [
        ("lr", "lr"),
        ("wald", "wald"),
        ("combine", "combine"),
        ("lrcomb", "lrcombine"),
    ],
)
def test_mlogtest(multinomial, stata, test):
    tab = sp.mlogtest(multinomial, test=test)[test]
    ref = REF[f"ml_{stata}"]
    assert len(tab) * 3 == len(ref)
    for i, row in enumerate(tab.itertuples(), start=1):
        assert row.chi2 == pytest.approx(ref[f"{i}_1"][0], rel=TOL)
        assert row.df == ref[f"{i}_2"][0]
        assert row.pvalue == pytest.approx(ref[f"{i}_3"][0], rel=1e-5)


@pytest.mark.parametrize("test", ["hausman", "suest"])
def test_mlogtest_iia(multinomial, test):
    # hausman / suest on tightly converged fits: mlogtest itself refits the
    # smaller model at Stata's default tolerance
    tab = sp.mlogtest(multinomial, test=test)[test]
    assert len(tab) == 3
    for row in tab.itertuples():
        chi2, df = (
            REF[f"mt_{test}{part}_{row.term}"]["scalar"][0] for part in ("", "_df")
        )
        assert row.chi2 == pytest.approx(chi2, rel=TOL)
        assert row.df == df
        # no p-value for a negative Hausman statistic, as in Stata
        assert np.isnan(row.pvalue) == (chi2 < 0)


def _rows(key):
    ref = REF[key]
    n = max(int(k.split("_")[0]) for k in ref)
    m = max(int(k.split("_")[1]) for k in ref)
    return np.array(
        [[ref[f"{i}_{j}"][0] for j in range(1, m + 1)] for i in range(1, n + 1)]
    )


def _same_rows(table, columns, ref):
    """Each Stata row (without the constant) is one row of our table."""
    ours = table[table.term != "Intercept"][columns].to_numpy(float)
    ref = ref[np.isfinite(ref[:, : len(columns)]).all(axis=1), : len(columns)]
    assert len(ours) == len(ref)
    # coefficients can agree in size across rows, so pair on the whole row
    for row in ref:
        hit = [np.allclose(o, row, rtol=TOL, atol=1e-12) for o in ours]
        assert sum(hit) == 1, row


@pytest.mark.parametrize("pairs", ["all", "gt", "lt", "adjacent"])
def test_listcoef_pairs(multinomial, pairs):
    tab = sp.listcoef(multinomial, pairs=pairs).table
    cols = ["coefficient", "statistic", "p_value", "exp_b", "exp_b_sd_x"]
    _same_rows(tab, cols, _rows(f"lc_{pairs}"))


def test_listcoef_percent_after_mlogit(multinomial):
    tab = sp.listcoef(multinomial, kind="percent").table
    cols = ["coefficient", "statistic", "p_value", "pct", "pct_sd_x"]
    _same_rows(tab, cols, _rows("lc_percent"))


@pytest.mark.parametrize("model", ["ll", "lo"])
@pytest.mark.parametrize(
    "key,kwargs,extra",
    [
        ("all", {}, ["exp_b", "exp_b_sd_x"]),
        ("reverse", dict(reverse=True), ["exp_b", "exp_b_sd_x"]),
        ("percent", dict(kind="percent"), ["pct", "pct_sd_x"]),
        ("std", dict(kind="std"), ["b_sd_x", "b_sd_y", "b_sd_xy"]),
    ],
)
def test_listcoef_binary_and_ordinal(df, model, key, kwargs, extra):
    fit = (
        sp.logit("bin2 ~ x1 + x2 + z", df)
        if model == "ll"
        else sp.ologit("ord ~ x1 + x2 + z", df)
    )
    tab = sp.listcoef(fit, **kwargs).table
    cols = ["coefficient", "statistic", "p_value", *extra, "sd_x"]
    _same_rows(tab, cols, _rows(f"{model}_{key}"))
