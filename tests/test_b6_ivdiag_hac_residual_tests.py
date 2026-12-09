"""HAC variance in sp.iv, actest's kernel options in sp.cumby_huizinga, and
the residual tests after two-step GMM (report
baum-modern-econometrics-stata 1.48.0, items C2-C4).

* C3: ``sp.iv(..., robust='hac', hac_lags=L)`` is ``ivregress ...,
  vce(hac kernel L)`` and, with ``small=False``, ``ivreg2 ..., robust
  bw(L + 1)``.
* C2: ``sp.cumby_huizinga(..., kernel=, bw=)`` is ``actest, ... kernel()
  bw()``.
* C4: ``sp.pagan_hall`` / ``sp.cumby_huizinga`` after ``method='gmm'`` use
  the GMM residuals, as ``ivhettest`` / ``actest`` after ``ivreg2 ...,
  gmm2s``.

Reference numbers: Stata 18 MP, ivreg2 4.1.12, ivhettest 1.2.1, actest
2.0.16, run 2026-12-09 on ``webuse lutkepohl`` (``tsset``) and on the CSV
bytes of ``_synthetic()`` (``import delimited ..., asdouble``; ``tsset t``).
Every number agrees to <= 7e-12 relative; the tests use 1e-9.
"""

import io
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

TOL = 1e-9
FL = "investment ~ (income ~ L1_income + L2_income)"
F1 = "y ~ x1 + x2 + (d1 ~ z1 + z2 + z3 + z4)"
F2 = "y ~ x1 + x2 + (d1 + d2 ~ z1 + z2 + z3 + z4)"

# webuse lutkepohl, 1960q1-1982q4 (investment of the first two quarters is
# not in the estimation sample of the lag-2 model)
_INCOME = [451, 465] + [
    485, 493, 509, 520, 521, 540, 548, 558, 574, 583, 591, 599, 610, 627,
    642, 653, 660, 694, 709, 734, 751, 763, 766, 779, 808, 785, 794, 799,
    799, 812, 837, 853, 876, 897, 922, 949, 979, 988, 1025, 1063, 1104,
    1131, 1137, 1178, 1211, 1256, 1290, 1314, 1346, 1385, 1416, 1436, 1462,
    1493, 1516, 1557, 1613, 1642, 1690, 1759, 1756, 1780, 1807, 1831, 1873,
    1897, 1910, 1943, 1976, 2018, 2040, 2070, 2121, 2132, 2199, 2253, 2276,
    2318, 2369, 2423, 2457, 2470, 2521, 2545, 2580, 2620, 2639, 2618, 2628,
    2651,
]  # fmt: skip
_INVESTMENT = [np.nan, np.nan] + [
    185, 192, 211, 202, 207, 214, 231, 229, 234, 237, 206, 250, 259, 263,
    264, 280, 282, 292, 286, 302, 304, 307, 317, 314, 306, 304, 292, 275,
    273, 301, 280, 289, 303, 322, 315, 339, 364, 371, 375, 432, 453, 460,
    475, 496, 494, 498, 526, 519, 516, 531, 573, 551, 538, 532, 558, 524,
    525, 519, 526, 510, 519, 538, 549, 570, 559, 584, 611, 597, 603, 619,
    635, 658, 675, 700, 692, 759, 782, 816, 844, 830, 853, 852, 833, 860,
    870, 830, 801, 824, 831, 830,
]  # fmt: skip


def _close(got, want):
    assert got == pytest.approx(want, rel=TOL, abs=0)


def _quiet(fn, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kw)


@pytest.fixture(scope="module")
def lut():
    d = pd.DataFrame({"investment": _INVESTMENT, "income": _INCOME}, dtype=float)
    d["L1_income"] = d["income"].shift(1)
    d["L2_income"] = d["income"].shift(2)
    return d.dropna().reset_index(drop=True)


def _synthetic() -> pd.DataFrame:
    """AR(1), heteroskedastic errors (the data of test_book_dec05r2_ivdiag)."""
    rng = np.random.default_rng(20261205)
    n = 200
    z = rng.normal(size=(n, 4))
    x1 = rng.normal(size=n)
    x2 = rng.uniform(size=n)
    e = np.zeros(n)
    eps = rng.normal(size=n) * (0.5 + np.abs(z[:, 0]))
    for t in range(n):
        e[t] = (0.4 * e[t - 1] if t else 0) + eps[t]
    v = 0.5 * e + rng.normal(size=n)
    w = rng.normal(size=n)
    d1 = 0.8 * z[:, 0] + 0.5 * z[:, 1] + 0.3 * z[:, 2] + 0.2 * z[:, 3] + 0.3 * x1 + v
    d2 = 0.3 * z[:, 0] - 0.6 * z[:, 1] + 0.5 * z[:, 3] + 0.4 * z[:, 2] + w + 0.3 * e
    y = 1 + 1.5 * d1 - 0.7 * d2 + 0.5 * x1 - 0.3 * x2 + e + 0.3 * z[:, 3]
    df = pd.DataFrame(
        dict(
            t=np.arange(1, n + 1),
            y=y,
            d1=d1,
            d2=d2,
            x1=x1,
            x2=x2,
            z1=z[:, 0],
            z2=z[:, 1],
            z3=z[:, 2],
            z4=z[:, 3],
            g=np.repeat(np.arange(40), 5),
        )
    ).round(8)
    return pd.read_csv(io.StringIO(df.to_csv(index=False)))


@pytest.fixture(scope="module")
def syn():
    return _synthetic()


def _vcov(res, names):
    V = pd.DataFrame(
        np.asarray(res.data_info["var_cov"]),
        index=res.params.index,
        columns=res.params.index,
    )
    return V.loc[names, names].to_numpy()


# ----------------------------------------------------------------------
#  C3: HAC variance of 2SLS / LIML / GMM
# ----------------------------------------------------------------------


def test_hac_2sls_matches_ivreg2_robust_bw(lut):
    # ivreg2 investment (income = L(1/2).income), robust bw(5)
    # = ivregress 2sls ..., vce(hac bartlett 4)
    res = _quiet(sp.iv, FL, data=lut, vce="hac", hac_lags=4, small=False)
    _close(res.params["income"], 0.29517950468345)
    _close(res.params["Intercept"], 72.5327326268182)
    V = _vcov(res, ["income", "Intercept"])
    _close(V[0, 0], 0.000090634618817801)
    _close(V[0, 1], -0.0928944261846726)
    _close(V[1, 1], 152.403292338591)
    _close(res.diagnostics["Hansen J statistic"], 2.64268822762121)
    # estat firststage after vce(hac bartlett 4): HAC F(2, 87)
    _close(res.diagnostics["First-stage F (income)"], 83977.8927646)
    assert res.data_info["inference"] == "z"
    assert res.model_info["hac_lags"] == 4


def test_hac_small_matches_ivregress_small(lut):
    # ivregress 2sls ..., vce(hac bartlett 4) small (= ivreg2 ..., small)
    for fit in (
        _quiet(sp.iv, FL, data=lut, vce="hac", hac_lags=4),
        _quiet(sp.ivreg, FL, data=lut, vce="hac", hac_lags=4),
    ):
        V = _vcov(fit, ["income", "Intercept"])
        _close(V[0, 0], 0.000092694496518388)
        _close(V[1, 1], 155.867003528083)


def test_hac_other_kernels_and_liml(lut):
    # ivregress liml ..., vce(hac parzen 3)
    res = _quiet(
        sp.iv, FL, data=lut, method="liml", robust="hac", hac_kernel="parzen",
        hac_lags=3, small=False,
    )  # fmt: skip
    _close(res.params["income"], 0.295173312679774)
    V = _vcov(res, ["income", "Intercept"])
    _close(V[0, 0], 0.000063055216171666)
    _close(V[1, 1], 103.677601253863)
    # ivregress 2sls ..., vce(hac quadraticspectral 2)
    res = _quiet(
        sp.iv, FL, data=lut, robust="hac", hac_kernel="quadraticspectral",
        hac_lags=2, small=False,
    )  # fmt: skip
    V = _vcov(res, ["income", "Intercept"])
    _close(V[0, 0], 0.000077133569604018)
    _close(V[1, 1], 126.947734845073)


def test_hac_gmm_matches_ivreg2_gmm2s_bw(lut):
    # ivreg2 ..., gmm2s robust bw(3): robust='hac' selects the HAC weight
    res = _quiet(
        sp.iv, FL, data=lut, method="gmm", robust="hac", hac_lags=2,
        gmm_vcov="efficient", small=False,
    )  # fmt: skip
    _close(res.params["income"], 0.29334645910157)
    V = _vcov(res, ["income", "Intercept"])
    _close(V[0, 0], 0.0000615768503758)
    _close(V[1, 1], 99.9399525317377)
    _close(res.diagnostics["Hansen J statistic"], 2.97943077873424)
    # estat firststage after ivregress gmm, wmatrix(hac bartlett 2)
    # vce(hac bartlett 2)
    _close(res.diagnostics["First-stage F (income)"], 87356.2868906)


def test_hac_two_endogenous_matches_ivreg2(syn):
    # ivreg2 y x1 x2 (d1 = z1 z2 z3 z4), robust bw(4)
    res = _quiet(sp.iv, F1, data=syn, robust="hac", hac_lags=3, small=False)
    V = _vcov(res, ["d1", "x1", "x2", "Intercept"])
    _close(V[0, 0], 0.0235679614678982)
    _close(V[1, 0], -0.0135399272646717)
    _close(V[2, 2], 0.111231437503204)
    _close(V[3, 3], 0.0519255276004552)
    _close(res.diagnostics["Hansen J statistic"], 10.7020635102981)


def test_hac_refusals(lut):
    lut = lut.assign(g=np.arange(len(lut)) % 5, w=1.0 + np.arange(len(lut)) % 3)
    bad = [
        dict(vce="hac"),  # no lags
        dict(vce="hac", hac_lags=0),
        dict(vce="hac", hac_lags=200),  # more lags than rows
        dict(vce="hac", hac_lags=2, absorb="g"),
        dict(vce="hac", hac_lags=2, weights="w"),
        dict(vce="hac", hac_lags=2, weights="w", weights_as="frequency"),
        dict(vce="hac", hac_lags=2, method="jive"),
        dict(robust="hac", hac_lags=2, method="gmm", wmatrix="robust"),
        dict(hac_lags=2),  # lags without a HAC request
    ]
    for kw in bad:
        with pytest.raises(MethodIncompatibility):
            _quiet(sp.iv, FL, data=lut, **kw)
    with pytest.raises(MethodIncompatibility):
        _quiet(sp.iv, FL, data=lut, robust="hac", hac_lags=2, cluster="g")


# ----------------------------------------------------------------------
#  C2: actest with kernel() and bw()
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "kw, want",
    [
        # actest, lags(8): no kernel
        (dict(q=0, s=8, vce="iid"), 73.2172399326504),
        # actest, lags(8) robust bw(4) kernel(bartlett): the book's call
        (dict(q=0, s=8, vce="robust", kernel="bartlett", bw=4), 11.6968801941697),
        # actest, lags(8) bw(4) kernel(bartlett): AC, not robust
        (dict(q=0, s=8, vce="iid", kernel="bartlett", bw=4), 27.6913369082165),
        # actest, lags(3 6) robust bw(3) kernel(parzen)
        (dict(q=2, s=4, vce="robust", kernel="parzen", bw=3), 15.8947827335057),
        # actest, lags(4) robust bw(2.5) kernel(qs)
        (dict(q=0, s=4, vce="robust", kernel="qs", bw=2.5), 14.5831697728376),
        # actest, lags(4) robust bw(3) kernel(thann)
        (dict(q=0, s=4, vce="robust", kernel="thann", bw=3), 14.771099583889),
        # actest, lags(4) robust bw(2.5) kernel(bartlett): real bandwidth
        (dict(q=0, s=4, vce="robust", kernel="bartlett", bw=2.5), 16.0746257107619),
    ],
)
def test_cumby_huizinga_kernel_matches_actest(lut, kw, want):
    # after ivreg2 investment (income = L(1/2).income), robust bw(5)
    fit = _quiet(sp.iv, FL, data=lut, vce="hac", hac_lags=4, small=False)
    out = sp.cumby_huizinga(fit, d_weight="efficient", **kw)
    _close(out["statistic"], want)
    assert out["df"] == kw["s"]


def test_cumby_huizinga_indefinite_psi_matches_actest(lut):
    # actest, lags(2 5) bw(2) kernel(truncated): Psi has a negative
    # eigenvalue; actest replaces it by its absolute value in Psi itself
    fit = _quiet(sp.iv, FL, data=lut, vce="hac", hac_lags=4, small=False)
    out = sp.cumby_huizinga(
        fit, q=1, s=4, vce="iid", kernel="truncated", bw=2, d_weight="efficient"
    )
    assert out["psd_adjusted"] is True
    _close(out["statistic"], 18.0717312117786)


def test_cumby_huizinga_kernel_on_synthetic(syn):
    fit = _quiet(sp.iv, F1, data=syn, robust="hac", hac_lags=3, small=False)
    # actest, lags(4) robust bw(5) kernel(parzen)
    out = sp.cumby_huizinga(
        fit, 0, 4, vce="robust", kernel="parzen", bw=5, d_weight="efficient"
    )
    _close(out["statistic"], 15.6874493830105)
    # actest, lags(1 3) bw(2) kernel(tukey-hanning)
    out = sp.cumby_huizinga(
        fit, 0, 3, vce="iid", kernel="tukey-hanning", bw=2, d_weight="efficient"
    )
    _close(out["statistic"], 16.0979629705558)


def test_cumby_huizinga_kernel_refusals(lut):
    fit = _quiet(sp.iv, FL, data=lut)
    for kw in (
        dict(kernel="bartlett"),
        dict(bw=3),
        dict(kernel="daniell", bw=3),
        dict(kernel="bartlett", bw=-1),
        dict(kernel="bartlett", bw=200),
    ):
        with pytest.raises(MethodIncompatibility):
            sp.cumby_huizinga(fit, s=2, **kw)


# ----------------------------------------------------------------------
#  C4: residual tests after two-step GMM
# ----------------------------------------------------------------------


def test_pagan_hall_after_gmm_matches_ivhettest(syn):
    # ivreg2 y x1 x2 (d1 = z1 z2 z3 z4), gmm2s robust
    gmm = _quiet(sp.iv, F1, data=syn, method="gmm", robust="hc1", small=False)
    _close(gmm.params["d1"], 1.21535975849067)
    out = sp.pagan_hall(gmm)  # ivhettest, all
    assert out["estimator"] == "gmm" and out["df"] == 6
    _close(out["statistic"], 2.84876714824089)
    _close(out["ph_normal"], 3.38258345532668)
    _close(out["white_koenker"], 3.10307466389025)
    _close(out["breusch_pagan"], 3.91534074742904)
    out = sp.pagan_hall(gmm, "fitsq")  # ivhettest, fitsq all
    _close(out["statistic"], 0.395378944193919)
    _close(out["ph_normal"], 0.460862891007371)
    _close(out["white_koenker"], 0.396188560557169)
    _close(out["breusch_pagan"], 0.499895549683624)


def test_pagan_hall_after_cluster_and_hac_gmm(syn):
    # ivreg2 y x1 x2 (d1 d2 = z1 z2 z3 z4), gmm2s cluster(g); ivhettest, ivsq all
    gmm = _quiet(sp.iv, F2, data=syn, method="gmm", cluster="g", small=False)
    out = sp.pagan_hall(gmm, "ivsq")
    assert out["df"] == 12
    _close(out["statistic"], 15.4556406624046)
    _close(out["ph_normal"], 22.1022358074096)
    _close(out["white_koenker"], 27.0064462049731)
    _close(out["breusch_pagan"], 45.3999414227729)
    # ivreg2 y x1 x2 (d1 = z1 z2 z3 z4), gmm2s robust bw(3); ivhettest, fitlev all
    gmm = _quiet(
        sp.iv, F1, data=syn, method="gmm", wmatrix="hac", hac_lags=2, small=False
    )
    out = sp.pagan_hall(gmm, "fitlev")
    _close(out["statistic"], 0.392566693727997)
    _close(out["ph_normal"], 0.433023719793665)
    _close(out["white_koenker"], 0.385220243294989)
    _close(out["breusch_pagan"], 0.492873052979831)


def test_cumby_huizinga_after_gmm_matches_actest(lut, syn):
    # ivreg2 investment (income = L(1/2).income), gmm2s robust bw(3)
    gmm = _quiet(
        sp.iv, FL, data=lut, method="gmm", robust="hac", hac_lags=2, small=False
    )
    eff = dict(d_weight="efficient")
    out = sp.cumby_huizinga(gmm, 0, 4, vce="robust", **eff)  # lags(4) robust
    assert out["estimator"] == "gmm"
    _close(out["statistic"], 37.0020869976315)
    out = sp.cumby_huizinga(gmm, 0, 4, vce="robust", kernel="bartlett", bw=3, **eff)
    _close(out["statistic"], 13.7022846632996)
    out = sp.cumby_huizinga(gmm, 1, 3, vce="iid", **eff)
    _close(out["statistic"], 22.8377523615097)
    # ivreg2 y x1 x2 (d1 = z1 z2 z3 z4), gmm2s robust
    gmm = _quiet(sp.iv, F1, data=syn, method="gmm", robust="hc1", small=False)
    out = sp.cumby_huizinga(gmm, 0, 3, vce="robust", **eff)
    _close(out["statistic"], 18.053912475165)
    out = sp.cumby_huizinga(gmm, 1, 3, vce="robust", kernel="bartlett", bw=3, **eff)
    _close(out["statistic"], 4.32315826979836)


def test_gmm_residual_tests_refusals(lut):
    lut = lut.assign(g=np.arange(len(lut)) % 5, w=1.0 + np.arange(len(lut)) % 3)
    with pytest.raises(MethodIncompatibility):
        sp.pagan_hall(_quiet(sp.iv, FL, data=lut, method="gmm", weights="w"))
    with pytest.raises(MethodIncompatibility):
        sp.pagan_hall(_quiet(sp.iv, FL, data=lut, method="gmm", absorb="g"))
    with pytest.raises(MethodIncompatibility):
        sp.cumby_huizinga(_quiet(sp.iv, FL, data=lut, method="liml"))
    # the GMM design is kept apart from the k-class one that the WRE / CR2 /
    # Conley helpers read
    gmm = _quiet(sp.iv, FL, data=lut, method="gmm")
    assert "iv" not in gmm.data_info and "iv_gmm" in gmm.data_info


@pytest.mark.parametrize(
    "bw, lm, wald_f",
    [
        # ivreg2 investment (income = L(1/2).income), robust bw(5) / bw(3)
        (5, 11.1200426405943, 83977.8927591997),
        (3, 17.9971653556819, 87356.2868883277),
    ],
)
def test_hac_rank_statistics_match_ivreg2(lut, bw, lm, wald_f):
    # e(idstat) and e(widstat): the Kleibergen-Paap rk statistics take the
    # fit's kernel and lags (they stayed heteroskedasticity-robust before)
    res = _quiet(sp.iv, FL, data=lut, robust="hac", small=False, hac_lags=bw - 1)
    assert res.diagnostics["KP rk cov type"].startswith("HAC")
    _close(res.diagnostics["KP rk LM"], lm)
    _close(res.diagnostics["KP rk Wald F"], wald_f)


@pytest.mark.parametrize(
    "kernel, first_stage_f",
    [("parzen", 78733.6360162891), ("quadraticspectral", 92124.1168466433)],
)
def test_hac_rank_statistics_use_the_requested_kernel(lut, kernel, first_stage_f):
    # ivreg2 ..., robust bw(3) kernel(parzen | qs): its e(idstat) / e(widstat)
    # are the Bartlett ones whatever kernel() says (17.997 / 87356.287 for
    # all three), while its own first-stage F uses the kernel. With one
    # endogenous regressor the rk Wald F is that first-stage F, so ours
    # equals ivreg2's e(first) F, not its e(widstat).
    res = _quiet(
        sp.iv, FL, data=lut, robust="hac", small=False, hac_lags=2, hac_kernel=kernel
    )
    assert res.diagnostics["KP rk Wald F"] == pytest.approx(first_stage_f, rel=1e-8)
