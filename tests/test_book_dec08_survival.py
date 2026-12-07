"""Book problem reports of 2026-12-08: survival items.

* KM quantiles on a step that equals ``1 - p`` up to rounding (Guo-Fraser A2);
* ``sp.logrank_test(test=)``: Wilcoxon / Tarone-Ware / Peto-Peto-Prentice
  (Guo-Fraser C3);
* ``sp.survreg(start=)``: delayed entry (Jones C3);
* ``sp.survreg`` reads ``C()`` terms (Gould B1);
* ``sp.survreg(vce='opg')`` (Gould C4).

Every reference number is from Stata 18 on ``webuse cancer`` (embedded
below); the command is in the comment next to it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

# webuse cancer (Stata 18), 48 rows
_STUDYTIME = [1, 1, 2, 3, 4, 4, 5, 5, 8, 8, 8, 8, 11, 11, 12, 12, 15, 17, 22, 23,
              6, 6, 7, 9, 10, 11, 13, 15, 16, 19, 20, 22, 23, 32, 6, 10, 17, 19,
              24, 25, 25, 28, 28, 32, 33, 34, 35, 39]  # fmt: skip
_DIED = [1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0,
         1, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0,
         1, 0, 0, 0]  # fmt: skip
_DRUG = [1] * 20 + [2] * 14 + [3] * 14
_AGE = [61, 65, 59, 52, 56, 67, 63, 58, 56, 58, 52, 49, 50, 55, 49, 62, 51, 49,
        57, 52, 67, 65, 58, 56, 49, 61, 62, 50, 67, 50, 55, 58, 47, 52, 55, 54,
        60, 49, 58, 50, 55, 57, 48, 56, 60, 62, 48, 52]  # fmt: skip


@pytest.fixture
def cancer() -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "studytime": _STUDYTIME,
            "died": _DIED,
            "drug": _DRUG,
            "age": _AGE,
        }
    ).astype(float)
    # gen t0 = cond(mod(_n,2)==1, floor(studytime/3), 0)
    df["t0"] = np.where(np.arange(48) % 2 == 0, np.floor(df["studytime"] / 3), 0.0)
    df["agecat"] = (df["age"] >= 56).astype(int)
    return df


def _coef(fit, names):
    return np.array([fit.params[n] for n in names])


def _var(fit, names):
    return np.array([fit.std_errors[n] ** 2 for n in names])


_DRUG_TERMS = ["C(drug)[T.2.0]", "C(drug)[T.3.0]", "age", "_cons"]


# ---------------------------------------------------------------------------
# A2: KM quantile on a step equal to 1 - p up to rounding
# ---------------------------------------------------------------------------


def _km_step_data() -> pd.DataFrame:
    # deaths at 1..24 (S(24) = 136/160 = 0.85 exactly, computed as
    # 0.8500000000000002), deaths at 30..39, 126 censored at 50
    t = np.r_[np.arange(1, 25), np.arange(30, 40), np.full(126, 50.0)]
    e = np.r_[np.ones(34), np.zeros(126)].astype(int)
    return pd.DataFrame({"t": t, "e": e})


def test_km_quantile_takes_the_step_equal_to_one_minus_p():
    km = sp.kaplan_meier(_km_step_data(), "t", "e")
    q = km.quantiles([0.15, 0.20]).set_index("prob")
    # stset t, failure(e); stci, p(15) -> 24 [15, 38]; stci, p(20) -> 37 [22, .]
    assert q.loc[0.15, "time"] == 24.0
    assert q.loc[0.15, "ci_lower"] == 15.0
    assert q.loc[0.15, "ci_upper"] == 38.0
    assert q.loc[0.20, "time"] == 37.0
    assert q.loc[0.20, "ci_lower"] == 22.0
    assert np.isnan(q.loc[0.20, "ci_upper"])


def test_km_median_takes_the_step_equal_to_one_half():
    # 24 subjects, deaths at 1..12 then 15, 16, ten censored at 20: S(12) =
    # 12/24 comes out of the product as 0.5000000000000001
    df = pd.DataFrame({"t": np.r_[np.arange(1, 13), 15, 16, np.full(10, 20.0)],
                       "e": np.r_[np.ones(14), np.zeros(10)].astype(int)})  # fmt: skip
    km = sp.kaplan_meier(df, "t", "e")
    # stset t, failure(e); stci -> 12
    assert km.median_survival == 12.0
    assert km.quantiles(0.5)["time"].iloc[0] == 12.0


# ---------------------------------------------------------------------------
# C3: sts test, wilcoxon / tware / peto
# ---------------------------------------------------------------------------

# stset studytime, failure(died); sts test drug, <test> [strata(agecat)];
# di %20.15g r(chi2)
_STS_TEST = {
    "logrank": (30.1864162780902, 29.1364079044918),
    "wilcoxon": (23.4533245901265, 23.3056537114934),
    "tware": (26.7095579101174, 26.2069562901208),
    "peto": (25.2681835055221, 24.4217303712851),
}


@pytest.mark.parametrize("test", sorted(_STS_TEST))
def test_logrank_family_matches_sts_test(cancer, test):
    plain, stratified = _STS_TEST[test]
    res = sp.logrank_test(cancer, "studytime", "died", "drug", test=test)
    # printed to 15 significant digits
    assert res["test_statistic"] == pytest.approx(plain, rel=1e-12)
    assert res["df"] == 2 and res["test"] == test
    res_s = sp.logrank_test(
        cancer, "studytime", "died", "drug", test=test, strata="agecat"
    )
    assert res_s["test_statistic"] == pytest.approx(stratified, rel=1e-12)


def test_wilcoxon_table_matches_sts_test(cancer):
    res = sp.logrank_test(cancer, "studytime", "died", "drug", test="wilcoxon")
    # sts test drug, wilcoxon: observed 19 / 6 / 6, expected 7.25 / 8.20 /
    # 15.56, sum of ranks 385 / -118 / -267
    assert res["observed_events"] == {"1.0": 19.0, "2.0": 6.0, "3.0": 6.0}
    assert res["expected_events"]["1.0"] == pytest.approx(7.25, abs=5e-3)
    assert res["weighted_o_minus_e"]["1.0"] == pytest.approx(385.0, abs=1e-9)
    assert res["weighted_o_minus_e"]["2.0"] == pytest.approx(-118.0, abs=1e-9)
    assert res["weighted_o_minus_e"]["3.0"] == pytest.approx(-267.0, abs=1e-9)
    # identity: weighted O - E sums to zero across groups
    assert sum(res["weighted_o_minus_e"].values()) == pytest.approx(0.0, abs=1e-9)


def test_peto_is_not_fleming_harrington_rho_one(cancer):
    fh = sp.logrank_test(cancer, "studytime", "died", "drug", rho=1)
    # sts test drug, fh(1 0): 25.8353110746175 (the S(t-) weight)
    assert fh["test_statistic"] == pytest.approx(25.8353110746175, rel=1e-12)


def test_logrank_test_option_errors(cancer):
    with pytest.raises(MethodIncompatibility, match="not available"):
        sp.logrank_test(cancer, "studytime", "died", "drug", test="gehan")
    with pytest.raises(MethodIncompatibility, match="cannot be combined"):
        sp.logrank_test(cancer, "studytime", "died", "drug", test="peto", rho=1)


# ---------------------------------------------------------------------------
# B1: C() terms in survreg
# ---------------------------------------------------------------------------


def test_survreg_reads_factor_terms(cancer):
    fit = sp.survreg("studytime ~ C(drug) + age", data=cancer, event="died")
    # streg i.drug age, dist(weibull) time; mat list e(b) / e(V)
    b = [1.01296587565888, 1.45917023552232, -0.0671727546813179, 6.06072315779457]
    v = [0.0843273367324154, 0.079591431182487, 0.00042307375784311, 1.32905257745858]
    np.testing.assert_allclose(_coef(fit, _DRUG_TERMS), b, rtol=1e-8)
    # observed information from a finite-difference Hessian (models.md)
    np.testing.assert_allclose(_var(fit, _DRUG_TERMS), v, rtol=1e-6)
    assert fit.params["log(sigma)"] == pytest.approx(-0.557333333084025, rel=1e-8)


# ---------------------------------------------------------------------------
# C4: vce(opg)
# ---------------------------------------------------------------------------


def test_survreg_opg_weibull_aft(cancer):
    fit = sp.survreg(
        "studytime ~ age", data=cancer, event="died", dist="weibull", robust="opg"
    )
    # streg age, dist(weibull) time vce(opg): e(V)
    V = np.array(
        [
            [2.2872510739911, -0.0397228093031083, -0.0247309814573155],
            [-0.0397228093031083, 0.000695722788134547, 0.000419686718946487],
            [-0.0247309814573155, 0.000419686718946487, 0.0281029137277138],
        ]
    )
    # Stata's ln_p = -log(sigma): flip the sign of its covariances
    flip = np.diag([1.0, 1.0, -1.0])
    # the OPG uses scores only (no Hessian), so it is as tight as the point
    np.testing.assert_allclose(fit.data_info["var_cov"], flip @ V @ flip, rtol=1e-7)
    assert fit.model_info["vce"] == "opg"


@pytest.mark.parametrize(
    "dist, metric, ref",
    [
        # streg age i.drug, dist(weibull) nohr vce(opg): vecdiag(e(V))
        (
            "weibull",
            "ph",
            [0.341410079222451, 0.270462193847805, 0.00214887308644442,
             8.92486544678879, 0.0224631163478063],
        ),
        # streg age i.drug, dist(gompertz) nohr vce(opg)
        (
            "gompertz",
            "ph",
            [0.318103594569456, 0.301514980687209, 0.00208180892764361,
             7.22996657685213, 0.000768857852794189],
        ),
        # streg age i.drug, dist(lognormal) vce(opg)
        (
            "lognormal",
            "aft",
            [0.128079484324591, 0.0833448148464903, 0.000722952961787368,
             2.49163632772168, 0.0225861596797919],
        ),
    ],
)  # fmt: skip
def test_survreg_opg_matches_streg(cancer, dist, metric, ref):
    fit = sp.survreg(
        "studytime ~ age + C(drug)",
        data=cancer,
        event="died",
        dist=dist,
        metric=metric,
        vce="opg",
    )
    anc = {"weibull": "ln_p", "gompertz": "gamma", "lognormal": "log(sigma)"}[dist]
    np.testing.assert_allclose(
        _var(fit, _DRUG_TERMS + [anc]), ref, rtol=1e-6
    )  # Stata's own stopping point limits the agreement to about 1e-7


def test_survreg_opg_with_unshared_frailty(cancer):
    fit = sp.survreg(
        "studytime ~ age + C(drug)",
        data=cancer,
        event="died",
        dist="weibull",
        frailty="gamma",
        vce="opg",
    )
    # streg age i.drug, dist(weibull) time frailty(gamma) vce(opg)
    ref = [0.116969737628007, 0.0803927072701818, 0.000568566734875531,
           1.87875387406397, 0.0956301732395258, 8.32637362083]  # fmt: skip
    np.testing.assert_allclose(
        _var(fit, _DRUG_TERMS + ["log(sigma)", "log(theta)"]), ref, rtol=1e-6
    )


def test_survreg_opg_refusals(cancer):
    with pytest.raises(MethodIncompatibility, match="cluster"):
        sp.survreg(
            "studytime ~ age", data=cancer, event="died", vce="opg", cluster="drug"
        )
    with pytest.raises(MethodIncompatibility, match="shared"):
        sp.survreg(
            "studytime ~ age", data=cancer, event="died", vce="opg", shared="drug"
        )


# ---------------------------------------------------------------------------
# Jones C3: delayed entry
# ---------------------------------------------------------------------------

# stset studytime, failure(died) enter(time t0)
# qui streg age i.drug, dist(<d>) time; e(ll), e(b), vecdiag(e(V))
_ENTRY_REF = {
    "weibull": (
        -40.0115856670028,
        [1.0622935426483, 1.50829160333756, -0.0696507162262527, 6.13380726703957],
        [0.0994567337694077, 0.094940433038683, 0.000489205650620455,
         1.5367489881151],
    ),
    "exponential": (
        -43.5630137811575,
        [1.41442698039187, 1.82846867084058, -0.083608698205948, 6.72636260554121],
        [0.223103444436912, 0.219309281189881, 0.0011116467012603,
         3.59722245585212],
    ),
    "lognormal": (
        -40.5713125171364,
        [1.34450985538784, 1.60666586855028, -0.0825956527622776, 6.45969500977709],
        [0.111065601575705, 0.103642214531308, 0.000585298252654674,
         1.87999287292145],
    ),
    "loglogistic": (
        -40.7889730490468,
        [1.26521546247259, 1.62884233850569, -0.0781094024377236, 6.25161797904659],
        [0.105639692099875, 0.0990522898274914, 0.000558204836277375,
         1.72544263329032],
    ),
    # streg age i.drug, dist(gompertz) nohr
    "gompertz": (
        -39.464053081864,
        [-1.69795110625136, -2.71785722118303, 0.109306256028903, -8.79195139077715],
        [0.235575328821977, 0.346279924564425, 0.00129104848135059,
         4.5082332142186],
    ),
}  # fmt: skip


@pytest.mark.parametrize("dist", sorted(_ENTRY_REF))
def test_survreg_delayed_entry_matches_streg(cancer, dist):
    ll, b, v = _ENTRY_REF[dist]
    fit = sp.survreg(
        "Surv(t0, studytime, died) ~ age + C(drug)", data=cancer, dist=dist
    )
    assert fit.model_info["delayed_entry"] is True
    assert fit.model_info["ll_log_time"] == pytest.approx(ll, rel=1e-10)
    np.testing.assert_allclose(_coef(fit, _DRUG_TERMS), b, rtol=1e-7)
    # observed information from a finite-difference Hessian (models.md)
    np.testing.assert_allclose(_var(fit, _DRUG_TERMS), v, rtol=1e-6)


def test_survreg_delayed_entry_robust_and_frailty(cancer):
    robust = sp.survreg(
        "studytime ~ age + C(drug)",
        data=cancer,
        event="died",
        start="t0",
        robust="robust",
    )
    # streg age i.drug, dist(weibull) time vce(robust) (enter(time t0))
    ref = [0.085622978909645, 0.0951128687367778, 0.00039534019959587,
           1.15382118306613, 0.0234415682096323]  # fmt: skip
    np.testing.assert_allclose(
        _var(robust, _DRUG_TERMS + ["log(sigma)"]), ref, rtol=2e-6
    )  # sandwich uses the finite-difference Hessian twice (models.md)
    frail = sp.survreg(
        "studytime ~ age + C(drug)",
        data=cancer,
        event="died",
        start="t0",
        frailty="gamma",
    )
    # streg age i.drug, dist(weibull) time frailty(gamma) (enter(time t0))
    assert frail.model_info["ll_log_time"] == pytest.approx(
        -39.9306237247253, rel=1e-10
    )
    # the likelihood is flat in log(theta) here (SE 2.6), so the two
    # optimisers stop 1e-5 apart on it; the coefficients agree to 1e-5
    assert frail.params["log(theta)"] == pytest.approx(-1.69358693497833, abs=5e-5)
    assert frail.params["age"] == pytest.approx(-0.0714334156145122, rel=1e-5)


def test_survreg_zero_entry_is_no_truncation(cancer):
    plain = sp.survreg("studytime ~ age", data=cancer, event="died")
    zero = sp.survreg(
        "Surv(z, studytime, died) ~ age", data=cancer.assign(z=0.0), dist="weibull"
    )
    np.testing.assert_array_equal(plain.params.to_numpy(), zero.params.to_numpy())
    assert zero.model_info["delayed_entry"] is False


def test_survreg_entry_errors(cancer):
    with pytest.raises(MethodIncompatibility, match="entry time outside"):
        sp.survreg(
            "studytime ~ age",
            data=cancer.assign(t0=cancer["studytime"]),
            event="died",
            start="t0",
        )
    with pytest.raises(MethodIncompatibility, match="shared"):
        sp.survreg(
            "studytime ~ age", data=cancer, event="died", start="t0", shared="drug"
        )
    with pytest.raises(MethodIncompatibility, match="not in the data"):
        sp.survreg("studytime ~ age", data=cancer, event="died", start="nope")


def test_survreg_records_the_entry_column_name():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=200)})
    df["t0"] = rng.uniform(0, 0.5, 200)
    df["t"] = df.t0 + rng.exponential(np.exp(-0.5 * df.x))
    df["d"] = 1
    r = sp.survreg("Surv(t0, t, d) ~ x", data=df, dist="weibull")
    assert r.model_info["start"] == "t0"
