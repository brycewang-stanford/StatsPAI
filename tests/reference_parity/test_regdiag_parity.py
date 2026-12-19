"""``sp.dwtest``, ``sp.gqtest`` and the regression tests of ``sp.estat``
against R (lmtest, CompQuadForm, car, tseries) and Stata 18.

One data file, ``_fixtures/regdiag_data.csv`` (150 time-ordered rows, four
decimals, written by ``_generate_regdiag_data.py``), read as the same bytes
by ``_generate_regdiag_R.R`` (``regdiag_R.json``), by
``_generate_regdiag_Stata.do`` (``regdiag_Stata.txt``) and here. The
model is ``y ~ x1 + x2 + d`` on all rows, or on the first 60 (``short``).

Tolerances. Every statistic is a closed form of least-squares fits, so the
budget is 1e-9 relative unless a line says otherwise:

* The exact Durbin-Watson p-value is a numerical inversion on both sides.
  ``lmtest::dwtest(exact=TRUE)`` sums 15 terms of Pan's series by default and
  is then accurate to about 3e-4 relative on these data; with
  ``iterations=5000`` it agrees with ``CompQuadForm::imhof`` and with the
  value here to 1e-9. The default call is pinned at the accuracy R has.
* ``lmtest``'s Pan series converges slowly in the 150-row regression: with
  5000 terms it is still 9e-6 away from Imhof's value (and 1.4e-6 away
  with 500000), so that one comparison is at 2e-5 and Imhof's is the tight
  one.
* Stata's ``estat ovtest`` and ``estat imtest`` are accurate to about 1e-6
  only. The same statistics computed in Stata from explicit ``double``
  variables and ``regress`` (the ``*_byhand`` keys of the fixture) agree
  with the values here to 1e-9, and so does R; the built-in commands are
  compared at 5e-6.
* ``estat bgodfrey, small`` reports the chi-squared statistic divided by
  the number of lags. ``version='fstat'`` here is the F statistic of the
  auxiliary regression, which is ``lmtest::bgtest(type='F')`` and what Stata
  reports for ``estat durbinalt, small``; Stata's number is rebuilt from the
  chi-squared form.
* ``bgtest(fill=NA)`` uses the uncentred R-squared of the shortened
  auxiliary regression and Stata's ``nomiss0`` the centred one;
  ``fill='drop'`` is Stata's, and R's is not compared.
* p-values in the far tail are compared with an absolute floor of 1e-15.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from scipy import stats

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
REL = 1e-9


def close(got, want, rel=REL):
    assert float(got) == pytest.approx(float(want), rel=rel, abs=1e-15)


@pytest.fixture(scope="module")
def R():
    return json.loads((FIX / "regdiag_R.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def S():
    out = {}
    text = (FIX / "regdiag_Stata.txt").read_text(encoding="utf-8")
    for line in text.splitlines()[2:]:
        key, value = line.split()
        out[key] = float(value)
    return out


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "regdiag_data.csv")


@pytest.fixture(scope="module")
def fit(data):
    return sp.regress("y ~ x1 + x2 + d", data=data)


@pytest.fixture(scope="module")
def fit_short(data):
    return sp.regress("y ~ x1 + x2 + d", data=data.iloc[:60])


def E(fit, test, **kw):
    return sp.estat(fit, test, print_results=False, **kw)


# ------------------------------------------------------------ Durbin-Watson

ALTS = [("greater", "greater"), ("less", "less"), ("two-sided", "two.sided")]


@pytest.mark.parametrize("alt, r_alt", ALTS)
@pytest.mark.parametrize("which", ["short", "full"])
def test_dwtest_normal_approximation(R, fit, fit_short, which, alt, r_alt):
    res = {"short": fit_short, "full": fit}[which]
    ref = R["dwtest"][which][f"normal_{r_alt}"]
    out = sp.dwtest(res, alternative=alt, exact=False)
    assert out["method"] == "normal"
    close(out["statistic"], ref["statistic"], 1e-12)
    close(out["pvalue"], ref["pvalue"])


@pytest.mark.parametrize("alt, r_alt", ALTS)
@pytest.mark.parametrize("which", ["short", "full"])
def test_dwtest_exact_matches_converged_pan_and_imhof(
    R, fit, fit_short, which, alt, r_alt
):
    res = {"short": fit_short, "full": fit}[which]
    ref = R["dwtest"][which]
    out = sp.dwtest(res, alternative=alt, exact=True)
    assert out["method"] == "exact"
    close(out["statistic"], ref["imhof"]["statistic"], 1e-12)
    lower = ref["imhof"]["lower"]  # CompQuadForm::imhof
    want = {"greater": lower, "less": 1 - lower, "two-sided": 2 * min(lower, 1 - lower)}
    # both sides integrate numerically and return a tail as 1 - (the other
    # tail): absolute 1e-12, which is 6e-8 of the smallest p-value here
    assert out["pvalue"] == pytest.approx(want[alt], rel=REL, abs=1e-12)
    # lmtest::dwtest(exact = TRUE, iterations = 5000): converged in the short
    # series, 9e-6 short of convergence in the long one
    pan = {"short": REL, "full": 2e-5}[which]
    close(out["pvalue"], ref[f"pan5000_{r_alt}"]["pvalue"], pan)


@pytest.mark.parametrize("alt, r_alt", ALTS)
def test_dwtest_default_follows_r_rule(R, fit, fit_short, alt, r_alt):
    # below 100 observations: exact. R's default 15 terms of Pan's series
    # are 3.5e-4 away from the converged value on these data.
    short = sp.dwtest(fit_short, alternative=alt)
    assert short["method"] == "exact"
    close(short["pvalue"], R["dwtest"]["short"][f"default_{r_alt}"]["pvalue"], 1e-3)
    # 100 or more: the normal approximation, a closed form
    full = sp.dwtest(fit, alternative=alt)
    assert full["method"] == "normal"
    close(full["pvalue"], R["dwtest"]["full"][f"default_{r_alt}"]["pvalue"])


def test_dwtest_intercept_only(R, data):
    ref = R["dwtest"]["short_intercept_only"]
    res = sp.regress("y ~ 1", data=data.iloc[:60])
    close(sp.dwtest(res, exact=False)["pvalue"], ref["normal_greater"]["pvalue"])
    close(sp.dwtest(res)["pvalue"], ref["imhof"]["lower"])
    close(sp.dwtest(res)["pvalue"], ref["default_greater"]["pvalue"], 1e-3)


def test_dwatson_statistic_matches_stata(S, R, fit):
    out = E(fit, "dwatson")
    close(out["statistic"], S["dwatson.d"], 1e-12)
    close(out["pvalue"], R["dwtest"]["full"]["default_greater"]["pvalue"])


# ---------------------------------------------------------- Goldfeld-Quandt

GQ = {
    "default": {},
    "by_x1": dict(order_by="x1"),
    "by_x1_less": dict(order_by="x1", alternative="less"),
    "by_x1_two": dict(order_by="x1", alternative="two-sided"),
    "by_x1_point04": dict(order_by="x1", point=0.4),
    "by_x1_point50": dict(order_by="x1", point=50),
    "by_x1_frac02": dict(order_by="x1", fraction=0.2),
    "by_x1_frac31": dict(order_by="x1", fraction=31),
    "by_x1_point50_frac20": dict(order_by="x1", point=50, fraction=20),
    "by_x1_point04_frac015": dict(order_by="x1", point=0.4, fraction=0.15),
    "by_x2_two": dict(order_by="x2", alternative="two-sided"),
    "time_point03_frac01_two": dict(point=0.3, fraction=0.1, alternative="two-sided"),
}


@pytest.mark.parametrize("key", sorted(GQ))
def test_gqtest_matches_lmtest(R, fit, key):
    ref = R["gqtest"][key]
    out = sp.gqtest(fit, **GQ[key])
    assert (out["df1"], out["df2"]) == (ref["df1"], ref["df2"])
    close(out["statistic"], ref["statistic"])
    close(out["pvalue"], ref["pvalue"])


def test_gqtest_orders_by_an_external_series(R, fit, data):
    ref = R["gqtest"]["by_external"]
    key = (data["x1"] * data["x2"] - data["t"] / 50).to_numpy()
    out = sp.gqtest(fit, order_by=key)
    assert (out["df1"], out["df2"]) == (ref["df1"], ref["df2"])
    close(out["statistic"], ref["statistic"])
    close(out["pvalue"], ref["pvalue"])


def test_estat_gqtest_is_the_same_test(R, fit):
    out = E(fit, "gqtest", variables="x1")
    close(out["statistic"], R["gqtest"]["by_x1"]["statistic"])
    close(out["pvalue"], R["gqtest"]["by_x1"]["pvalue"])


# ------------------------------------------------- sp.estat: Breusch-Pagan


@pytest.mark.parametrize(
    "key, kw",
    [
        ("bptest_koenker", {}),
        ("bptest_normal", dict(version="normal")),
        ("bptest_koenker_x1", dict(variables=["x1"])),
        ("bptest_normal_x1_d", dict(variables=["x1", "d"], version="normal")),
    ],
)
def test_hettest_matches_bptest(R, fit, key, kw):
    ref = R["estat"][key]
    out = E(fit, "hettest", **kw)
    assert out["df"] == ref["df"]
    close(out["statistic"], ref["statistic"])
    close(out["pvalue"], ref["pvalue"])


@pytest.mark.parametrize(
    "key, kw",
    [
        ("default", dict(version="stata")),
        ("default", dict(variables="fitted", version="normal")),
        ("rhs", dict(version="normal")),
        ("rhs", dict(rhs=True, version="normal")),
        ("iid", dict(variables="fitted")),
        ("rhs_iid", {}),
        ("x1_d", dict(variables=["x1", "d"], version="stata")),
        ("x1_iid", dict(variables=["x1"])),
    ],
)
def test_hettest_matches_stata(S, fit, key, kw):
    out = E(fit, "hettest", **kw)
    assert out["df"] == S[f"hettest.{key}.df"]
    close(out["statistic"], S[f"hettest.{key}.stat"])
    close(out["pvalue"], S[f"hettest.{key}.p"])


@pytest.mark.parametrize(
    "key, kw", [("rhs_fstat", {}), ("fstat", dict(variables="fitted"))]
)
def test_hettest_f_form_matches_stata(S, fit, key, kw):
    out = E(fit, "hettest", version="fstat", **kw)
    assert (out["df1"], out["df2"]) == (
        S[f"hettest.{key}.df"],
        S[f"hettest.{key}.df_r"],
    )
    close(out["statistic"], S[f"hettest.{key}.stat"])
    close(out["pvalue"], S[f"hettest.{key}.p"])


# ----------------------------------------------- sp.estat: White and imtest


def test_white_matches_bptest_on_squares_and_products(R, S, fit):
    out = E(fit, "white")
    ref = R["estat"]["white"]
    assert out["df"] == ref["df"] == S["white.df"]
    close(out["statistic"], ref["statistic"])
    close(out["pvalue"], ref["pvalue"])
    # Stata's own two computations differ by 4e-9
    close(out["statistic"], S["white.chi2"], 1e-7)
    close(out["pvalue"], S["white.p"], 1e-7)


def test_imtest_decomposition_matches_stata(S, fit):
    out = E(fit, "imtest")
    close(out["statistic"], S["imtest.chi2_h"], 1e-7)
    # explicit double-precision variables in Stata
    close(out["skewness"], S["imtest_byhand.chi2_s"])
    close(out["kurtosis"], S["imtest_byhand.chi2_k"])
    # estat imtest itself: single-precision temporaries
    close(out["skewness"], S["imtest.chi2_s"], 5e-6)
    close(out["kurtosis"], S["imtest.chi2_k"], 5e-6)
    close(out["total"], S["imtest.chi2_t"], 5e-6)
    assert out["df"] == S["imtest.df_h"]
    assert out["total_df"] == S["imtest.df_t"]
    assert tuple(out["table"]["df"]) == tuple(S[f"imtest.df_{part}"] for part in "hskt")


# ------------------------------------------------------- sp.estat: RESET


@pytest.mark.parametrize(
    "key, powers",
    [("reset_fitted_2", 2), ("reset_fitted_23", 3), ("reset_fitted_234", 4)],
)
def test_reset_matches_resettest(R, fit, key, powers):
    ref = R["estat"][key]
    out = E(fit, "reset", powers=powers)
    assert [out["df1"], out["df2"]] == ref["df"]
    close(out["statistic"], ref["statistic"], 1e-8)
    close(out["pvalue"], ref["pvalue"], 1e-8)


@pytest.mark.parametrize(
    "key, kw",
    [
        ("ovtest", dict(version="stata")),
        ("ovtest", dict(powers=4)),
        ("ovtest_rhs", dict(rhs=True, powers=4)),
    ],
)
def test_reset_matches_ovtest(S, fit, key, kw):
    out = E(fit, "ovtest", **kw)
    assert (out["df1"], out["df2"]) == (S[f"{key}.df"], S[f"{key}.df_r"])
    # regress + test on explicit double variables in Stata
    close(out["statistic"], S[f"{key}_byhand.F"], 1e-8)
    close(out["pvalue"], S[f"{key}_byhand.p"], 1e-8)
    # estat ovtest itself
    close(out["statistic"], S[f"{key}.F"], 5e-6)
    close(out["pvalue"], S[f"{key}.p"], 5e-6)


def test_reset_on_regressors_matches_explicit_lm(R, fit):
    ref = R["estat"]["reset_rhs_234"]
    out = E(fit, "reset", rhs=True, powers=4)
    assert [out["df1"], out["df2"]] == ref["df"]
    close(out["statistic"], ref["statistic"], 1e-8)
    close(out["pvalue"], ref["pvalue"], 1e-8)


# -------------------------------------------- sp.estat: serial correlation


@pytest.mark.parametrize("lags", [1, 2, 3])
def test_bgodfrey_durbinalt_archlm_match_stata(S, fit, lags):
    bg = E(fit, "bgodfrey", lags=lags)
    close(bg["statistic"], S[f"bgodfrey.{lags}.chi2"])
    close(bg["pvalue"], S[f"bgodfrey.{lags}.p"])
    # estat bgodfrey, small: chi2 / lags on F(lags, n - k - lags)
    small = bg["statistic"] / lags
    close(small, S[f"bgodfrey.{lags}.F"])
    close(stats.f.sf(small, lags, 150 - 4 - lags), S[f"bgodfrey.{lags}.F_p"])
    drop = E(fit, "bgodfrey", lags=lags, fill="drop")
    close(drop["statistic"], S[f"bgodfrey.{lags}.nomiss0_chi2"])
    close(drop["pvalue"], S[f"bgodfrey.{lags}.nomiss0_p"])
    da = E(fit, "durbinalt", lags=lags)
    close(da["statistic"], S[f"durbinalt.{lags}.chi2"])
    close(da["pvalue"], S[f"durbinalt.{lags}.p"])
    da_f = E(fit, "durbinalt", lags=lags, version="fstat")
    close(da_f["statistic"], S[f"durbinalt.{lags}.F"])
    close(da_f["pvalue"], S[f"durbinalt.{lags}.F_p"])
    arch = E(fit, "archlm", lags=lags)
    close(arch["statistic"], S[f"archlm.{lags}.chi2"])
    close(arch["pvalue"], S[f"archlm.{lags}.p"])


def test_bgodfrey_matches_bgtest(R, fit):
    ref = R["estat"]
    for key, kw in (
        ("bg1_chisq", dict(lags=1)),
        ("bg3_chisq", dict(lags=3)),
        ("bg3_F", dict(lags=3, version="fstat")),
    ):
        out = E(fit, "bgodfrey", **kw)
        close(out["statistic"], ref[key]["statistic"])
        close(out["pvalue"], ref[key]["pvalue"])


# ------------------------------------------------ sp.estat: the remainder


def test_vif_matches_car_and_stata(R, S, fit):
    table = E(fit, "vif")["vif_table"]
    got = dict(zip(table.iloc[:, 0], table.iloc[:, 1]))
    for name in ("x1", "x2", "d"):
        close(got[name], R["estat"]["vif"][name])
        close(got[name], S[f"vif.{name}"])


def test_beta_matches_regress_beta(S, fit):
    got = E(fit, "beta")["beta"]
    for name in ("x1", "x2", "d"):
        close(got[name], S[f"beta.{name}"])


def test_ic_matches_estat_ic(S, fit):
    out = E(fit, "ic")
    assert (out["n"], out["k"]) == (S["ic.N"], S["ic.df"])
    close(out["ll"], S["ic.ll"], 1e-12)
    close(out["AIC"], S["ic.AIC"], 1e-12)
    close(out["BIC"], S["ic.BIC"], 1e-12)


def test_linktest_matches_stata(S, fit):
    out = E(fit, "linktest")
    close(out["statistic"], S["linktest.t"], 1e-8)
    close(out["pvalue"], S["linktest.p"], 1e-8)
    assert out["statistic_label"] == f"t({int(S['linktest.df'])})"


def test_normality_matches_shapiro_and_jarque_bera(R, fit):
    out = E(fit, "normality")
    close(out["jarque_bera"], R["estat"]["jarque_bera"]["statistic"])
    close(out["jb_pvalue"], R["estat"]["jarque_bera"]["pvalue"])
    # Royston's algorithm AS R94 on both sides, in single-precision constants
    close(out["shapiro_wilk"], R["estat"]["shapiro"]["statistic"], 1e-6)
    close(out["sw_pvalue"], R["estat"]["shapiro"]["pvalue"], 1e-5)
