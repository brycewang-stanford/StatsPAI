"""p-values and confidence limits of the linear family vs Stata 18 and R.

``sp.regress``, ``sp.iv`` / ``sp.ivreg``, ``sp.feols``, ``sp.fast.feols``
and ``sp.panel`` against the coefficient tables of ``regress``, ``newey``,
``ivregress``, ``ivreg2``, ``ivreghdfe``, ``areg``, ``reghdfe`` and ``xtreg``
(``_fixtures/_generate_intervals_linear.do``) and of ``fixest`` and
``lmtest`` (``_generate_intervals_linear.R``): estimate, standard error,
p-value and the 95% and 90% limits, from every place the result reports them.

The rule both sides share is t(N - K) for classical and
heteroskedasticity-robust variances and t(G - 1) for clustered ones (the
smallest dimension when several), the normal for ``ivregress`` / ``ivreg2``
without ``small`` and for random effects.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

import statspai as sp

from ._intervals import FIXTURES, check_fit, compare, load, summary_prints, tidy_row
from ._period_slopes import period_slope_design

STATA = load("intervals_linear_Stata.csv")
R = load("intervals_linear_R.csv")
CONS = {"_cons": "Intercept", "(Intercept)": "Intercept", "fit_policy": "policy"}


def _quiet(fn: Any, *args: Any, **kwargs: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _csv(name: str) -> pd.DataFrame:
    return pd.read_csv(FIXTURES / name)


@pytest.fixture(scope="module")
def menu() -> pd.DataFrame:
    return _csv("vce_menu_data.csv")


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return _csv("panel_ssc_data.csv")


# --------------------------------------------------------------------------- #
#  sp.regress
# --------------------------------------------------------------------------- #

F = "y ~ d + x1 + x2 + x3"
REGRESS = {
    "classical": {},
    "hc1": {"vce": "robust"},
    "hc2": {"robust": "hc2"},
    "hc3": {"robust": "hc3"},
    "cr1": {"cluster": "g"},
    "cr2": {"vce": "cr2", "cluster": "g"},
}


@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "aw"])
@pytest.mark.parametrize("vce", sorted(REGRESS))
def test_regress_matches_stata(menu, vce, weighted):
    kw = {"weights": "w"} if weighted else {}
    fit = _quiet(sp.regress, F, menu, **REGRESS[vce], **kw)
    check_fit(fit, STATA[f"reg_{vce}{'_w' if weighted else ''}"], CONS)


@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "aw"])
def test_regress_newey_matches_stata(menu, weighted):
    kw = {"weights": "w"} if weighted else {}
    fit = _quiet(sp.regress, F, menu, robust="hac", hac_lags=4, hac_small=True, **kw)
    check_fit(fit, STATA["newey_w" if weighted else "newey"], CONS)


@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "aw"])
def test_regress_two_way_distribution_is_stata_and_fixest(menu, weighted):
    """t(min(G) - 1). ``regress, vce(cluster a b)`` scales each dimension by
    its own G / (G - 1), fixest (our default) by the smallest G's, so the
    limits are checked on fixest's standard error; sp.twoway_cluster carries
    Stata's factors and reproduces its table."""
    kw = {"weights": "w"} if weighted else {}
    ref = STATA[f"reg_twoway{'_w' if weighted else ''}"]
    fit = _quiet(sp.regress, F, menu, cluster=["g", "yr"], **kw)
    assert fit.inference_rule()["df"] == 8 == ref["d"]["df"]
    check_fit(fit, R[f"menu_ols_twoway_{'w' if weighted else 'none'}"], CONS)
    helper = _quiet(
        sp.twoway_cluster, _quiet(sp.regress, F, menu, **kw), menu, "g", "yr"
    )
    check_fit(helper, ref, CONS)


@pytest.mark.parametrize("vce", ["jackknife", "cr3"])
def test_regress_jackknife_matches_stata(menu, vce):
    """vce(jackknife, cluster(g) mse) is (G - 1)/G times the CR3 matrix, with
    t(G - 1): the half widths differ by that factor and nothing else."""
    from scipy import stats

    fit = _quiet(sp.regress, F, menu, vce=vce, cluster="g")
    scale = np.sqrt(11 / 12)
    for ref_term, row in STATA["reg_jackknife"].items():
        got = tidy_row(fit, CONS.get(ref_term, ref_term))
        assert row["df"] == fit.inference_rule()["df"] == 11
        for lo, hi in (("lo95", "hi95"), ("lo90", "hi90")):
            assert (got[hi] - got[lo]) * scale == pytest.approx(
                row[hi] - row[lo], rel=1e-6
            )
        t_stat = row["b"] / row["se"] * scale
        assert got["p"] == pytest.approx(2 * stats.t.sf(abs(t_stat), 11), rel=1e-5)


def test_regress_conley_matches_acreg(menu):
    """acreg reports normal p-values and limits."""
    fit = _quiet(
        sp.regress,
        F,
        menu,
        vce="conley",
        conley_lat="lat",
        conley_lon="lon",
        conley_cutoff=100,
    )
    check_fit(fit, STATA["acreg_ols"], CONS)


def test_regress_cr2_dfadjust_matches_stata(menu):
    """vce(hc2 g, dfadjust): one Bell-McCaffrey df per coefficient."""
    fit = _quiet(sp.regress, F, menu, vce="cr2", cluster="g", dfadjust=True)
    check_fit(fit, STATA["reg_cr2_dfadjust"], CONS)


@pytest.mark.parametrize("weighted", [False, True], ids=["unweighted", "aw"])
@pytest.mark.parametrize("vce", ["classical", "hc0", "hc1", "hc2", "hc3", "hc4", "hac"])
def test_regress_matches_lmtest(menu, vce, weighted):
    """lm + sandwich through lmtest::coeftest / coefci, t(N - K)."""
    opts = {} if vce == "classical" else {"robust": vce}
    if vce == "hac":
        opts["hac_lags"] = 4
    kw = {"weights": "w"} if weighted else {}
    fit = _quiet(sp.regress, F, menu, **opts, **kw)
    check_fit(fit, R[f"lm_{vce}_{'w' if weighted else 'none'}"], CONS)


def test_regress_summary_prints_the_reference_interval(menu):
    fit = _quiet(sp.regress, F, menu, cluster="g")
    row = STATA["reg_cr1"]["x2"]
    summary_prints(fit, [row["lo95"], row["hi95"]])
    summary_prints(fit, [row["lo90"], row["hi90"]], alpha=0.10)


# --------------------------------------------------------------------------- #
#  sp.iv / sp.ivreg
# --------------------------------------------------------------------------- #

IV = {
    "over": "y ~ (d ~ z1 + z2) + x1 + x2 + x3",
    "just": "y ~ (d ~ z1) + x1 + x2 + x3",
}
IV_VCE = {"classical": {}, "robust": {"robust": "hc1"}, "cluster": {"cluster": "g"}}


@pytest.mark.parametrize("small", [True, False], ids=["small", "nosmall"])
@pytest.mark.parametrize("vce", sorted(IV_VCE))
@pytest.mark.parametrize("method", ["2sls", "liml"])
@pytest.mark.parametrize("ident", ["over", "just"])
def test_iv_matches_ivregress(menu, ident, method, vce, small):
    fit = _quiet(sp.iv, IV[ident], menu, method=method, small=small, **IV_VCE[vce])
    key = f"iv_{method}_{ident}_{vce}_{'small' if small else 'nosmall'}"
    check_fit(fit, STATA[key], CONS)


@pytest.mark.parametrize("vce", sorted(IV_VCE))
@pytest.mark.parametrize("ident", ["over", "just"])
def test_fuller_matches_ivreg2(menu, ident, vce):
    fit = _quiet(sp.iv, IV[ident], menu, method="fuller", **IV_VCE[vce])
    check_fit(fit, STATA[f"iv_fuller_{ident}_{vce}_small"], CONS)


@pytest.mark.parametrize("ident", ["over", "just"])
def test_ivreg_two_way_matches_ivreg2(menu, ident):
    fit = _quiet(sp.ivreg, IV[ident], menu, cluster=["g", "yr"], psd_correct=False)
    check_fit(fit, STATA[f"iv_2sls_{ident}_twoway_small"], CONS)


@pytest.mark.parametrize("ident", ["over", "just"])
def test_iv_two_way_matches_fixest(menu, ident):
    """sp.iv(cluster=[a, b]) is fixest's matrix, with its t(min(G) - 1)."""
    fit = _quiet(sp.iv, IV[ident], menu, cluster=["g", "yr"])
    check_fit(fit, R[f"menu_iv_{ident}_twoway"], {**CONS, "fit_d": "d"})


@pytest.mark.parametrize("ident", ["over", "just"])
def test_ivreg_conley_matches_acreg(menu, ident):
    fit = _quiet(
        sp.ivreg,
        IV[ident],
        menu,
        vce="conley",
        conley_lat="lat",
        conley_lon="lon",
        conley_cutoff=100,
    )
    check_fit(fit, STATA[f"iv_2sls_{ident}_conley"], CONS)


@pytest.mark.parametrize("vce", ["cr2", "cr3"])
def test_ivreg_bias_reduced_variances_use_the_cluster_distribution(menu, vce):
    """No program prints CR2 / CR3 after 2SLS with a naive df; ours takes
    t(G - 1), the one ``regress, vce(hc2 g)`` and ``ivregress, small`` use."""
    fit = _quiet(sp.ivreg, IV["just"], menu, vce=vce, cluster="g")
    assert fit.inference_rule()["df"] == 11
    row = tidy_row(fit, "d")
    from scipy import stats

    half = stats.t.ppf(0.95, 11) * row["se"]
    assert row["hi90"] - row["b"] == pytest.approx(half, rel=1e-12)


def test_ivreg_wild_keeps_the_cluster_distribution_elsewhere(menu):
    """The bootstrap set is the endogenous coefficient's; the others keep
    ``ivregress, vce(cluster g) small``'s p-values and limits."""
    fit = _quiet(
        sp.ivreg, IV["just"], menu, vce="wild", cluster="g", wild_reps=199, seed=1
    )
    ref = STATA["iv_2sls_just_cluster_small"]
    lims = fit.conf_int()
    for term in ("x1", "x2", "x3"):
        got = {
            "p": float(fit.pvalues[term]),
            "lo95": float(lims.loc[term].iloc[0]),
            "hi95": float(lims.loc[term].iloc[1]),
        }
        assert compare(got, ref[term], term) == 3


@pytest.mark.parametrize("wm", ["unadjusted", "robust", "cluster"])
@pytest.mark.parametrize("small", [True, False], ids=["small", "nosmall"])
def test_iv_gmm_matches_ivregress_gmm(small, wm):
    card = _csv("iv_card.csv")
    opts = {
        "unadjusted": {"wmatrix": "unadjusted", "gmm_vcov": "efficient"},
        "robust": {"robust": "hc1" if small else "hc0"},
        "cluster": {"cluster": "cl"},
    }[wm]
    fit = _quiet(
        sp.iv,
        "lwage ~ (educ ~ nearc4 + nearc2) + exper + expersq + black + south + smsa",
        card,
        method="gmm",
        small=small,
        **opts,
    )
    check_fit(fit, STATA[f"gmm_{wm}_{'small' if small else 'nosmall'}"], CONS)


@pytest.mark.parametrize("vce", ["iid", "robust", "cluster", "twoway"])
@pytest.mark.parametrize("ident", ["over", "just"])
def test_absorbed_iv_matches_ivreghdfe(ident, vce):
    df = _csv("iv_hdfe_panel.csv")
    inst = "z + z2" if ident == "over" else "z"
    opts = {
        "iid": {},
        "robust": {"robust": "hc1"},
        "cluster": {"cluster": "county"},
        "twoway": {"cluster": ["county", "ym"]},
    }[vce]
    fit = _quiet(
        sp.iv,
        f"shannon ~ (policy ~ {inst}) + temp + wind",
        df,
        absorb=["county", "ym"],
        **opts,
    )
    check_fit(fit, STATA[f"ivhdfe_{ident}_{vce}"], CONS)


# --------------------------------------------------------------------------- #
#  sp.feols / sp.fast.feols
# --------------------------------------------------------------------------- #

FES = {
    "none": "y ~ x1 + x2",
    "one": "y ~ x1 + x2 | firm",
    "multi": "y ~ x1 + x2 | firm + year",
}
FEOLS_VCE = {
    "iid": "ols",
    "hetero": "robust",
    "cr1": "cluster g",
    "twoway": "cluster g h",
}


@pytest.mark.parametrize("weighted", [False, True], ids=["none", "w"])
@pytest.mark.parametrize("vce", sorted(FEOLS_VCE))
@pytest.mark.parametrize("fe", sorted(FES))
def test_feols_matches_fixest(fe, vce, weighted):
    kw = {"weights": "w"} if weighted else {}
    fit = _quiet(
        sp.feols, FES[fe], data=_csv("feols_grid_data.csv"), vce=FEOLS_VCE[vce], **kw
    )
    check_fit(fit, R[f"grid_{fe}_{vce}_{'w' if weighted else 'none'}"], CONS)


@pytest.mark.parametrize("vce", ["iid", "hetero", "cr1"])
@pytest.mark.parametrize("ident", ["over", "just"])
def test_feols_iv_matches_fixest(ident, vce):
    inst = "z + z2" if ident == "over" else "z"
    spec = {"iid": "ols", "hetero": "robust", "cr1": "cluster county"}[vce]
    fit = _quiet(
        sp.feols,
        f"shannon ~ temp + wind | county + ym | policy ~ {inst}",
        data=_csv("iv_hdfe_panel.csv"),
        vce=spec,
    )
    check_fit(fit, R[f"feols_iv_{ident}_{vce}"], CONS)


@pytest.mark.parametrize("weighted", [False, True], ids=["none", "w"])
@pytest.mark.parametrize("vce", ["iid", "hetero", "cr1"])
@pytest.mark.parametrize("fe", ["one", "two"])
def test_fast_feols_matches_fixest(fe, vce, weighted):
    opts = {
        "iid": {"vcov": "iid"},
        "hetero": {"vcov": "hc1"},
        "cr1": {"vcov": "cr1", "cluster": "g"},
    }[vce]
    formula = "y ~ x1 + x2 | firm" + (" + year" if fe == "two" else "")
    fit = sp.fast.feols(
        formula,
        _csv("fast_feols_weights.csv"),
        weights="w" if weighted else None,
        **opts,
    )
    for term, row in R[f"fast_{fe}_{vce}_{'w' if weighted else 'none'}"].items():
        t95, t90 = fit.conf_int().loc[term], fit.conf_int(alpha=0.1).loc[term]
        got = {
            "b": fit.coef()[term],
            "se": fit.se()[term],
            "p": fit.tidy().loc[term, "Pr(>|t|)"],
            "lo95": t95.iloc[0],
            "hi95": t95.iloc[1],
            "lo90": t90.iloc[0],
            "hi90": t90.iloc[1],
        }
        assert compare(got, row, term) == 7


@pytest.mark.parametrize(
    "key,kw",
    [
        ("ssc_areg_cl", {"formula": "y ~ x + w | firm", "preset": "areg"}),
        ("ssc_reghdfe_cl", {"formula": "y ~ x + w | firm", "preset": "reghdfe"}),
        ("ssc_regress_cl", {"formula": "y ~ x + w", "preset": "regress"}),
    ],
)
def test_feols_ssc_presets_match_stata(key, kw):
    fit = _quiet(
        sp.feols,
        kw["formula"],
        data=_csv("ssc_presets.csv"),
        vce="cluster ind",
        ssc=sp.ssc(preset=kw["preset"]),
    )
    # areg / reghdfe print the constant they absorbed
    check_fit(fit, STATA[key], CONS, absent="" if "regress" in key else "^_cons$")


# --------------------------------------------------------------------------- #
#  sp.panel
# --------------------------------------------------------------------------- #

PANEL_NAMES = {
    "_cons": "Intercept",
    "(Intercept)": "Intercept",
    "D.x1": "x1",
    "D.x2": "x2",
    "d(x1)": "x1",
    "d(x2)": "x2",
    "mean_x1": "_mean_x1",
    "mean_x2": "_mean_x2",
}


def _panel(data: pd.DataFrame, key: str, ssc: str) -> Any:
    weighted = key.startswith("w_")
    method, vce = (key[2:] if weighted else key).split("_", 1)
    kw: dict = {}
    if vce == "robust":
        kw["robust"] = "robust"
    elif vce == "cluster_st":
        kw["cluster"] = "st"
    rhs = "x1 + x2"
    if method == "chamberlain":  # the model of that name up to 1.67
        data, rhs = period_slope_design(data, ["x1", "x2"], "id", "t")
        method = "re"
    return _quiet(
        sp.panel,
        data,
        f"y ~ {rhs}",
        entity="id",
        time="t",
        method=method,
        ssc=ssc,
        weights="w" if weighted else None,
        **kw,
    )


_PANEL_STATA = sorted(
    k
    for k in STATA
    if k.removeprefix("w_").split("_")[0]
    in ("fe", "twoway", "pooled", "fd", "re", "be", "mundlak", "chamberlain")
)


@pytest.mark.parametrize("key", _PANEL_STATA)
def test_panel_matches_stata(panel, key):
    names = dict(PANEL_NAMES)
    names.update({t: f"_{t}" for t in STATA[key] if t.startswith("cham_")})
    # xtreg, fe adds a constant back and shows the period dummies; sp.panel
    # absorbs both and reports the slopes
    absorbed = "^_cons$|^[0-9]+[.]t$" if "fe" in key or "twoway" in key else ""
    check_fit(_panel(panel, key, "stata"), STATA[key], names, absent=absorbed)


@pytest.mark.parametrize("key", sorted(k[6:] for k in R if k.startswith("panel_")))
def test_panel_matches_fixest(panel, key):
    check_fit(_panel(panel, key, "fixest"), R[f"panel_{key}"], PANEL_NAMES)


def test_panel_default_interval_uses_its_own_p_value_distribution(panel):
    """The default convention (linearmodels' scaling) stays consistent."""
    fit = _quiet(sp.panel, panel, "y ~ x1 + x2", entity="id", time="t", cluster="st")
    row = fit.tidy().set_index("term").loc["x1"]
    half = (row["conf_high"] - row["conf_low"]) / 2
    from scipy import stats

    df = fit._inference_df()
    assert half == pytest.approx(stats.t.ppf(0.975, df) * row["std_error"], rel=1e-12)
    assert np.isclose(
        row["p_value"], 2 * stats.t.sf(abs(row["statistic"]), df), rtol=1e-12
    )


# --------------------------------------------------------------------------- #
#  sp.sureg
# --------------------------------------------------------------------------- #

SYSTEM = {"y": ("y", ["d", "x1"]), "x3": ("x3", ["x1", "x2"])}


@pytest.mark.parametrize(
    "spec,kw",
    [
        ("sur_ols", {"method": "ols"}),
        ("sur_small", {"small": True}),
        ("sur_z", {}),
    ],
)
def test_sureg_matches_stata(menu, spec, kw):
    """``reg3, ols`` and ``sureg, small`` print t(M n - sum k), ``sureg`` the
    normal; ``small=False`` keeps the normal for ``method='ols'``."""
    fit = sp.sureg(SYSTEM, menu, **kw)
    names = {t: t.replace("_cons", "Intercept") for t in STATA[spec]}
    check_fit(fit, STATA[spec], names)
    if spec == "sur_ols":
        z = sp.sureg(SYSTEM, menu, method="ols", small=False)
        t = np.abs(z.params / z.std_errors)
        from scipy import stats

        np.testing.assert_allclose(z.pvalues, 2 * stats.norm.sf(t), rtol=1e-12)
