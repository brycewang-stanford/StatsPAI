"""Book-problem round 2 (2026-12-05), limited-dependent-variable models.

Reference numbers are Stata 18 MP on the data simulated below (the same
generator wrote the CSV Stata read; values were rounded to 4 decimals before
export, so both sides see identical numbers). Each block quotes the Stata
command. Unless a tolerance says otherwise, ``rtol=1e-6`` covers Stata's
own ML convergence criterion (``nrtolerance(1e-5)`` on the scaled gradient),
which leaves estimates within about 1e-7 of the exact maximum.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import optimize, stats

import statspai as sp
from statspai.exceptions import MethodIncompatibility
from statspai.postestimation._choice_margins import choice_margins, choice_margins_at
from statspai.postestimation._ldv_count import count_model
from statspai.postestimation._ldv_marginaleffects import (
    ldv_comparisons,
    ldv_predictions,
)
from statspai.postestimation._ldv_margins import ldv_margins
from statspai.postestimation._ldv_models import ldv_model

from ._book_dec05r2_ldv_data import make, make_choice

ML_RTOL = 1e-6  # Stata's ML stopping rule leaves ~1e-7 relative error
# Stata ``margins, dydx()`` differentiates numerically; ours is a
# higher-order difference, so the two differ by up to ~1e-6 relative.
MARGINS_RTOL = 2e-6


@pytest.fixture(scope="module")
def d() -> pd.DataFrame:
    return make()


@pytest.fixture(scope="module")
def choice() -> pd.DataFrame:
    return make_choice()


def _se(res: object) -> np.ndarray:
    return np.asarray(getattr(res, "std_errors"), dtype=float)


def _normal_ll(theta: np.ndarray, dd: pd.DataFrame) -> np.ndarray:
    xb = theta[0] * dd["x1"].to_numpy() + theta[1] * dd["x2"].to_numpy() + theta[2]
    s = np.exp(theta[3])
    return (
        -0.5 * np.log(2 * np.pi) - theta[3] - 0.5 * ((dd["y"].to_numpy() - xb) / s) ** 2
    )


_START = {"x1": 0.0, "x2": 0.0, "_cons": 0.0, "lnsig": 0.0}
_MLE_B = [0.43222805589696, -0.41952701914065, 0.67833661549916, 0.77395774157006]


# ----------------------------------------------------------------------------
# sp.mle  (Stata mlexp / streg)
# ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "vce, se_ref",
    [
        # mlexp (ln(normalden(y, {xb: x1 x2 _cons}, exp({lnsig}))))
        (
            "oim",
            [0.10703896985166, 0.18777574275802, 0.21575065468094, 0.035355338592149],
        ),
        # ..., vce(opg)
        (
            "opg",
            [0.10465763808825, 0.17833020784632, 0.21451629920201, 0.031852002560214],
        ),
        # ..., vce(robust)
        (
            "robust",
            [0.11038729940395, 0.19845305388792, 0.21959216402561, 0.039721909176282],
        ),
    ],
)
def test_mle_normal_regression_matches_mlexp(d, vce, se_ref):
    fit = sp.mle(_normal_ll, _START, data=d, vce=vce)
    np.testing.assert_allclose(fit.params.to_numpy(), _MLE_B, rtol=ML_RTOL)
    np.testing.assert_allclose(_se(fit), se_ref, rtol=ML_RTOL)


def test_mle_cluster_matches_mlexp(d):
    # mlexp (...), vce(cluster g)
    fit = sp.mle(_normal_ll, _START, data=d, vce="cluster", cluster="g")
    np.testing.assert_allclose(
        _se(fit),
        [0.12519775987974, 0.13201446248377, 0.15420106718763, 0.044006801609095],
        rtol=ML_RTOL,
    )


def test_mle_numeric_derivatives_agree(d):
    # finite differences instead of complex step: same maximum, SE to 1e-5
    # (central differences carry ~1e-6 relative truncation error)
    fit = sp.mle(_normal_ll, _START, data=d, derivatives="numeric")
    np.testing.assert_allclose(fit.params.to_numpy(), _MLE_B, rtol=ML_RTOL)
    np.testing.assert_allclose(
        _se(fit),
        [0.10703896985166, 0.18777574275802, 0.21575065468094, 0.035355338592149],
        rtol=1e-5,
    )


def test_mle_weibull_matches_streg(d):
    # stset t ; streg x1, dist(weibull) nohr   (no censoring)
    def ll(th: np.ndarray, dd: pd.DataFrame) -> np.ndarray:
        t = dd["t"].to_numpy()
        xb = th[0] * dd["x1"].to_numpy() + th[1]
        p = np.exp(th[2])
        return xb + th[2] + (p - 1) * np.log(t) - np.exp(xb) * t**p

    fit = sp.mle(ll, {"x1": 0.0, "_cons": 0.0, "ln_p": 0.0}, data=d)
    np.testing.assert_allclose(
        fit.params.to_numpy(),
        [-0.43735659341604, -0.85187185600853, 0.45940461279315],
        rtol=ML_RTOL,
    )
    np.testing.assert_allclose(
        _se(fit),
        [0.050763019472547, 0.070620538555985, 0.039091651104141],
        rtol=ML_RTOL,
    )


def test_mle_scalar_loglik_only_with_oim(d):
    def total(th: np.ndarray, dd: pd.DataFrame) -> float:
        return float(np.sum(_normal_ll(th, dd)))

    fit = sp.mle(total, _START, data=d)
    np.testing.assert_allclose(fit.params.to_numpy(), _MLE_B, rtol=ML_RTOL)
    with pytest.raises(MethodIncompatibility):
        sp.mle(total, _START, data=d, vce="opg")


def test_mle_rejects_bad_options(d):
    with pytest.raises(MethodIncompatibility, match="mle"):
        sp.mle(_normal_ll, _START, data=d, vce="bootstrap")
    with pytest.raises(MethodIncompatibility, match="mle"):
        sp.mle(_normal_ll, _START, data=d, derivatives="symbolic")
    with pytest.raises(MethodIncompatibility, match="mle"):
        sp.mle("not callable", _START, data=d)  # type: ignore[arg-type]


# ----------------------------------------------------------------------------
# sp.hetregress / sp.hetprobit / sp.intreg(het=)
# ----------------------------------------------------------------------------

_HET_NAMES = ["x1", "x2", "Intercept", "lnsigma2:z", "lnsigma2:Intercept"]
_HET_B = [
    0.48677057984979,
    -0.48508348411286,
    0.74860026257264,
    1.529150223286,
    0.64915159288113,
]


def test_hetregress_ml_matches_stata(d):
    # hetregress y x1 x2, het(z)
    fit = sp.hetregress(d, y="y", x=["x1", "x2"], het=["z"])
    assert list(fit.params.index) == _HET_NAMES
    np.testing.assert_allclose(fit.params.to_numpy(), _HET_B, rtol=ML_RTOL)
    np.testing.assert_allclose(
        _se(fit),
        [
            0.098814142071804,
            0.16807848121541,
            0.19244904068254,
            0.22777308562319,
            0.13726333476881,
        ],
        rtol=ML_RTOL,
    )
    # LR test of lnsigma2=0: chi2(1) = 43.57
    assert fit.model_info["het_test"]["chi2"] == pytest.approx(43.57, abs=5e-3)


def test_hetregress_robust_matches_stata(d):
    # hetregress y x1 x2, het(z) vce(robust)
    fit = sp.hetregress(d, y="y", x=["x1", "x2"], het=["z"], vce="robust")
    np.testing.assert_allclose(
        _se(fit),
        [
            0.10305167862419,
            0.17792735220838,
            0.19082135602787,
            0.23110518166964,
            0.13899246432145,
        ],
        rtol=ML_RTOL,
    )


def test_hetregress_twostep_matches_stata(d):
    # hetregress y x1 x2, het(z) twostep   (closed form: tight tolerance)
    fit = sp.hetregress(d, y="y", x=["x1", "x2"], het=["z"], method="twostep")
    np.testing.assert_allclose(
        fit.params.to_numpy(),
        [
            0.48571057815117,
            -0.48364764166743,
            0.74713310458143,
            1.4966572310108,
            0.67131311487036,
        ],
        rtol=1e-8,
    )
    np.testing.assert_allclose(
        _se(fit),
        [
            0.09907508102674,
            0.16880010765854,
            0.19335216201019,
            0.36639363260501,
            0.21943574124609,
        ],
        rtol=1e-8,
    )


def test_hetregress_predict_sigma(d):
    fit = sp.hetregress(d, y="y", x=["x1", "x2"], het=["z"])
    b = fit.params
    sig = np.exp(0.5 * (b["lnsigma2:Intercept"] + b["lnsigma2:z"] * d["z"]))
    np.testing.assert_allclose(np.asarray(fit.predict(what="sigma")), sig, rtol=1e-12)


def test_hetregress_rejects_unknown_method(d):
    with pytest.raises(MethodIncompatibility, match="hetregress"):
        sp.hetregress(d, y="y", x=["x1"], het=["z"], method="gls")


def test_hetprobit_matches_stata(d):
    # hetprobit yb x1 x2, het(z)
    fit = sp.hetprobit(d, y="yb", x=["x1", "x2"], het=["z"])
    np.testing.assert_allclose(
        fit.params.to_numpy(),
        [0.61290255666876, -0.51488786406236, 0.27719944170507, 0.16446609398229],
        rtol=ML_RTOL,
    )
    np.testing.assert_allclose(
        _se(fit),
        [0.15041644757211, 0.15426244041836, 0.15146191594934, 0.38245531857429],
        rtol=ML_RTOL,
    )
    # e(chi2_c): LR test of lnsigma=0
    assert fit.model_info["het_test"]["chi2"] == pytest.approx(
        0.18481307357627, rel=1e-6
    )
    # predict, pr is Phi(x'b / exp(z'g))
    b = fit.params
    xb = b["Intercept"] + b["x1"] * d["x1"] + b["x2"] * d["x2"]
    pr = stats.norm.cdf(xb / np.exp(b["lnsigma:z"] * d["z"]))
    np.testing.assert_allclose(np.asarray(fit.predict()), pr, rtol=1e-12)


def test_intreg_het_matches_stata(d):
    # gen lo = floor(y); gen hi = lo + 1
    # replace lo = . if y < -1; replace hi = . if y > 3
    # intreg lo hi x1 x2, het(z)
    dd = d.copy()
    dd["lo"] = np.floor(dd["y"])
    dd["hi"] = dd["lo"] + 1
    dd.loc[dd["y"] < -1, "lo"] = np.nan
    dd.loc[dd["y"] > 3, "hi"] = np.nan
    fit = sp.intreg(dd, y_lower="lo", y_upper="hi", x=["x1", "x2"], het=["z"])
    ref = pd.Series(
        {
            "Intercept": 0.81407784216295,
            "x1": 0.63812871610888,
            "x2": -0.7287554102475,
            "lnsigma:Intercept": 0.43725208881772,
            "lnsigma:z": 1.0815589049052,
        }
    )
    np.testing.assert_allclose(
        fit.params[ref.index].to_numpy(), ref.to_numpy(), rtol=ML_RTOL
    )
    se = pd.Series(_se(fit), index=fit.params.index)
    np.testing.assert_allclose(
        se[ref.index].to_numpy(),
        [
            0.25103825437137,
            0.1321730953469,
            0.22116007747711,
            0.088337378177745,
            0.15634028814008,
        ],
        rtol=ML_RTOL,
    )
    with pytest.raises(MethodIncompatibility):
        ldv_model(fit)


# ----------------------------------------------------------------------------
# sp.tpoisson / sp.tnbreg and count-model margins
# ----------------------------------------------------------------------------


def test_tpoisson_matches_stata(d):
    # tpoisson cnt x1 x2 if cnt > 0, ll(0)
    fit = sp.tpoisson(d[d["cnt"] > 0], y="cnt", x=["x1", "x2"])
    np.testing.assert_allclose(
        fit.params.to_numpy(),
        [0.32100913600013, 0.53712915922242, -0.098347883704241],
        rtol=ML_RTOL,
    )
    np.testing.assert_allclose(
        _se(fit), [0.12587893896021, 0.070382737723573, 0.11252428039804], rtol=ML_RTOL
    )
    assert fit.diagnostics["log_likelihood"] == pytest.approx(
        -288.63699451486, rel=1e-10
    )


def test_tpoisson_lr_is_against_maximised_constant_model(d):
    # Stata's header chi2 (77.957501371772) uses ll_0 evaluated at
    # ln(mean(y)); model_info['lr_chi2'] uses the maximised constant-only
    # model, as documented. Both are reproduced here.
    sub = d[d["cnt"] > 0]
    y = sub["cnt"].to_numpy()
    fit = sp.tpoisson(sub, y="cnt", x=["x1", "x2"])
    ll = fit.diagnostics["log_likelihood"]

    def ll0(mu: float) -> float:
        return float(np.sum(stats.poisson.logpmf(y, mu) - np.log1p(-np.exp(-mu))))

    assert 2 * (ll - ll0(y.mean())) == pytest.approx(77.957501371772, rel=1e-8)
    best = optimize.minimize_scalar(
        lambda m: -ll0(m), bounds=(0.1, 10), method="bounded", options={"xatol": 1e-10}
    )
    assert fit.model_info["lr_chi2"] == pytest.approx(2 * (ll + best.fun), rel=1e-7)


@pytest.mark.parametrize(
    "cond, kw, b_ref, se_ref",
    [
        # tpoisson cnt x1 x2 if cnt > 1, ll(1)
        (
            "cnt > 1",
            dict(ll=1),
            [0.56259308291158, 0.5915846098742, -0.23829759723451],
            [0.17581232389332, 0.10226201229053, 0.14640209363361],
        ),
        # tpoisson cnt x1 x2 if cnt > 0 & cnt < 6, ll(0) ul(6)
        (
            "cnt > 0 and cnt < 6",
            dict(ll=0, ul=6),
            [0.21737612722364, 0.39372823864275, -0.058787894050933],
            [0.14958055283927, 0.086840832340573, 0.13920803863683],
        ),
    ],
)
def test_tpoisson_other_limits(d, cond, kw, b_ref, se_ref):
    fit = sp.tpoisson(d.query(cond), y="cnt", x=["x1", "x2"], **kw)
    np.testing.assert_allclose(fit.params.to_numpy(), b_ref, rtol=ML_RTOL)
    np.testing.assert_allclose(_se(fit), se_ref, rtol=ML_RTOL)


def test_tnbreg_matches_stata(d):
    # tnbreg cnt x1 x2 if cnt > 0, ll(0)
    fit = sp.tnbreg(d[d["cnt"] > 0], y="cnt", x=["x1", "x2"])
    assert list(fit.params.index) == ["Intercept", "x1", "x2", "lnalpha"]
    np.testing.assert_allclose(
        fit.params.to_numpy(),
        [0.030583259202905, 0.58760585525492, -0.064577762823607, -0.73359408177688],
        rtol=ML_RTOL,
        atol=1e-7,  # the intercept is near 0; Stata stops ~5e-8 short of the max
    )
    np.testing.assert_allclose(
        _se(fit),
        [0.20888744329242, 0.097033639668821, 0.14943775771065, 0.50628501152303],
        rtol=ML_RTOL,
    )
    # e(chi2) and e(chi2_c) (LR test of alpha=0: chibar2(01))
    assert fit.model_info["lr_chi2"] == pytest.approx(37.094267827179, rel=1e-8)
    assert fit.model_info["lr_alpha"]["chibar2"] == pytest.approx(
        16.277612282333, rel=1e-8
    )


def test_tpoisson_refuses_bad_limits(d):
    with pytest.raises(MethodIncompatibility, match="tpoisson"):
        sp.tpoisson(d[d["cnt"] > 0], y="cnt", x=["x1"], ll=3, ul=2)


def test_tnbreg_has_no_upper_limit(d):
    # Stata's tnbreg has no ul(); neither does ours
    with pytest.raises(TypeError):
        sp.tnbreg(d[d["cnt"] > 0], y="cnt", x=["x1"], ul=6)  # type: ignore[call-arg]


def _avg(model: Any, predict: str) -> pd.Series:
    out = ldv_predictions(model, average=True, predict=predict)
    return out.iloc[0]


def test_tpoisson_margins_match_stata(d):
    # keep the subset alive: margins find the data through a weak reference
    sub = d[d["cnt"] > 0]
    fit = sp.tpoisson(sub, y="cnt", x=["x1", "x2"])
    m = count_model(fit)
    # margins, predict(pr(1))
    row = _avg(m, "pr(1)")
    assert row["estimate"] == pytest.approx(0.30253749687059, rel=ML_RTOL)
    assert row["std_error"] == pytest.approx(0.0088801395227308, rel=ML_RTOL)
    # margins, predict(cm)
    row = _avg(m, "cm")
    assert row["estimate"] == pytest.approx(1.9907834576108, rel=ML_RTOL)
    assert row["std_error"] == pytest.approx(0.073769339052762, rel=ML_RTOL)
    # margins, dydx(x1) predict(cpr(1))
    out = ldv_margins(m, None, ["x1"], None, "ame", 1e-6, 0.05, None, "cpr(1)", None)
    assert out["dy/dx"].iloc[0] == pytest.approx(-0.18754473643577, rel=MARGINS_RTOL)
    assert out["se"].iloc[0] == pytest.approx(0.018264910467803, rel=MARGINS_RTOL)


def test_tnbreg_cm_margin_matches_stata(d):
    # tnbreg cnt x1 x2 if cnt > 0, ll(0) ; margins, predict(cm)
    sub = d[d["cnt"] > 0]
    fit = sp.tnbreg(sub, y="cnt", x=["x1", "x2"])
    row = _avg(count_model(fit), "cm")
    assert row["estimate"] == pytest.approx(1.9873018232653, rel=ML_RTOL)
    assert row["std_error"] == pytest.approx(0.092548931558332, rel=ML_RTOL)


def test_poisson_nbreg_probability_margins_match_stata(d):
    p = sp.poisson(data=d, y="cnt", x=["x1", "x2"])
    # poisson cnt x1 x2 ; margins, predict(pr(0))
    row = _avg(count_model(p, "pr(0)"), "pr(0)")
    assert row["estimate"] == pytest.approx(0.37752645856703, rel=ML_RTOL)
    assert row["std_error"] == pytest.approx(0.017751168144964, rel=ML_RTOL)
    # margins, predict(pr(1,3))
    row = _avg(count_model(p, "pr(1,3)"), "pr(1,3)")
    assert row["estimate"] == pytest.approx(0.58371643752167, rel=ML_RTOL)
    assert row["std_error"] == pytest.approx(0.015189676568253, rel=ML_RTOL)
    # margins, dydx(x1) predict(pr(0))
    m = count_model(p, "pr(0)")
    out = ldv_margins(m, None, ["x1"], None, "ame", 1e-6, 0.05, None, "pr(0)", None)
    assert out["dy/dx"].iloc[0] == pytest.approx(-0.1441331925283, rel=MARGINS_RTOL)
    assert out["se"].iloc[0] == pytest.approx(0.013946173961586, rel=MARGINS_RTOL)
    # nbreg cnt x1 x2 ; margins, predict(pr(0))
    nb = sp.nbreg(data=d, y="cnt", x=["x1", "x2"])
    row = _avg(count_model(nb, "pr(0)"), "pr(0)")
    assert row["estimate"] == pytest.approx(0.4613129589569, rel=ML_RTOL)
    assert row["std_error"] == pytest.approx(0.02288756138946, rel=ML_RTOL)


def test_count_model_edges(d):
    p = sp.poisson(data=d, y="cnt", x=["x1", "x2"])
    assert count_model(p) is None  # default n stays with the index margins
    with pytest.raises(MethodIncompatibility, match="truncated"):
        count_model(p, "cpr(1)").parse("cpr(1)")
    with pytest.raises(MethodIncompatibility, match="empty"):
        count_model(p, "pr(1)").parse("pr(3,1)")
    with pytest.raises(MethodIncompatibility, match="needs a count"):
        count_model(p, "pr(1)").parse("pr")


def test_tpoisson_predict_cm_identity(d):
    sub = d[d["cnt"] > 0]
    fit = sp.tpoisson(sub, y="cnt", x=["x1", "x2"])
    mu = np.asarray(fit.predict(what="n"))
    # E(y | y > 0) = mu / (1 - exp(-mu)) for a Poisson
    np.testing.assert_allclose(
        np.asarray(fit.predict(what="cm")), mu / (1 - np.exp(-mu)), rtol=1e-12
    )


# ----------------------------------------------------------------------------
# truncreg predict / margins
# ----------------------------------------------------------------------------


def test_truncreg_margins_and_predict_match_stata(d):
    # truncreg y x1 x2, ll(0)
    fit = sp.truncreg(d, y="y", x=["x1", "x2"], ll=0)
    assert fit.model_info["sigma"] == pytest.approx(2.204517380063, rel=ML_RTOL)
    # predict double te in 1/3, e(0,.)
    np.testing.assert_allclose(
        np.asarray(fit.predict(what="e"))[:2],
        [1.9266012425201, 1.7706162030397],
        rtol=ML_RTOL,
    )
    # margins, predict(e(0,.))
    row = _avg(ldv_model(fit), "e(0,.)")
    assert row["estimate"] == pytest.approx(1.7756097349021, rel=ML_RTOL)
    assert row["std_error"] == pytest.approx(0.088816167015424, rel=ML_RTOL)
    # margins, dydx(x1) predict(e(0,.))
    out = sp.margins(fit, variables=["x1"], predict="e(0,.)")
    assert out["dy/dx"].iloc[0] == pytest.approx(0.28586307843665, rel=MARGINS_RTOL)
    assert out["se"].iloc[0] == pytest.approx(0.092103212637279, rel=MARGINS_RTOL)


# ----------------------------------------------------------------------------
# predictions / comparisons after ologit and mlogit
# ----------------------------------------------------------------------------


def test_ologit_predictions_and_comparisons_match_stata(d):
    # ologit ycat x1 x2
    fit = sp.ologit(data=d, y="ycat", x=["x1", "x2"])
    m = ldv_model(fit)
    avg = ldv_predictions(m, average=True)
    # margins, predict(outcome(2))
    row = avg.loc[avg["group"] == 2].iloc[0]
    assert row["estimate"] == pytest.approx(0.28007516614355, rel=ML_RTOL)
    assert row["std_error"] == pytest.approx(0.022426790997292, rel=ML_RTOL)
    # predict p1 p2 p3 ; p1[1], p3[2]
    rows = ldv_predictions(m)
    assert rows.loc[(rows["group"] == 1) & (rows["rowid"] == 0), "estimate"].iloc[
        0
    ] == (pytest.approx(0.40563101230505, rel=ML_RTOL))
    assert rows.loc[(rows["group"] == 3) & (rows["rowid"] == 1), "estimate"].iloc[
        0
    ] == (pytest.approx(0.23566909060083, rel=ML_RTOL))
    # margins, at(x1=generate(x1)) at(x1=generate(x1+1))
    #     contrast(atcontrast(r) nowald) predict(outcome(1))
    cmp = ldv_comparisons(m, variables=["x1"])
    row = cmp.loc[cmp["group"] == 1].iloc[0]
    assert row["contrast"] == "+1"
    assert row["estimate"] == pytest.approx(-0.079731617166853, rel=ML_RTOL)
    assert row["std_error"] == pytest.approx(0.01981118032121, rel=ML_RTOL)
    # margins, dydx(x1) predict(outcome(3))
    me = sp.margins(fit, variables=["x1"])
    row = me.loc[me["outcome"] == 3].iloc[0]
    assert row["dy/dx"] == pytest.approx(0.068561743009225, rel=MARGINS_RTOL)
    assert row["se"] == pytest.approx(0.018200649578931, rel=MARGINS_RTOL)


def test_mlogit_predictions_match_stata(d):
    # mlogit ycat x1 x2, baseoutcome(1)
    fit = sp.mlogit(data=d, y="ycat", x=["x1", "x2"])
    avg = ldv_predictions(ldv_model(fit), average=True)
    # margins, predict(outcome(3))
    row = avg.loc[avg["group"] == 3].iloc[0]
    assert row["estimate"] == pytest.approx(0.28500000599517, rel=ML_RTOL)
    assert row["std_error"] == pytest.approx(0.022210214645372, rel=ML_RTOL)
    # margins, dydx(x2) predict(outcome(2))
    me = sp.margins(fit, variables=["x2"])
    row = me.loc[me["outcome"] == 2].iloc[0]
    assert row["dy/dx"] == pytest.approx(-0.061107473990768, rel=MARGINS_RTOL)
    assert row["se"] == pytest.approx(0.038429247033515, rel=MARGINS_RTOL)


def test_ldv_predictions_by_requires_known_column(d):
    fit = sp.ologit(data=d, y="ycat", x=["x1", "x2"])
    with pytest.raises(MethodIncompatibility):
        ldv_predictions(ldv_model(fit), by="no_such_column")


# ----------------------------------------------------------------------------
# clogit(alt=, case_vars=) and margins by alternative (Stata cmclogit)
# ----------------------------------------------------------------------------


def _cl(choice: pd.DataFrame) -> object:
    return sp.clogit(
        data=choice,
        y="choice",
        x=["cost"],
        group="case",
        alt="mode",
        case_vars=["income"],
    )


def test_clogit_case_vars_match_cmclogit(choice):
    # encode mode, gen(alt) ; cmset case alt ; cmclogit choice cost, casevars(income)
    fit = _cl(choice)
    assert list(fit.params.index) == [
        "cost",
        "car:income",
        "car:Intercept",
        "train:income",
        "train:Intercept",
    ]
    np.testing.assert_allclose(
        fit.params.to_numpy(),
        [
            -0.27610513117022,
            0.5666635394692,
            -0.16811095454738,
            0.17990741540877,
            -0.11241041289046,
        ],
        rtol=ML_RTOL,
    )
    np.testing.assert_allclose(
        _se(fit),
        [
            0.035682326892335,
            0.15729522863723,
            0.45240320693681,
            0.1729347321111,
            0.49216226897032,
        ],
        rtol=ML_RTOL,
    )
    assert fit.model_info["base_alternative"] == "bus"


def test_choice_margins_match_cmclogit(choice):
    fit = _cl(choice)
    # margins
    pm = choice_margins_at(fit, None, {}).set_index("outcome")
    np.testing.assert_allclose(
        pm["margin"].to_numpy(), [0.18, 0.56, 0.26], rtol=ML_RTOL
    )
    np.testing.assert_allclose(
        pm["se"].to_numpy(),
        [0.020788095125129, 0.025942044808567, 0.023454219179815],
        rtol=ML_RTOL,
    )
    # margins, dydx(cost)   rows: outcome # alternative
    dc = choice_margins(fit, "cost").set_index(["outcome", "alternative"])
    ref = {
        ("bus", "bus"): (-0.035795227201201, 0.00473073063122),
        ("bus", "car"): (0.022987168193571, 0.0031694460919611),
        ("car", "car"): (-0.055744771894814, 0.0053643564560977),
        ("car", "train"): (0.032757603701243, 0.0036847801031135),
        ("train", "train"): (-0.045565662708873, 0.005001735836457),
    }
    for key, (b, s) in ref.items():
        assert dc.loc[key, "dy/dx"] == pytest.approx(b, rel=ML_RTOL)
        assert dc.loc[key, "se"] == pytest.approx(s, rel=ML_RTOL)
    # margins, dydx(income)
    di = choice_margins(fit, "income").set_index("outcome")
    np.testing.assert_allclose(
        di["dy/dx"].to_numpy(),
        [-0.055523252387357, 0.093063080077647, -0.03753982769029],
        rtol=ML_RTOL,
    )
    np.testing.assert_allclose(
        di["se"].to_numpy(),
        [0.018659077058519, 0.021379174705309, 0.020254436727576],
        rtol=ML_RTOL,
    )


def test_choice_margins_edges(choice):
    plain = sp.clogit(data=choice, y="choice", x=["cost"], group="case")
    with pytest.raises(MethodIncompatibility, match="alt="):
        choice_margins(plain)
    with pytest.raises(MethodIncompatibility, match="neither"):
        choice_margins(_cl(choice), "income2")
    with pytest.raises(ValueError):
        sp.clogit(
            data=choice, y="choice", x=["cost"], group="case", case_vars=["income"]
        )


# ----------------------------------------------------------------------------
# sp.fitstat (SPost fitstat)
# ----------------------------------------------------------------------------

_FS_KEYS = {
    "r2_mf": "r2_mcfadden",
    "r2_mfadj": "r2_mcfadden_adj",
    "r2_mz": "r2_mz",
    "r2_ml": "r2_ml",
    "r2_cu": "r2_cu",
    "r2_ef": "r2_efron",
    "tjur": "r2_tjur",
    "r2_ct": "r2_count",
    "r2_ctadj": "r2_count_adj",
    "aic": "aic",
    "bic": "bic",
    "bic_p": "bic_prime",
    "Vystar": "var_ystar",
    "dev": "deviance",
    "lrx2": "lr_chi2",
    "Nparm": "K",
}

# quietly <model> ; quietly fitstat ; display r(<name>)
_FS_REF = {
    "logit": dict(
        r2_mf=0.14597808341293,
        r2_mfadj=0.13496625999536,
        r2_mz=0.2492101324569,
        r2_ml=0.18032494414139,
        r2_cu=0.24240607495407,
        r2_ef=0.18436937595735,
        tjur=0.18448274062733,
        r2_ct=0.7,
        r2_ctadj=0.28994082840237,
        aic=471.32997353971,
        bic=483.30436718103,
        bic_p=-67.555987147393,
        Vystar=4.3818760427099,
        dev=465.32997353971,
        lrx2=79.538916241609,
        Nparm=3,
    ),
    "ologit": dict(
        r2_mf=0.020202139025914,
        r2_mfadj=0.010910870056275,
        r2_mz=0.045269228469146,
        r2_ml=0.042554315671557,
        r2_cu=0.048148524934784,
        r2_ct=0.4475,
        r2_ctadj=0.02212389380531,
        aic=851.62888572117,
        bic=867.5947439096,
        bic_p=-5.4115853402945,
        Vystar=3.4458595363186,
        dev=843.62888572117,
        lrx2=17.39451443451,
        Nparm=4,
    ),
    "poisson": dict(
        r2_mf=0.069382600844689,
        r2_mfadj=0.064572458783789,
        r2_ml=0.19455750303875,
        r2_cu=0.20356045028887,
        aic=1166.8190203612,
        bic=1178.7934140026,
        bic_p=-74.562457673482,
        dev=1160.8190203612,
        lrx2=86.545386767698,
        Nparm=3,
    ),
    "nbreg": dict(
        r2_mf=0.040599206701968,
        r2_mfadj=0.033650633226818,
        r2_ml=0.11028690631406,
        r2_cu=0.11685793463012,
        aic=1112.5729564251,
        bic=1128.5388146136,
        bic_p=-34.75956485469,
        dev=1104.5729564251,
        lrx2=46.742493948906,
        Nparm=4,
    ),
    "mlogit": dict(
        r2_mf=0.022720146969011,
        r2_mfadj=0.0087832435145523,
        r2_ml=0.04772978529371,
        r2_cu=0.054004364095135,
        r2_ct=0.455,
        r2_ctadj=0.035398230088496,
        aic=853.46082196039,
        bic=877.40960924304,
        bic_p=4.4032799931368,
        dev=841.46082196039,
        lrx2=19.562578195295,
        Nparm=6,
    ),
}


def _fs_model(name: str, d: pd.DataFrame) -> object:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if name == "logit":
            return sp.logit(data=d, y="yb", x=["x1", "x2"])
        if name == "ologit":
            return sp.ologit(data=d, y="ycat", x=["x1", "x2"])
        if name == "poisson":
            return sp.poisson(data=d, y="cnt", x=["x1", "x2"])
        if name == "nbreg":
            return sp.nbreg(data=d, y="cnt", x=["x1", "x2"])
        return sp.mlogit(data=d, y="ycat", x=["x1", "x2"])


@pytest.mark.parametrize("name", list(_FS_REF))
def test_fitstat_matches_spost(d, name):
    fs = sp.fitstat(_fs_model(name, d))
    for stata_key, ref in _FS_REF[name].items():
        ours = fs[_FS_KEYS[stata_key]]
        # McKelvey-Zavoina / var(y*) move with the coefficients at Stata's
        # convergence tolerance (~1e-8 relative after ologit)
        assert ours == pytest.approx(ref, rel=1e-7), stata_key
    # measures that do not apply are absent
    if name in ("poisson", "nbreg"):
        assert "r2_count" not in fs.index and "r2_mz" not in fs.index


def test_fitstat_refuses_result_without_likelihoods(d):
    ols = sp.regress("y ~ x1", data=d)
    with pytest.raises(MethodIncompatibility, match="fitstat"):
        sp.fitstat(ols)


# ----------------------------------------------------------------------------
# sp.rreg (Stata rreg)
# ----------------------------------------------------------------------------


def test_rreg_matches_stata(d):
    # rreg y x1 x2, genwt(w)
    fit = sp.rreg(d, y="y", x=["x1", "x2"])
    assert list(fit.params.index) == ["x1", "x2", "Intercept"]
    # IRLS stopping tolerance 0.01 on the weights, applied the same way
    np.testing.assert_allclose(
        fit.params.to_numpy(),
        [0.42988778807629, -0.43236595986034, 0.73254932495918],
        rtol=1e-9,
    )
    w = fit.data_info["weights"]
    # sum w ; w[1], w[2]
    assert float(w.sum()) == pytest.approx(365.60739475127, rel=1e-9)
    np.testing.assert_allclose(
        w.iloc[:2].to_numpy(), [0.9908476973957, 0.86620410409683], rtol=1e-9
    )
    # pseudo-value variance as rreg.ado computes it
    np.testing.assert_allclose(
        _se(fit), [0.10697613231064, 0.18766550840919, 0.21562399756419], rtol=1e-9
    )


def test_rreg_rejects_bad_tolerance(d):
    with pytest.raises(MethodIncompatibility, match="rreg"):
        sp.rreg(d, y="y", x=["x1"], tol=0.0)


# ----------------------------------------------------------------------------
# logit / probit vce(opg)
# ----------------------------------------------------------------------------


def test_logit_probit_opg_match_stata(d):
    # logit yb x1 x2, vce(opg)
    lg = sp.logit(data=d, y="yb", x=["x1", "x2"], robust="opg")
    np.testing.assert_allclose(
        lg.params[["x1", "x2"]].to_numpy(),
        [0.92700405320244, -0.79130613100803],
        rtol=ML_RTOL,
    )
    se = pd.Series(_se(lg), index=lg.params.index)
    np.testing.assert_allclose(
        se[["x1", "x2"]].to_numpy(), [0.12714772358894, 0.20097893512058], rtol=ML_RTOL
    )
    # probit yb x1 x2, vce(opg)
    pb = sp.probit(data=d, y="yb", x=["x1", "x2"], robust="opg")
    se = pd.Series(_se(pb), index=pb.params.index)
    np.testing.assert_allclose(
        se[["x1", "x2"]].to_numpy(), [0.072755628118183, 0.11983031924596], rtol=ML_RTOL
    )


def test_public_margins_reach_count_and_choice_engines(d, choice):
    """sp.margins / sp.margins_at route to the count and clogit(alt=)
    engines; the numbers are the Stata ones pinned above."""
    p = sp.poisson(data=d, y="cnt", x=["x1", "x2"])
    pm = sp.margins_at(p, data=d, at={}, predict="pr(0)")
    assert pm["margin"].iloc[0] == pytest.approx(0.37752645856703, rel=ML_RTOL)
    assert pm["se"].iloc[0] == pytest.approx(0.017751168144964, rel=ML_RTOL)
    dm = sp.margins(p, data=d, variables=["x1"], predict="pr(0)")
    assert dm["dy/dx"].iloc[0] == pytest.approx(-0.1441331925283, rel=MARGINS_RTOL)
    # the default prediction (n) stays with the index-model margins:
    # dy/dx of exp(xb) averages b1 * exp(xb)
    b = p.params
    mu = np.exp(b["Intercept"] + b["x1"] * d["x1"] + b["x2"] * d["x2"])
    assert sp.margins(p, data=d, variables=["x1"])["dy/dx"].iloc[0] == pytest.approx(
        float(b["x1"] * mu.mean()), rel=1e-6
    )

    fit = _cl(choice)
    pred = sp.margins_at(fit, data=None, at={}).set_index("outcome")
    np.testing.assert_allclose(
        pred["margin"].to_numpy(), [0.18, 0.56, 0.26], rtol=ML_RTOL
    )
    dc = sp.margins(fit, variables="cost").set_index(["outcome", "alternative"])
    assert dc.loc[("bus", "bus"), "dy/dx"] == pytest.approx(
        -0.035795227201201, rel=ML_RTOL
    )
    # method='mem' is available since 1.53 (test_choice_margins_at_parity.py)
    with pytest.raises(MethodIncompatibility, match="clogit"):
        sp.margins(fit, variables="cost", predict="xb")


def test_public_marginaleffects_reach_ldv_engine(d):
    """sp.avg_predictions / sp.avg_comparisons after ologit and mlogit give
    the Stata margins numbers pinned above; options the LDV engine does not
    support are refused by name."""
    fit = sp.mlogit(data=d, y="ycat", x=["x1", "x2"])
    avg = sp.avg_predictions(fit)
    row = avg.loc[avg["group"] == 3].iloc[0]
    assert row["estimate"] == pytest.approx(0.28500000599517, rel=ML_RTOL)
    assert row["std_error"] == pytest.approx(0.022210214645372, rel=ML_RTOL)
    p = sp.poisson(data=d, y="cnt", x=["x1", "x2"])
    pr0 = sp.avg_predictions(p, type="pr(0)").iloc[0]
    assert pr0["estimate"] == pytest.approx(0.37752645856703, rel=ML_RTOL)
    with pytest.raises(MethodIncompatibility, match="wts"):
        sp.avg_predictions(fit, wts="x1")


def test_robreg_method_rreg_is_sp_rreg(d):
    direct = sp.rreg(d, formula="y ~ x1 + x2")
    routed = sp.robreg("y ~ x1 + x2", d, method="rreg")
    np.testing.assert_array_equal(routed.params.to_numpy(), direct.params.to_numpy())
    np.testing.assert_array_equal(
        routed.std_errors.to_numpy(), direct.std_errors.to_numpy()
    )
    with pytest.raises(MethodIncompatibility, match="psi"):
        sp.robreg("y ~ x1 + x2", d, method="rreg", psi="huber")


@pytest.mark.parametrize(
    "option",
    [
        {"small": False},
        {"breakdown": 0.25},
        {"n_resample": 100},
        {"random_state": 7},
        {"maxiter": 50},
        {"tol": 1e-6},
    ],
)
def test_robreg_method_rreg_refuses_s_mm_options(d, option):
    # these tune the S / MM estimators; rreg would silently ignore them
    with pytest.raises(MethodIncompatibility, match=next(iter(option))):
        sp.robreg("y ~ x1 + x2", d, method="rreg", **option)
