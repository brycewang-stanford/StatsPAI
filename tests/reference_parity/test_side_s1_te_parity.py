"""Treatment-effect tools against R (``_generate_side_s1_te_R.R``)."""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

from ._side_s1_util import FIX, close, load

R = load("side_s1_te_R.json")


@pytest.fixture(scope="module")
def cs():
    return pd.read_csv(FIX / "teffects_cs.csv")


# ---- dose response -----------------------------------------------------------


def _hirano_imbens(cs, **kw):
    return sp.dose_response(
        cs,
        y="ydose",
        treat="tc",
        covariates=["x1", "x2"],
        doses=[0, 0.5, 1, 1.5, 2],
        method="hirano_imbens",
        n_bootstrap=0,
        **kw,
    )


def test_dose_response_matches_causaldrf(cs):
    """hi_est takes the residual variance from ``summary(lm)``."""
    r = _hirano_imbens(cs, density_sd="unbiased")
    close(r.detail["response"], R["hi_est"])


def test_dose_response_residual_sd_changes_little(cs):
    """The default is Stata doseresponse's maximum-likelihood value; the
    analytic SE carries the divisor too, so the two agree to its order."""
    r, ml = _hirano_imbens(cs, density_sd="unbiased"), _hirano_imbens(cs)
    n = len(cs)
    close(r.model_info["sigma"], ml.model_info["sigma"] * np.sqrt(n / (n - 3)))
    close(ml.detail["response"], R["hi_est"], rtol=1e-4)
    close(r.detail["se"], ml.detail["se"], rtol=2 / n)


def test_dose_response_density_sd_is_checked(cs):
    kw = dict(y="ydose", treat="tc", covariates=["x1", "x2"])
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="density_sd"):
        sp.dose_response(cs, method="hirano_imbens", density_sd="n", **kw)
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="density_sd"):
        sp.dose_response(cs, method="dr", density_sd="unbiased", **kw)


# ---- bounds --------------------------------------------------------------------


@pytest.mark.parametrize("y", ["yb", "ydose"])
def test_manski_bounds_match_atebounds(cs, y):
    ref = R[f"atebounds_{y}"]  # arm 0 minus arm 1
    lo, hi = ref["lim"]
    r = sp.manski_bounds(cs, y=y, treat="d", y_lower=lo, y_upper=hi, n_bootstrap=5)
    got = [r.model_info["lower_bound"], r.model_info["upper_bound"]]
    close(got, [-ref["bounds"][1], -ref["bounds"][0]])


@pytest.mark.parametrize("y", ["yb", "ydose"])
def test_horowitz_manski_matches_atebounds(cs, y):
    ref = R[f"atebounds_{y}"]
    lo, hi = ref["lim"]
    r = sp.horowitz_manski(
        cs, y=y, treatment="d", covariates=["x1"], y_lower=lo, y_upper=hi, n_boot=5
    )
    close([r.lower, r.upper], [-ref["bounds"][1], -ref["bounds"][0]])


def _survivor(cs, trimming):
    return sp.survivor_average_causal_effect(
        cs, y="ys", treat="d", survival="s", n_boot=5, seed=0, trimming=trimming
    ).model_info


def test_survivor_bounds_match_basic_lee_bound(cs):
    """The author's R code keeps the whole units below the trimming quantile."""
    r, ref = _survivor(cs, "floor"), R["lee"]
    close(r["mu_01"], ref["mean_no_trim"])
    close([r["sace_lower"], r["sace_upper"]], [ref["lower_bound"], ref["upper_bound"]])
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="trimming"):
        _survivor(cs, "round")


def test_survivor_trimming_rules_bracket_the_exact_share(cs):
    """One unit more (Stata's leebounds, the default), one less, and the
    exact share in between, in proportion to its fraction."""
    n1 = int(((cs.d == 1) & (cs.s == 1)).sum())
    keep = n1 * R["lee"]["p0"]
    k = int(np.floor(keep))
    assert 0.1 < keep - k < 0.9
    f, e, q = (_survivor(cs, t) for t in ("floor", "exact", "quantile"))
    for side in ("sace_lower", "sace_upper"):
        total = [(m[side] + m["mu_01"]) * w for m, w in ((f, k), (e, keep), (q, k + 1))]
        close(total[1], total[0] + (keep - k) * (total[2] - total[0]))


# ---- three arms ------------------------------------------------------------------


def test_multi_treatment_matches_psweight(cs):
    """PSweight's augmented estimator divides each arm's weighted residuals by
    the sum of the weights, the default (and Stata teffects aipw) by n."""
    r = sp.multi_treatment(
        cs,
        y="ymt",
        treat="t3",
        covariates=["x1", "x2"],
        outcome_model="linear",
        se_method="sandwich",
        normalize=True,
    )
    po, se = r.model_info["potential_outcomes"], r.model_info["potential_outcomes_se"]
    close([po[k] for k in range(3)], R["psw_mu"])
    V = np.array(R["psw_V"])
    close([se[k] for k in range(3)], np.sqrt(np.diag(V)))
    se = [np.sqrt(V[0, 0] + V[k, k] - 2 * V[0, k]) for k in (1, 2)]
    close(r.detail.set_index("treatment").loc[[1, 2], "se"], se)
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="normalize"):
        sp.multi_treatment(cs, "ymt", "t3", ["x1"], normalize="n")


# ---- propensity score ---------------------------------------------------------------


@pytest.mark.parametrize("model", ["logit", "probit"])
def test_pscore_matches_glm(model):
    d = pd.read_csv(FIX / "matching_lalonde.csv")
    x = "age educ married nodegree re74 re75 black hispan".split()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.pscore(d, "treat", x, ps_model=model)
    close(np.asarray(r.pscore), R[f"ps_{model}"])


# ---- instruments ----------------------------------------------------------------------


def test_dist_iv_aai_matches_quantreg_on_kappa_weights():
    d = pd.read_csv(FIX / "ivqte_weights.csv")
    q = [0.25, 0.5, 0.75]
    r = sp.dist_iv(d, "y", "d", "z", ["x", "b"], q, method="aai", se="none")
    c = r.coefficients.set_index(["quantile", "term"])["estimate"]
    for t in q:
        got = [c[(t, k)] for k in ("_cons", "d", "x", "b")]
        close(got, R[f"aai_{int(100 * t)}"])
    close(r.complier_share, R["aai_share"])


def test_dist_iv_unconditional_matches_weighted_quantiles():
    d = pd.read_csv(FIX / "ivqte_weights.csv")
    q = [0.1, 0.25, 0.5, 0.75, 0.9]
    r = sp.dist_iv(d, "y", "d", "z", ["x", "b"], q, se="none")
    close(r.late_q, R["lqte"])


@pytest.mark.parametrize(
    "key, kw",
    [
        ("plain", {}),
        ("cov", dict(covariates=["w1", "w2"])),
        ("cov_robust", dict(covariates=["w1", "w2"], robust=True)),
        ("cov_cluster", dict(covariates=["w1", "w2"], cluster="cl")),
    ],
)
def test_iv_mediate_matches_ivreg(key, kw):
    d = pd.read_csv(FIX / "iv_mediate.csv")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.iv_mediate(
            d,
            y="y",
            treat="t",
            mediator="m",
            instrument="z",
            equations="independent",
            small=True,
            **kw,
        )
    ref = R[f"ivm_{key}"]
    e = r.estimates
    (a, sa), (b, sb) = ref["t_m"], ref["m_y"]
    close(e.loc["total", "coef"], ref["total"][0])
    close(e.loc["direct", "coef"], ref["t_y"][0])
    close(e.loc["indirect", "coef"], a * b)
    close(e.loc["total", "se"], ref["total"][1])
    close(e.loc["direct", "se"], ref["t_y"][1])
    close(e.loc["indirect", "se"], np.hypot(a * sb, b * sa))


@pytest.mark.parametrize(
    "key, kw",
    [
        ("robust", {}),
        ("cluster", dict(cluster="g")),
        ("absorb", dict(cluster="g", absorb="f")),
    ],
)
def test_zero_first_stage_matches_fixest(key, kw):
    d = pd.read_csv(FIX / "zero_first_stage.csv")
    r = sp.zero_first_stage(
        d, y="y", endog="d", instrument="z", zfs="zfs", exog="x", n_boot=0, **kw
    )
    ref = R[f"zfs_{key}"]
    close([r.first_stage_zfs, r.first_stage_zfs_se], ref["pi_zfs"])
    close([r.reduced_form_zfs, r.reduced_form_zfs_se], ref["gamma"])
    close([r.first_stage_main, r.first_stage_main_se], ref["pi_main"])
    close([r.beta_iv, r.beta_iv_se], ref["iv"])
    pi, gamma, rho = ref["pi_main"][0], ref["gamma"][0], ref["rho"][0]
    close(r.beta_zfs_corrected, (rho - gamma) / pi)


def test_rotemberg_summary_matches_bartik_weight():
    panel = pd.read_csv(FIX / "rotemberg_panel.csv")
    sh = pd.read_csv(FIX / "rotemberg_shocks.csv")
    shares = [c for c in panel.columns if c.startswith("sh")]
    shocks = pd.DataFrame(
        {"period": sh.year, "industry": "sh" + sh.ind.astype(str), "g": sh.g}
    )
    r = sp.rotemberg_summary(
        panel,
        y="y",
        x="x",
        shares=shares,
        shocks=shocks,
        time="year",
        covariates=["c1", "c2", "t2"],
        weights="w",
        cluster="unit",
    )
    ref = pd.DataFrame(R["bw"]).rename(columns={"ind": "industry", "year": "period"})
    m = r["cells"].merge(ref, on=["industry", "period"], suffixes=("", "_r"))
    assert len(m) == len(ref) == len(r["cells"])
    for k in ("g", "alpha", "beta"):
        close(m[k], m[k + "_r"])
    # the overall estimate is the alpha-weighted sum of the just-identified ones
    close(r["beta"], float((ref.alpha * ref.beta).sum()))


# ---- survival ---------------------------------------------------------------------------


def test_gformula_survival_matches_glm_standardisation():
    d = pd.read_csv(FIX / "gformula_survival_data.csv")
    d["survtime"] = np.where(d.death == 1, (d.yrdth - 83) * 12 + d.modth, 120.0)
    hz = "qsmk + qsmk:time + qsmk:I(time**2) + time + I(time**2)"
    x = (
        " + sex + race + age + I(age**2) + C(education) + smokeintensity"
        " + I(smokeintensity**2) + smokeyrs + I(smokeyrs**2) + C(exercise)"
        " + C(active) + wt71 + I(wt71**2)"
    )
    for key, formula in (("gf_plain", hz), ("gf_std", hz + x)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = sp.gformula_survival(
                d, duration="survtime", event="death", treat="qsmk", formula=formula
            )
        c = r.curves.set_index("time").loc[[24, 60, 120]]
        close(c["S0"], R[key]["S0"])
        close(c["S1"], R[key]["S1"])
        assert r.n_person_time == R["gf_n"]
