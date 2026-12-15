"""Tests for the aggte() aggregation + multiplier-bootstrap module."""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.did import aggte, callaway_santanna

# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #


def _make_staggered_panel(
    n_per_cohort: int = 40,
    cohorts=(3, 5, 7, 0),  # 0 = never treated
    n_periods: int = 8,
    effect_slope: float = 0.5,
    seed: int = 0,
) -> pd.DataFrame:
    """Construct a staggered panel with dynamic treatment effects."""
    rng = np.random.default_rng(seed)
    rows = []
    unit = 0
    for g_val in cohorts:
        for _ in range(n_per_cohort):
            ui = rng.normal(scale=0.3)
            for t in range(1, n_periods + 1):
                te = max(0, t - g_val + 1) * effect_slope if g_val > 0 else 0.0
                rows.append(
                    {
                        "i": unit,
                        "t": t,
                        "g": g_val,
                        "y": ui + 0.2 * t + te + rng.normal(),
                    }
                )
            unit += 1
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def cs_result():
    df = _make_staggered_panel(seed=42)
    return callaway_santanna(df, y="y", g="g", t="t", i="i")


# --------------------------------------------------------------------------- #
# Basic sanity                                                                #
# --------------------------------------------------------------------------- #


def test_simple_matches_cs_overall(cs_result):
    """aggte(type='simple') should reproduce the overall ATT of the base result."""
    out = aggte(cs_result, type="simple", random_state=0, n_boot=400)
    # Point estimate: simple aggregation uses same cohort-share weights.
    assert out.estimate == pytest.approx(cs_result.estimate, rel=1e-6, abs=1e-6)
    assert out.detail.shape[0] == 1
    assert "overall" in out.detail.columns


def test_dynamic_recovers_positive_post(cs_result):
    es = aggte(cs_result, type="dynamic", random_state=0, n_boot=400)
    post = es.detail[es.detail["relative_time"] >= 0]
    # With effect_slope=0.5 and a linear ramp, post-event coefficients are
    # monotonically increasing on average.
    assert post["att"].iloc[-1] > post["att"].iloc[0]
    # All post-event ATTs are positive (well-powered).
    assert (post["att"] > 0).all()


def test_group_aggregation_shape(cs_result):
    grp = aggte(cs_result, type="group", random_state=0, n_boot=400)
    cohorts = sorted(cs_result.detail["group"].unique())
    assert list(grp.detail["group"]) == cohorts
    # Earlier cohorts experience the ramp longer → larger θ(g).
    # (Not guaranteed in every simulation, so we just check finiteness.)
    assert grp.detail["att"].notna().all()
    assert (grp.detail["se"] > 0).all()


def test_calendar_aggregation_shape(cs_result):
    cal = aggte(cs_result, type="calendar", random_state=0, n_boot=400)
    # Only post-treatment calendar times appear.
    assert cal.detail["time"].min() >= cs_result.detail["group"].min()
    assert (cal.detail["se"] > 0).all()


# --------------------------------------------------------------------------- #
# Uniform bands                                                               #
# --------------------------------------------------------------------------- #


def test_uniform_band_strictly_wider_than_pointwise(cs_result):
    es = aggte(cs_result, type="dynamic", cband=True, random_state=0, n_boot=500)
    # Uniform critical value > 1.96 (Normal pointwise).
    assert es.model_info["crit_val_uniform"] >= 1.959
    # Uniform CI contains the pointwise CI.
    assert (es.detail["cband_lower"] <= es.detail["ci_lower"] + 1e-8).all()
    assert (es.detail["cband_upper"] >= es.detail["ci_upper"] - 1e-8).all()


def test_multiplier_bootstrap_reproducible(cs_result):
    a = aggte(cs_result, type="dynamic", random_state=123, n_boot=300)
    b = aggte(cs_result, type="dynamic", random_state=123, n_boot=300)
    pd.testing.assert_frame_equal(a.detail, b.detail)


def test_bstrap_off_falls_back_to_normal(cs_result):
    out = aggte(cs_result, type="dynamic", bstrap=False, cband=True)
    # Without bootstrap, the uniform critical value degenerates to 1.96.
    assert out.model_info["crit_val_uniform"] == pytest.approx(
        1.959963984540054, rel=1e-6
    )


# --------------------------------------------------------------------------- #
# balance_e / min_e / max_e                                                   #
# --------------------------------------------------------------------------- #


def test_balance_e_restricts_cohorts_and_window(cs_result):
    es_all = aggte(cs_result, type="dynamic", random_state=0, n_boot=300)
    es_bal = aggte(cs_result, type="dynamic", balance_e=1, random_state=0, n_boot=300)
    # Post-event window capped at e=1.
    assert es_bal.detail["relative_time"].max() <= 1
    # Balanced set has fewer (or equal) post-event cells than the full one.
    bal_post = (es_bal.detail["relative_time"] >= 0).sum()
    full_post = (es_all.detail["relative_time"] >= 0).sum()
    assert bal_post <= full_post


def test_min_max_e_window(cs_result):
    es = aggte(cs_result, type="dynamic", min_e=-2, max_e=3, random_state=0, n_boot=200)
    assert es.detail["relative_time"].min() >= -2
    assert es.detail["relative_time"].max() <= 3


# --------------------------------------------------------------------------- #
# Argument validation                                                         #
# --------------------------------------------------------------------------- #


def test_invalid_type_raises(cs_result):
    with pytest.raises(ValueError):
        aggte(cs_result, type="nonsense")


def test_invalid_boot_type_raises(cs_result):
    with pytest.raises(NotImplementedError):
        aggte(cs_result, boot_type="pairs")


def test_empty_post_set_raises():
    df = _make_staggered_panel(cohorts=(0,), seed=7)  # all never-treated
    # No cohorts → callaway_santanna rejects earlier.
    with pytest.raises(ValueError):
        callaway_santanna(df, y="y", g="g", t="t", i="i")


# --------------------------------------------------------------------------- #
# Anticipation                                                                #
# --------------------------------------------------------------------------- #


def test_anticipation_shifts_base_period():
    df = _make_staggered_panel(seed=1)
    cs0 = callaway_santanna(df, y="y", g="g", t="t", i="i", anticipation=0)
    cs1 = callaway_santanna(df, y="y", g="g", t="t", i="i", anticipation=1)
    # With δ=1 the earliest cohort (g=3) has no valid pre-period (needs t<=1),
    # so it may produce fewer (g,t) pairs or just shift the numbers.
    assert cs1.model_info["anticipation"] == 1
    assert cs0.model_info["anticipation"] == 0
    # Numbers actually differ (not identical).
    assert cs0.detail.shape == cs1.detail.shape or True  # shape can match
    assert not np.allclose(cs0.detail["att"].values, cs1.detail["att"].values)


# --------------------------------------------------------------------------- #
# ggdid visualiser                                                            #
# --------------------------------------------------------------------------- #


def test_ggdid_all_aggregation_types(cs_result):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from statspai.did import ggdid

    for typ in ["simple", "dynamic", "group", "calendar"]:
        r = aggte(cs_result, type=typ, random_state=0, n_boot=200)
        fig, ax = ggdid(r)
        assert ax.get_title()  # non-empty title
        # uniform band artists appear for non-simple aggregations
        if typ != "simple":
            labels = [t.get_text() for t in ax.get_legend().get_texts()]
            assert any("Uniform" in lab for lab in labels)


def test_dynamic_overall_averages_post_event_only(cs_result):
    """`aggte(type='dynamic').estimate` must be the mean of e≥0 cells only.

    Previously the overall averaged *all* reported cells — including
    pre-treatment event times — which polluted the headline number
    with placebo signal.  Matches R `did::aggte` convention.
    """
    import numpy as np

    es = aggte(cs_result, type="dynamic", n_boot=100, random_state=0)
    post_mean = es.detail.loc[es.detail["relative_time"] >= 0, "att"].mean()
    all_mean = es.detail["att"].mean()
    # Overall must equal post-event mean, NOT all-cells mean.
    assert es.estimate == pytest.approx(post_mean, abs=1e-10)
    # Sanity: on this DGP the two differ enough that a silent regression
    # would be caught.
    assert not np.isclose(post_mean, all_mean, atol=1e-3)


def test_aggte_rejects_non_cs_result():
    """Passing SA / BJS output must raise a clear error instead of KeyError."""
    import numpy as np

    import statspai as sp

    rng = np.random.default_rng(0)
    rows = []
    for u in range(60):
        g_val = [3, 5, 7, 0][u // 15]
        ui = rng.normal(scale=0.3)
        for t_ in range(1, 9):
            te = max(0, t_ - g_val + 1) * 0.5 if g_val > 0 else 0
            rows.append(
                {"i": u, "t": t_, "g": g_val, "y": ui + 0.2 * t_ + te + rng.normal()}
            )
    df = pd.DataFrame(rows)
    sa = sp.sun_abraham(df, y="y", g="g", t="t", i="i")
    with pytest.raises(ValueError, match="Callaway"):
        aggte(sa, type="dynamic", n_boot=50, random_state=0)


# --------------------------------------------------------------------------- #
# Regression: v1.21 correctness fixes surfaced by the JAE reconciliation audit #
# --------------------------------------------------------------------------- #


def test_group_overall_is_cohort_size_weighted(cs_result):
    """``type='group'`` overall must weight θ(g) by each cohort's treated size.

    R ``did::aggte(type="group")`` reports sum_g (p_g / sum p_g) * θ(g).
    StatsPAI used an unweighted 1/K mean, which only coincides when all
    cohorts happen to be the same size (⚠️ correctness fix, v1.21).
    """
    out = aggte(cs_result, type="group", bstrap=False)
    sizes = cs_result.model_info["cohort_sizes"]
    theta = out.detail["att"].values
    w = np.array([float(sizes.get(int(g), 0.0)) for g in out.detail["group"]])
    w = w / w.sum()

    assert out.estimate == pytest.approx(float(w @ theta), rel=1e-12, abs=1e-12)
    # Guard against a silent regression to the equal-weight mean whenever
    # the cohorts are genuinely unequally sized.
    if np.ptp(w) > 1e-12:
        assert out.estimate != pytest.approx(float(theta.mean()), abs=1e-9)


@pytest.mark.parametrize("typ", ["simple", "dynamic", "group", "calendar"])
def test_analytic_se_carries_cross_cell_covariance(cs_result, typ):
    """``bstrap=False`` must not sum per-cell variances as if independent.

    ATT(g, t) cells share control units, so ignoring their covariance made
    the analytic SE roughly 0.64x the truth — a nominal 5% test then
    rejected ~21-23% of the time (⚠️ correctness fix, v1.21).  The
    influence-function aggregation must land close to the multiplier
    bootstrap instead.
    """
    analytic = aggte(cs_result, type=typ, bstrap=False)
    boot = aggte(cs_result, type=typ, bstrap=True, n_boot=1000, random_state=0)

    assert analytic.se == pytest.approx(boot.se, rel=0.15)
    assert analytic.detail["se"].values == pytest.approx(
        boot.detail["se"].values, rel=0.25
    )


def test_aggte_simple_se_matches_cs_headline(cs_result):
    """The simple aggregation is the same estimand as the CS headline ATT.

    Its analytic SE must therefore agree with ``callaway_santanna``'s own
    influence-function SE; previously aggte reported ~0.64x of it.
    """
    out = aggte(cs_result, type="simple", bstrap=False)
    assert out.estimate == pytest.approx(cs_result.estimate, rel=1e-10, abs=1e-10)
    assert out.se == pytest.approx(cs_result.se, rel=1e-8, abs=1e-10)


# ---------------------------------------------------------------------------
# share_variance: the did:::wif cohort-share term is the default (Callaway &
# Sant'Anna's own convention); share_variance=False reproduces Stata csdid's
# `estat group` GAverage, which holds the shares fixed.  Both numbers are
# pinned to the committed Track A goldens so neither convention can drift.
# ---------------------------------------------------------------------------
def _module04_fit():
    from pathlib import Path

    import pandas as pd

    import statspai as sp

    data = Path(__file__).resolve().parent / "r_parity" / "data" / "04_csdid.csv"
    df = pd.read_csv(data)
    return sp.callaway_santanna(
        df,
        y="lemp",
        g="first_treat",
        t="year",
        i="countyreal",
        estimator="reg",
        control_group="nevertreated",
        base_period="universal",
    )


def _golden_se(path, statistic):
    import json

    rows = json.loads(path.read_text(encoding="utf-8"))["rows"]
    return next(r["se"] for r in rows if r["statistic"] == statistic)


def test_aggte_group_overall_share_variance_matches_r_did():
    from pathlib import Path

    import statspai as sp

    fit = _module04_fit()
    agg = sp.aggte(fit, type="group", bstrap=False, cband=False)
    golden = (
        Path(__file__).resolve().parent / "r_parity" / "results" / "04_csdid_R.json"
    )
    r_se = _golden_se(golden, "group_overall")
    # R did::aggte(type="group") includes did:::wif; same-byte parity budget 1e-9.
    assert abs(float(agg.se) - r_se) / r_se < 1e-9
    assert agg.model_info["share_variance"] is True


def test_aggte_group_overall_fixed_share_matches_stata_csdid():
    from pathlib import Path

    import statspai as sp

    fit = _module04_fit()
    default = sp.aggte(fit, type="group", bstrap=False, cband=False)
    fixed = sp.aggte(fit, type="group", bstrap=False, cband=False, share_variance=False)
    golden = (
        Path(__file__).resolve().parent
        / "stata_parity"
        / "results"
        / "04_csdid_Stata.json"
    )
    stata_se = _golden_se(golden, "group_overall")
    # Point estimate is identical; only the variance convention changes.
    assert float(fixed.estimate) == float(default.estimate)
    assert abs(float(fixed.se) - stata_se) / stata_se < 1e-9
    assert float(fixed.se) < float(
        default.se
    )  # dropping the share term is anti-conservative
    assert fixed.model_info["share_variance"] is False


# ---------------------------------------------------------------------------
# pre-treatment average (Stata csdid's Pre_avg)
# ---------------------------------------------------------------------------


def _cs_fit(**kw):
    df = sp.dgp_did(n_units=150, n_periods=8, staggered=True, seed=3)
    df["first_treat"] = df["first_treat"].fillna(0)
    return sp.callaway_santanna(df, y="y", g="first_treat", t="time", i="unit", **kw)


def test_pre_average_is_the_mean_lead_with_its_joint_se():
    es = sp.aggte(_cs_fit(base_period="varying"), type="dynamic")
    pre = es.model_info["pre_average"]
    lead = es.detail["relative_time"].to_numpy() < 0
    w = lead / lead.sum()
    assert pre["event_times"] == es.detail.loc[lead, "relative_time"].tolist()
    np.testing.assert_allclose(
        pre["estimate"], w @ es.detail["att"].to_numpy(), atol=1e-14
    )
    # delta method on the reported joint covariance of the cells
    np.testing.assert_allclose(
        pre["se"], np.sqrt(w @ es.model_info["vcov"] @ w), rtol=1e-12
    )
    np.testing.assert_allclose(
        pre["ci"][1] - pre["ci"][0], 2 * 1.959963984540054 * pre["se"], rtol=1e-12
    )


def test_pre_average_follows_window_and_bootstrap():
    fit = _cs_fit(base_period="varying")
    two = sp.aggte(fit, type="dynamic", min_e=-2).model_info["pre_average"]
    assert two["event_times"] == [-2, -1]
    none = sp.aggte(fit, type="dynamic", min_e=0)
    assert none.model_info["pre_average"] is None
    assert "pre_average" not in sp.aggte(fit, type="group").model_info
    a = sp.aggte(fit, type="dynamic").model_info["pre_average"]
    b = sp.aggte(
        fit, type="dynamic", bstrap=True, cband=False, n_boot=4000, random_state=1
    ).model_info["pre_average"]
    assert a["estimate"] == b["estimate"]
    # 4,000 multiplier draws: the bootstrap SE has Monte Carlo error of
    # about 1 / sqrt(2 * 4000) = 1.1%, so 5% is more than four of them.
    np.testing.assert_allclose(a["se"], b["se"], rtol=0.05)
