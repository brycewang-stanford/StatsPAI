"""The numbers printed in docs/guides/simulated_data.md."""

import pytest

import statspai as sp

KW = dict(n_units=200, n_periods=10, effect=0.5, seed=42)


def did_means(df):
    ever = df["first_treat"].notna()
    post = df["time"] >= 5

    def m(a, b):
        return df.loc[a & b, "y"].mean()

    return (m(ever, post) - m(ever, ~post)) - (m(~ever, post) - m(~ever, ~post))


def test_truth_is_stored_in_attrs():
    assert sp.dgp_did(**KW).attrs["true_effect"] == 0.5


def test_baseline_did_of_means():
    assert round(did_means(sp.dgp_did(**KW)), 4) == 0.471


def test_trend_violation_bias_is_slope_times_period_gap():
    base = did_means(sp.dgp_did(**KW))
    bad = did_means(sp.dgp_did(**KW, trend_violation=0.1))
    assert round(bad, 4) == 0.971
    # mean post period 7, mean pre period 2: 0.1 * (7 - 2)
    assert bad - base == pytest.approx(0.5, abs=1e-10)


def test_anticipation_bias_is_effect_times_share_of_pre_periods():
    base = did_means(sp.dgp_did(**KW))
    early = did_means(sp.dgp_did(**KW, anticipation=2))
    # 2 of the 5 pre-periods already carry the effect of 0.5
    assert early - base == pytest.approx(-0.2, abs=1e-10)


def test_exclusion_violation_moves_the_iv_estimate():
    def beta(df):
        fit = sp.ivreg("y ~ (treatment ~ instrument)", data=df)
        return float(fit.params["treatment"])

    clean = sp.dgp_iv(n=2000, effect=0.5, seed=4)
    leaky = sp.dgp_iv(n=2000, effect=0.5, seed=4, exclusion_violation=0.2)
    assert round(beta(clean), 4) == 0.5229
    assert round(beta(leaky), 4) == 0.9449


def test_first_stage_strength_does_not_see_the_exclusion_violation():
    key = "First-stage F (treatment)"
    clean = sp.dgp_iv(n=2000, effect=0.5, seed=4)
    leaky = sp.dgp_iv(n=2000, effect=0.5, seed=4, exclusion_violation=0.2)
    f0 = sp.ivreg("y ~ (treatment ~ instrument)", data=clean).diagnostics[key]
    f1 = sp.ivreg("y ~ (treatment ~ instrument)", data=leaky).diagnostics[key]
    assert f1 == pytest.approx(f0, rel=1e-12)


@pytest.mark.parametrize(
    "name, key",
    [
        ("dgp_rct", "true_effect"),
        ("dgp_cluster_rct", "true_effect"),
        ("dgp_observational", "true_effect"),
        ("dgp_did", "true_effect"),
        ("dgp_panel", "true_effect"),
        ("dgp_iv", "true_effect"),
        ("dgp_rd", "true_effect"),
        ("dgp_rd_kink", "true_kink"),
        ("dgp_rd_multi", "true_effects"),
        ("dgp_rd_2d", "true_effect"),
        ("dgp_rd_hte", "true_ate"),
        ("dgp_rdit", "true_effect"),
        ("dgp_synth", "true_effect"),
        ("dgp_bunching", "true_effect"),
    ],
)
def test_generator_table_lists_the_real_attrs_key(name, key):
    assert key in getattr(sp, name)(seed=0).attrs
