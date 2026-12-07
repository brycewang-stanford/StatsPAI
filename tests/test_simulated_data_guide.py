"""The numbers printed in docs/guides/simulated_data.md."""

import warnings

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


def test_rd_manipulation_numbers():
    rd = sp.dgp_rd(n=4000, effect=0.3, seed=1)
    bad = sp.dgp_rd(n=4000, effect=0.3, seed=1, manipulation=0.4)
    assert round(sp.rdrobust(rd, y="y", x="x", c=0).estimate, 4) == 0.3148
    assert round(sp.rddensity(rd, x="x", c=0).pvalue, 4) == 0.7437
    with pytest.warns(Warning, match="sorting"):
        est = sp.rdrobust(bad, y="y", x="x", c=0).estimate
    assert round(est, 4) == 0.6099
    assert round(sp.rddensity(bad, x="x", c=0).pvalue, 4) == 0.0103


def _sc(df):
    return sp.synth(
        df,
        outcome="y",
        unit="unit",
        time="time",
        treated_unit=0,
        treatment_time=20,
        placebo=False,
    )


def test_synth_spillover_and_level_shift_numbers():
    base = _sc(sp.dgp_synth(effect=1.0, seed=3))
    spill = _sc(sp.dgp_synth(effect=1.0, seed=3, spillover=0.4))
    level = _sc(sp.dgp_synth(effect=1.0, seed=3, level_shift=4.0))
    assert round(base.estimate, 4) == 1.2268
    assert round(spill.estimate, 4) == 0.8268
    assert spill.estimate - base.estimate == pytest.approx(-0.4, abs=1e-9)
    assert round(base.model_info["pre_treatment_rmse"], 2) == 0.32
    assert round(level.model_info["pre_treatment_rmse"], 2) == 2.58
    assert round(base.estimate, 2) == 1.23
    assert round(level.estimate, 2) == 4.05


def test_overlap_violation_numbers():
    obs = sp.dgp_observational(n=2000, effect=0.5, seed=0, overlap_violation=1.0)
    shares = obs.groupby(obs["x1"] > 1.0)["treatment"].mean().round(3).to_dict()
    assert shares == {False: 0.496, True: 1.0}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = sp.ipw(obs, y="y", treat="treatment", covariates=["x1", "x2"], seed=0)
    # the guide shows the covariate-support warning and its share
    support = [
        w for w in caught if "where the sample has no controls" in str(w.message)
    ]
    assert len(support) == 1
    assert "26% of the treated units (300)" in str(support[0].message)
    assert round(fit.model_info["covariate_support"]["share"], 4) == 0.2613
    assert round(fit.diagnostics["pscore_max"], 2) == 0.92
    assert fit.estimate == pytest.approx(0.5, abs=0.05)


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


def test_hidden_confounding_moves_adjusted_estimates_by_its_size():
    base = sp.dgp_observational(n=2000, effect=0.5, seed=0)
    bad = sp.dgp_observational(n=2000, effect=0.5, seed=0, hidden_confounding=0.4)
    printed = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for d in (base, bad):
            ipw = sp.ipw(d, y="y", treat="treatment", covariates=["x1", "x2"], seed=0)
            ols = sp.regress("y ~ treatment + x1 + x2", data=d)
            printed.append((round(ipw.estimate, 4), round(ols.params["treatment"], 4)))
    assert printed == [(0.4631, 0.4609), (0.8631, 0.8609)]
