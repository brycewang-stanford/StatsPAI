"""Assumption-violation switches of the ``sp.dgp_*`` generators.

Covered: ``dgp_did``, ``dgp_iv``, ``dgp_rd``, ``dgp_synth`` and
``dgp_observational``.

Each switch is a deterministic shift applied after all random draws, so every
assertion below is an identity against the frame generated with the defaults.
"""

import numpy as np
import pandas as pd
import pytest

import statspai as sp

# Floating-point slack for ``(y0 + shift) - y0``; the shifts are O(1).
ATOL = 1e-12


@pytest.mark.parametrize("staggered", [False, True])
def test_defaults_reproduce_the_frame_without_violations(staggered):
    base = sp.dgp_did(n_units=40, n_periods=10, seed=7, staggered=staggered)
    same = sp.dgp_did(
        n_units=40,
        n_periods=10,
        seed=7,
        staggered=staggered,
        anticipation=0,
        trend_violation=0.0,
    )
    pd.testing.assert_frame_equal(base, same)
    assert "violations" not in base.attrs


@pytest.mark.parametrize("staggered", [False, True])
def test_trend_violation_adds_a_linear_trend_to_ever_treated_units(staggered):
    kw = dict(n_units=40, n_periods=10, seed=3, staggered=staggered)
    base = sp.dgp_did(**kw)
    bad = sp.dgp_did(**kw, trend_violation=0.25)
    ever = base["first_treat"].notna().to_numpy()
    expected = 0.25 * base["time"].to_numpy() * ever
    np.testing.assert_allclose(
        (bad["y"] - base["y"]).to_numpy(), expected, rtol=0, atol=ATOL
    )
    # everything but the outcome is untouched
    cols = [c for c in base.columns if c != "y"]
    pd.testing.assert_frame_equal(base[cols], bad[cols])
    assert bad.attrs["violations"] == {"anticipation": 0, "trend_violation": 0.25}
    assert bad.attrs["true_effect"] == base.attrs["true_effect"]


@pytest.mark.parametrize("staggered", [False, True])
def test_anticipation_moves_the_effect_k_periods_before_adoption(staggered):
    kw = dict(n_units=40, n_periods=12, effect=0.8, seed=5, staggered=staggered)
    base = sp.dgp_did(**kw)
    early = sp.dgp_did(**kw, anticipation=2)
    t = base["time"].to_numpy()
    g = base["first_treat"].to_numpy()  # NaN for never-treated
    window = (t >= g - 2) & (t < g)  # False wherever g is NaN
    assert window.any()
    np.testing.assert_allclose(
        (early["y"] - base["y"]).to_numpy(), 0.8 * window, rtol=0, atol=ATOL
    )
    # the recorded adoption date does not move
    pd.testing.assert_series_equal(base["treated"], early["treated"])
    pd.testing.assert_series_equal(base["first_treat"], early["first_treat"])


def test_anticipation_uses_each_units_own_effect_when_heterogeneous():
    kw = dict(n_units=30, n_periods=10, seed=11, heterogeneous=True)
    base = sp.dgp_did(**kw)
    early = sp.dgp_did(**kw, anticipation=1)
    diff = (early["y"] - base["y"]).to_numpy()
    t = base["time"].to_numpy()
    g = base["first_treat"].to_numpy()
    window = t == g - 1
    # outside the anticipation window nothing changes
    np.testing.assert_allclose(diff[~window], 0.0, rtol=0, atol=ATOL)
    # inside it, units differ: the shift is the unit effect, not the mean
    assert np.ptp(diff[window]) > 1e-3


@pytest.mark.parametrize(
    "kwargs",
    [
        {"anticipation": -1},
        {"anticipation": 1.5},
        {"anticipation": True},
        {"anticipation": 1, "ddd": True},
        {"trend_violation": float("nan")},
    ],
)
def test_dgp_did_rejects_invalid_violation_arguments(kwargs):
    with pytest.raises(ValueError):
        sp.dgp_did(n_units=10, n_periods=6, seed=0, **kwargs)


def test_exclusion_violation_adds_the_instrument_to_the_outcome():
    base = sp.dgp_iv(n=400, seed=2)
    same = sp.dgp_iv(n=400, seed=2, exclusion_violation=0.0)
    pd.testing.assert_frame_equal(base, same)
    assert "violations" not in base.attrs

    bad = sp.dgp_iv(n=400, seed=2, exclusion_violation=0.3)
    np.testing.assert_allclose(
        (bad["y"] - base["y"]).to_numpy(),
        0.3 * base["instrument"].to_numpy(),
        rtol=0,
        atol=ATOL,
    )
    cols = [c for c in base.columns if c != "y"]
    pd.testing.assert_frame_equal(base[cols], bad[cols])
    assert bad.attrs["violations"] == {"exclusion_violation": 0.3}


def test_exclusion_violation_shifts_the_wald_estimand_by_the_documented_amount():
    # Just-identified IV without covariates: beta = Cov(z, y) / Cov(z, d).
    base = sp.dgp_iv(n=2000, seed=4)
    bad = sp.dgp_iv(n=2000, seed=4, exclusion_violation=0.2)
    z = base["instrument"].to_numpy()
    d = base["treatment"].to_numpy()

    def wald(y):
        return np.cov(z, y)[0, 1] / np.cov(z, d)[0, 1]

    shift = 0.2 * np.var(z, ddof=1) / np.cov(z, d)[0, 1]
    np.testing.assert_allclose(
        wald(bad["y"].to_numpy()) - wald(base["y"].to_numpy()),
        shift,
        rtol=1e-10,
    )


def test_exclusion_violation_applies_to_every_instrument():
    base = sp.dgp_iv(n=300, n_instruments=3, seed=6)
    bad = sp.dgp_iv(n=300, n_instruments=3, seed=6, exclusion_violation=-0.1)
    zsum = base[["instrument_1", "instrument_2", "instrument_3"]].sum(axis=1)
    np.testing.assert_allclose(
        (bad["y"] - base["y"]).to_numpy(), -0.1 * zsum.to_numpy(), rtol=0, atol=ATOL
    )


def test_dgp_iv_rejects_non_finite_exclusion_violation():
    with pytest.raises(ValueError):
        sp.dgp_iv(n=50, seed=0, exclusion_violation=float("inf"))


# ---------------------------------------------------------------------------
# dgp_rd
# ---------------------------------------------------------------------------

RD_SD = 0.3  # outcome-shock SD inside dgp_rd


def _rd_shock(df, effect=0.3):
    """Recover the outcome shock of a sharp dgp_rd frame at the defaults."""
    xc = df["x"].to_numpy()  # cutoff 0, half-width 1 at the defaults
    return df["y"].to_numpy() - (0.5 * xc + 0.3 * xc**2) - effect * df["treatment"]


@pytest.mark.parametrize("fuzzy", [False, True])
def test_dgp_rd_defaults_reproduce_the_frame(fuzzy):
    base = sp.dgp_rd(n=300, seed=8, fuzzy=fuzzy)
    same = sp.dgp_rd(
        n=300, seed=8, fuzzy=fuzzy, manipulation=0.0, continuity_violation=0.0
    )
    pd.testing.assert_frame_equal(base, same)
    assert "violations" not in base.attrs


def test_manipulation_mirrors_units_below_the_cutoff_with_a_positive_shock():
    base = sp.dgp_rd(n=2000, seed=9)
    bad = sp.dgp_rd(n=2000, seed=9, manipulation=0.25)
    xb = base["x"].to_numpy()
    eps = _rd_shock(base).to_numpy()
    movers = (xb >= -0.25) & (xb < 0) & (eps > 0)
    assert movers.sum() > 50
    # movers report the mirrored score, are treated, and keep their shock
    np.testing.assert_allclose(bad["x"].to_numpy(), np.where(movers, -xb, xb), atol=0)
    np.testing.assert_array_equal(bad["treatment"].to_numpy(), (bad["x"] >= 0) * 1.0)
    np.testing.assert_allclose(_rd_shock(bad).to_numpy(), eps, rtol=0, atol=ATOL)
    # no one else moves; units below the window keep their outcome
    pd.testing.assert_frame_equal(base[~movers], bad[~movers])
    assert bad.attrs["violations"] == {
        "manipulation": 0.25,
        "continuity_violation": 0.0,
    }


def test_manipulation_bias_matches_the_documented_constant():
    # Inside the window the shock mean is E[e | e > 0] / 3 above the cutoff
    # (half the movers' mass on top of the original density) and
    # -E[e | e > 0] below it, so the jump grows by (4/3) * sd * sqrt(2/pi).
    # Pooled over three seeds of n = 400k the Monte Carlo SD of the local
    # linear jump within h = 0.25 is about 0.002; the tolerance is 5 SD.
    target = 4 / 3 * RD_SD * np.sqrt(2 / np.pi)

    def jump(df, h=0.25):
        x, y = df["x"].to_numpy(), df["y"].to_numpy()
        ends = []
        for side in (x >= 0, x < 0):
            m = side & (np.abs(x) <= h)
            X = np.c_[np.ones(m.sum()), x[m]]
            ends.append(np.linalg.lstsq(X, y[m], rcond=None)[0][0])
        return ends[0] - ends[1]

    gaps = [
        jump(sp.dgp_rd(n=400_000, seed=s, manipulation=0.3))
        - jump(sp.dgp_rd(n=400_000, seed=s))
        for s in range(3)
    ]
    assert np.mean(gaps) == pytest.approx(target, abs=0.01)


@pytest.mark.parametrize("fuzzy", [False, True])
def test_continuity_violation_adds_a_jump_at_the_cutoff(fuzzy):
    kw = dict(n=500, seed=10, fuzzy=fuzzy, cutoff=1.5, bandwidth_relevant=0.8)
    base = sp.dgp_rd(**kw)
    bad = sp.dgp_rd(**kw, continuity_violation=-0.4)
    above = (base["x"] >= 1.5).to_numpy()
    np.testing.assert_allclose(
        (bad["y"] - base["y"]).to_numpy(), -0.4 * above, rtol=0, atol=ATOL
    )
    pd.testing.assert_frame_equal(base[["x", "treatment"]], bad[["x", "treatment"]])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"manipulation": -0.1},
        {"manipulation": 1.5},
        {"manipulation": float("nan")},
        {"manipulation": 0.2, "fuzzy": True},
        {"continuity_violation": float("inf")},
    ],
)
def test_dgp_rd_rejects_invalid_violation_arguments(kwargs):
    with pytest.raises(ValueError):
        sp.dgp_rd(n=50, seed=0, **kwargs)


# ---------------------------------------------------------------------------
# dgp_synth
# ---------------------------------------------------------------------------

SYNTH_KW = dict(n_units=10, n_periods=24, treated_unit=2, treatment_time=16, seed=12)


def test_dgp_synth_defaults_reproduce_the_frame():
    base = sp.dgp_synth(**SYNTH_KW)
    same = sp.dgp_synth(**SYNTH_KW, anticipation=0, spillover=0.0, level_shift=0.0)
    pd.testing.assert_frame_equal(base, same)
    assert "violations" not in base.attrs


def test_dgp_synth_switches_are_the_documented_shifts():
    base = sp.dgp_synth(**SYNTH_KW, effect=0.7)
    bad = sp.dgp_synth(
        **SYNTH_KW, effect=0.7, anticipation=3, spillover=0.25, level_shift=-2.0
    )
    tr = (base["unit"] == 2).to_numpy()
    t = base["time"].to_numpy()
    expected = 0.7 * (tr & (t >= 13) & (t < 16)) + 0.25 * (~tr & (t >= 16)) - 2.0 * tr
    np.testing.assert_allclose(
        (bad["y"] - base["y"]).to_numpy(), expected, rtol=0, atol=ATOL
    )
    pd.testing.assert_frame_equal(
        base[["unit", "time", "treated"]], bad[["unit", "time", "treated"]]
    )
    assert bad.attrs["violations"] == {
        "anticipation": 3,
        "spillover": 0.25,
        "level_shift": -2.0,
    }


def test_spillover_moves_the_synthetic_control_gap_by_minus_its_size():
    # Pre-period data are unchanged, so the fitted weights are the same and
    # sum to one: every post-period gap falls by exactly the spillover.
    kw = dict(effect=1.0, seed=3)

    def fit(df):
        return sp.synth(
            df,
            outcome="y",
            unit="unit",
            time="time",
            treated_unit=0,
            treatment_time=20,
            placebo=False,
        )

    r0 = fit(sp.dgp_synth(**kw))
    r1 = fit(sp.dgp_synth(**kw, spillover=0.4))
    assert r1.estimate - r0.estimate == pytest.approx(-0.4, abs=1e-9)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"anticipation": -1},
        {"anticipation": 2.5},
        {"anticipation": True},
        {"spillover": float("nan")},
        {"level_shift": float("inf")},
    ],
)
def test_dgp_synth_rejects_invalid_violation_arguments(kwargs):
    with pytest.raises(ValueError):
        sp.dgp_synth(n_units=5, n_periods=10, treatment_time=6, seed=0, **kwargs)


# ---------------------------------------------------------------------------
# dgp_observational
# ---------------------------------------------------------------------------


def test_dgp_observational_default_reproduces_the_frame():
    base = sp.dgp_observational(n=400, seed=13)
    same = sp.dgp_observational(n=400, seed=13, overlap_violation=None)
    pd.testing.assert_frame_equal(base, same)
    assert "violations" not in base.attrs


def test_overlap_violation_treats_every_unit_above_the_threshold():
    base = sp.dgp_observational(n=1000, effect=0.8, seed=14)
    bad = sp.dgp_observational(n=1000, effect=0.8, seed=14, overlap_violation=0.5)
    forced = (base["x1"] > 0.5).to_numpy()
    switched = forced & (base["treatment"] == 0).to_numpy()
    assert switched.sum() > 20
    assert (bad.loc[forced, "treatment"] == 1.0).all()
    assert (bad.loc[forced, "propensity_score"] == 1.0).all()
    # only the switched controls gain the effect; nobody else changes
    np.testing.assert_allclose(
        (bad["y"] - base["y"]).to_numpy(), 0.8 * switched, rtol=0, atol=ATOL
    )
    pd.testing.assert_frame_equal(base[~forced], bad[~forced])
    assert bad.attrs["violations"] == {"overlap_violation": 0.5}
    assert bad.attrs["true_effect"] == 0.8


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True])
def test_dgp_observational_rejects_invalid_overlap_violation(value):
    with pytest.raises(ValueError):
        sp.dgp_observational(n=50, seed=0, overlap_violation=value)


def test_hidden_confounding_adds_the_unexplained_part_of_selection():
    base = sp.dgp_observational(n=600, seed=15)
    bad = sp.dgp_observational(n=600, seed=15, hidden_confounding=0.7)
    u = (base["treatment"] - base["propensity_score"]).to_numpy()
    np.testing.assert_allclose(
        (bad["y"] - base["y"]).to_numpy(), 0.7 * u, rtol=0, atol=ATOL
    )
    pd.testing.assert_frame_equal(base.drop(columns="y"), bad.drop(columns="y"))
    assert bad.attrs["violations"] == {"hidden_confounding": 0.7}
    zero = sp.dgp_observational(n=600, seed=15, hidden_confounding=0.0)
    pd.testing.assert_frame_equal(base, zero, check_like=True)


def test_hidden_confounding_biases_adjusted_estimates_by_its_size():
    """E[U | D=1, X] - E[U | D=0, X] = 1, so the IPW (true score) shift is c.

    Per frame the Horvitz-Thompson ATE moves by
    c * mean(D (1-e)/e + (1-D) e/(1-e)), whose expectation is exactly c.
    Averaged over 40 frames of 4000 the ratio is 1 within 0.02 (its
    standard error here is about 0.004).
    """
    ratios = []
    for seed in range(40):
        df = sp.dgp_observational(n=4000, seed=seed)
        d = df["treatment"].to_numpy()
        e = df["propensity_score"].to_numpy()
        bad = sp.dgp_observational(n=4000, seed=seed, hidden_confounding=0.4)

        def ht(y):
            return np.mean(d * y / e - (1 - d) * y / (1 - e))

        ratios.append((ht(bad["y"].to_numpy()) - ht(df["y"].to_numpy())) / 0.4)
    assert np.mean(ratios) == pytest.approx(1.0, abs=0.02)


def test_hidden_confounding_uses_the_drawn_treatment_under_forced_overlap():
    base = sp.dgp_observational(n=500, seed=16)
    both = sp.dgp_observational(
        n=500, seed=16, overlap_violation=0.5, hidden_confounding=0.3
    )
    only_overlap = sp.dgp_observational(n=500, seed=16, overlap_violation=0.5)
    u = (base["treatment"] - base["propensity_score"]).to_numpy()
    np.testing.assert_allclose(
        (both["y"] - only_overlap["y"]).to_numpy(), 0.3 * u, rtol=0, atol=ATOL
    )
    assert both.attrs["violations"] == {
        "overlap_violation": 0.5,
        "hidden_confounding": 0.3,
    }


@pytest.mark.parametrize("value", [float("nan"), float("-inf"), False])
def test_dgp_observational_rejects_invalid_hidden_confounding(value):
    with pytest.raises(ValueError):
        sp.dgp_observational(n=50, seed=0, hidden_confounding=value)
