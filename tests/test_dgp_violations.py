"""Assumption-violation switches of ``sp.dgp_did`` and ``sp.dgp_iv``.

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
