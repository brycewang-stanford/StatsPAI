"""Periods are ranked in ``sp.did_multiplegt_dyn``; an uneven calendar warns."""

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp


def _panel() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for g in range(60):
        start = {0: 99, 1: 4, 2: 6}[g % 3]
        level = rng.normal()
        for t in range(1, 10):
            d = int(t >= start)
            # The effect of k periods of exposure is exactly k.
            effect = max(t - start + 1, 0)
            rows.append((g, t, d, level + 0.3 * t + effect))
    return pd.DataFrame(rows, columns=["g", "t", "d", "y"])


def _effects(data, dynamic):
    r = sp.did_multiplegt_dyn(
        data, "y", group="g", time="t", treatment="d", dynamic=dynamic
    )
    d = r.detail
    return d.loc[d["horizon"] >= 0, "delta_l"].to_numpy()


def test_missing_year_warns_and_shifts_horizons():
    df = _panel()
    dropped = df[df["t"] != 7]
    with pytest.warns(UserWarning, match="gap: 6 to 8"):
        ranked = _effects(dropped, 3)
    # Observed years 1-6, 8, 9. Cohort 4 has had 1, 2, 3, 5, 6 periods of
    # exposure at its successive ranks and cohort 6 has had 1, 3, 4, so the
    # cohort means are 1, (2 + 3) / 2, (3 + 4) / 2 and 5.
    np.testing.assert_allclose(ranked, [1.0, 2.5, 3.5, 5.0], atol=1e-10)


def test_keeping_the_year_with_missing_outcome_counts_calendar_time():
    df = _panel()
    df.loc[df["t"] == 7, "y"] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        effects = _effects(df, 3)
    np.testing.assert_allclose(effects, [1.0, 2.0, 3.0, 4.0], atol=1e-10)


def test_evenly_spaced_calendar_is_silent():
    df = _panel()
    df["t"] = 1980 + 4 * df["t"]
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        effects = _effects(df, 3)
    np.testing.assert_allclose(effects, [1.0, 2.0, 3.0, 4.0], atol=1e-10)
