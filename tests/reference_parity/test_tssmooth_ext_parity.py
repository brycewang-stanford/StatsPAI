"""``sp.tssmooth`` against Stata 18: compound smoothers and Holt-Winters starts.

Fixtures written by ``_fixtures/_generate_tssmooth_ext.do``. The series are
multiples of 1/1024, so running medians, means of two medians and the
end-point extrapolation are exact in double precision in both programs and
the smoothed series are compared for equality up to the binary fractions that
hanning and cumulation add (``atol=1e-12``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
NL = pd.read_csv(FIX / "tssmooth_nl_stata.csv")
SMOOTHERS = [c[2:] for c in NL.columns if c.startswith("a_")]
SHW = pd.read_csv(FIX / "tssmooth_shw_stata.csv")
RUNS = pd.read_csv(FIX / "tssmooth_shw_stata.txt", sep="|", keep_default_na=False)
OPTIONS = {
    "s0(101 1.4)": {"s0": (101, 1.4)},
    "sn0_0(sm)": {"seasonal0": [1.1, 1.0, 0.9, 1.02]},
    "sn0_0(sa)": {"seasonal0": [8, 1, -5, 0.5]},
    "altstarts": {"altstarts": True},
    "samp0(3)": {"samp0": 3},
    "normalize": {"normalize": True},
}


@pytest.mark.parametrize("name", SMOOTHERS)
def test_compound_smoothers(name):
    for series in "abc":
        x = NL[series].astype(float)
        got = sp.tssmooth(x, method="nl", smoother=name.replace("_", ","))
        np.testing.assert_allclose(
            got.smoothed.to_numpy(),
            NL[f"{series}_{name}"].to_numpy(float),
            rtol=0,
            atol=1e-12,
        )


def test_splitting_next_to_the_ends():
    d = pd.read_csv(FIX / "tssmooth_split_stata.csv").astype(float)
    for k in range(1, 121):
        got = sp.tssmooth(d[f"x{k}"], method="nl", smoother="3rsr").smoothed
        np.testing.assert_array_equal(got.to_numpy(), d[f"x{k}_3rsr"].to_numpy())


def _shw(run: int, **extra):
    row = RUNS.iloc[run]
    kw = {}
    for key, value in OPTIONS.items():
        if key in row["options"]:
            kw.update(value)
    kw.update(extra)
    return row, sp.tssmooth(
        SHW["y"].iloc[:40].astype(float),
        method="shwinters",
        period=4,
        alpha=0.3,
        beta=0.2,
        gamma=0.4,
        forecast=6,
        seasonal=row["model"] or "multiplicative",
        **kw,
    )


@pytest.mark.parametrize("run", range(len(RUNS)))
def test_seasonal_holt_winters_starting_values(run):
    row, res = _shw(run)
    additive_normalize = row["model"] == "additive" and row["options"] == "normalize"
    seasonal = SHW[f"v{run + 1}"].dropna().to_numpy()
    np.testing.assert_allclose(res.final["seasonal"], seasonal, rtol=0, atol=1e-12)
    assert res.final["slope"] == pytest.approx(row["slope"], rel=1e-12)
    if additive_normalize:
        # Stata shifts the level one observation late (see the docstring);
        # this function's forecasts equal those of Stata's run without the option
        reference = SHW["f9"].to_numpy()
    else:
        reference = SHW[f"f{run + 1}"].to_numpy()
        assert res.final["level"] == pytest.approx(row["level"], rel=1e-12)
        assert res.detail["rss_float"] == pytest.approx(row["rss"], rel=1e-12)
    np.testing.assert_allclose(res.smoothed.to_numpy(), reference, rtol=1e-12)


def test_normalize_leaves_every_forecast_unchanged():
    for run in (0, 8):
        _, plain = _shw(run)
        _, norm = _shw(run, normalize=True)
        pd.testing.assert_series_equal(plain.smoothed, norm.smoothed)
        s = norm.final["seasonal"]
        assert s.mean() == pytest.approx(1.0 if run == 0 else 0.0, abs=1e-14)
        # one step ahead from the reported state
        a, b = norm.final["level"], norm.final["slope"]
        step = (a + b) * s[0] if run == 0 else a + b + s[0]
        assert step == pytest.approx(norm.smoothed.iloc[40], rel=1e-13)
