"""``sp.stl`` with an odd period, and with low-pass and trend windows at or
below the period, against R ``stats::stl`` and ``forecast::mstl``.

Reference: ``_fixtures/_generate_stl_odd_period_R.R``. Both sides run the same
recursion in double precision; 1e-9 leaves room for the order of the sums.

The robust fits are compared on 179 observations. With an even number R's
``stl()`` does not always use the median of the absolute remainders in its
weights (``test_robustness_scale_is_the_median``), and the components differ.
"""

import json
from pathlib import Path

import numpy as np
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

R = json.loads(
    (Path(__file__).parent / "_fixtures" / "stl_odd_period_R.json").read_text(
        encoding="utf-8"
    )
)
Y = np.array(R["y"])
CALLS = {
    "p3": (3, {}),
    "p5": (5, {}),
    "p7": (7, {}),
    "p15": (15, {}),
    "p7_short": (7, {}),
    "p7_periodic": (7, dict(seasonal="periodic")),
    "p7_robust": (7, dict(robust=True)),
    "p15_periodic_robust": (15, dict(seasonal="periodic", robust=True)),
    "p7_exact": (
        7,
        dict(seasonal=7, seasonal_jump=1, trend_jump=1, low_pass_jump=1),
    ),
    "p7_degrees": (7, dict(seasonal_deg=1, trend_deg=0, low_pass_deg=0)),
    "p7_l5": (7, dict(low_pass=5)),
    "p7_l21": (7, dict(low_pass=21)),
    "p7_t5": (7, dict(trend=5)),
    "p12_l3": (12, dict(low_pass=3)),
    "p12_t7": (12, dict(trend=7)),
}


def _close(got, want):
    np.testing.assert_allclose(np.ravel(got), want, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("key", list(R["one"]))
def test_one_period(key):
    period, options = CALLS[key]
    ref = R["one"][key]
    fit = sp.stl(Y[: len(ref["trend"])], period, **options)
    _close(fit.seasonal, ref["seasonal"])
    _close(fit.trend, ref["trend"])
    assert [fit.settings["trend"], fit.settings["low_pass"]] == ref["windows"][1:]
    assert list(fit.settings["jumps"]) == ref["jumps"]


@pytest.mark.parametrize(
    "key, periods, options",
    [("p7", 7, {}), ("p7_15", [7, 15], {}), ("p7_30", [7, 30], {"iterate": 3})],
)
def test_several_periods(key, periods, options):
    ref = R["mstl"][key]
    fit = sp.stl(Y, periods, **options)
    _close(fit.trend, ref["trend"])
    for period, want in zip(np.atleast_1d(periods), ref["seasonal"]):
        _close(fit.seasonal_components[period], want)


def test_the_window_used_before_is_still_available():
    old = sp.stl(Y, 7, low_pass=9)
    assert old.settings["low_pass"] == 9
    assert np.abs(old.trend - sp.stl(Y, 7).trend).max() > 1e-6


@pytest.mark.parametrize(
    "bad",
    [
        dict(low_pass=8),
        dict(low_pass=1),
        dict(low_pass=7.5),
        dict(trend_deg=2),
        dict(seasonal_jump=0),
        dict(inner_iter=0),
        dict(outer_iter=-1),
    ],
)
def test_values_without_a_meaning_are_refused(bad):
    with pytest.raises(MethodIncompatibility):
        sp.stl(Y, 7, **bad)


def test_robust_weights_need_a_remainder():
    """Two cycles and a line per season fit exactly: nothing to weight by."""
    with pytest.warns(UserWarning, match="zero up to rounding"):
        fit = sp.stl(Y[:24], 12, seasonal_deg=1, robust=True)
    assert np.abs(fit.remainder).max() < 1e-10 and fit.settings["outer_iter"] == 0


def test_robustness_scale_is_the_median():
    """Cleveland et al. (1990): the weights are bisquare in |remainder| over six
    times its median. R 4.5.2 holds to it for 179 observations, not for 180."""
    from statspai.timeseries._stl_core import _bisquare

    assert R["scale"]["n179"] == pytest.approx(1, abs=1e-9)
    assert abs(R["scale"]["n180"] - 1) > 0.01
    for n in (179, 180):
        fit = sp.stl(Y[:n], 12)
        r = np.abs(fit.remainder)
        w = _bisquare(Y[:n], fit.trend + fit.seasonal)
        i = (w > 0.05) & (w < 0.95)
        scale = r[i] / np.sqrt(1 - np.sqrt(w[i]))
        np.testing.assert_allclose(scale, 6 * np.median(r), rtol=1e-9)
