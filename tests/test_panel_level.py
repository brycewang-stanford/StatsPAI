"""``sp.panel(alpha=)`` sets the level of the reported intervals.

Until 1.67.0 the ``linearmodels`` paths (fe, re, be, pooled, fd, twoway,
Mundlak and Chamberlain) took ``alpha=`` and reported 95% intervals. The
reference limits are Stata 18's ``r(table)`` at ``level(90)``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp


@pytest.fixture(scope="module")
def firms() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {
            "i": np.repeat(np.arange(12), 5),
            "t": np.tile(np.arange(5), 12),
            "x": np.round(rng.normal(size=60), 2),
        }
    )
    noise = rng.normal(size=60) + np.repeat(rng.normal(size=12), 5)
    df["y"] = np.round(df.x + noise, 2)
    return df


def _limits(fit) -> np.ndarray:
    return np.asarray(fit.conf_int(), dtype=float)[-1]


@pytest.mark.parametrize(
    "options, stata",
    [
        # xtset i t
        # xtreg y x, fe level(90)
        ({"method": "fe"}, (0.6682971595784601, 1.139170912982033)),
        # xtreg y x, re level(90)
        ({"method": "re"}, (0.6719293022170478, 1.126129707738122)),
        # xtreg y x, be level(90)
        ({"method": "be"}, (-1.384777882691814, 2.604134821459943)),
        # xtreg y x, fe vce(cluster i) level(90)
        (
            {"method": "fe", "cluster": "i"},
            (0.5804194912841706, 1.227048581276323),
        ),
        # regress y x, level(90)
        ({"method": "pooled"}, (0.5031187766502447, 1.215213500807999)),
        # regress d.y d.x, nocons level(90)
        ({"method": "fd"}, (0.5900532956032207, 1.071937446958703)),
    ],
)
def test_90_percent_limits_match_stata(firms, options, stata):
    fit = sp.panel(firms, "y ~ x", entity="i", time="t", alpha=0.1, **options)
    np.testing.assert_allclose(_limits(fit), stata, rtol=1e-12)


@pytest.mark.parametrize("method", ["twoway", "mundlak", "chamberlain", "mle"])
def test_limits_are_the_estimate_and_its_quantile(firms, method):
    fits = {
        a: sp.panel(firms, "y ~ x", entity="i", time="t", method=method, alpha=a)
        for a in (0.05, 0.01)
    }
    low, high = _limits(fits[0.05])
    centre, half = (low + high) / 2, (high - low) / 2
    low99, high99 = _limits(fits[0.01])
    assert (low99 + high99) / 2 == pytest.approx(centre, rel=1e-10)
    # z for the random-effects fits; 60 - 12 - 4 - 1 = 43 for two-way effects
    df = 43 if method == "twoway" else np.inf
    ratio = stats.t.ppf(0.995, df) / stats.t.ppf(0.975, df)
    assert (high99 - low99) / 2 / half == pytest.approx(ratio, rel=1e-10)


@pytest.mark.parametrize("level", ["5", "abc", "100"])
def test_a_level_stata_refuses_is_not_a_translation(level):
    # regress y x, level(5): "level() must be between 10 and 99.99 inclusive"
    out = sp.from_stata(f"regress y x, level({level})")
    assert out["complete"] is False
    assert out["untranslated_options"] == ["level"]


def test_summarize_reports_the_options_it_does_not_read():
    out = sp.from_stata("summarize y, foobar(3)")
    assert out["complete"] is False
    assert out["untranslated_options"] == ["foobar"]
    assert sp.from_stata("summarize y, d")["complete"] is True


def test_sp_stata_xtreg_level(firms):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = firms.copy()
        fit = sp.stata("xtset i t\nxtreg y x, re level(90)", data=df)
    np.testing.assert_allclose(
        _limits(fit), (0.6719293022170478, 1.126129707738122), rtol=1e-12
    )
