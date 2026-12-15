"""Bin edges of ``sp.binscatter(ties=)``."""

import matplotlib
import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility
from statspai.plots._binsreg import binsreg_knots, binsreg_series, stata_macro_round

matplotlib.use("Agg")


@pytest.mark.parametrize(
    "value,stored",
    [
        # value -> what Stata 18 gives back from `local m = value`
        (0.10866904384903045, 0.1086690438490305),
        (52802.868888209945, 52802.86888820995),
        (-0.0006180037367977342, -0.0006180037367977),
        (83.4248281594164, 83.42482815941641),
        (3.888978051281945e-09, 3.88897805128e-09),
        (0.0, 0.0),
        (0.25, 0.25),
        (12.0, 12.0),
    ],
)
def test_macro_rounding(value, stored):
    assert stata_macro_round(value) == stored


def test_edges_on_a_small_sample():
    """Edges of 1..10: n j / J = 2.5, 5, 7.5 gives 3, the midpoint 5.5, 8."""
    x = np.arange(1.0, 11.0)
    for ties in ("r", "stata"):
        assert binsreg_knots(x, 4, ties).tolist() == [1.0, 3.0, 5.5, 8.0, 10.0]


def test_r_rounding_of_whole_positions():
    """700 * (6 * (1/40)) is 105 plus a rounding error: R takes x_(106)."""
    x = np.arange(1.0, 701.0)
    assert binsreg_knots(x, 40)[6] == 106.0
    assert binsreg_knots(x, 40, "stata")[6] == 105.5


def test_intervals_do_not_depend_on_the_unit_of_x():
    """Rescaling x rescales nothing in y.

    Until 1.53 a regressor of order 1e-5 was dropped from the variance by the
    rank cutoff of the pseudo-inverse, and the intervals were wrong.
    """
    rng = np.random.default_rng(4)
    x = rng.exponential(size=400)
    y = np.sin(x) + rng.normal(size=400)
    cols = ["y_mean", "ci_lower", "ci_upper"]
    one, small = (
        binsreg_series(s * x, y, None, 12, True, False, 0.95, 10, 5, 0)["dots"][cols]
        for s in (1.0, 2.0**-17)
    )
    np.testing.assert_allclose(small, one, rtol=1e-6, atol=1e-7)


def test_classic_unit_weights_give_the_same_bins():
    """``ties='stata'`` is the weighted rule with equal weights."""
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(8)
    df = pd.DataFrame({"x": rng.normal(size=333), "y": rng.normal(size=333), "w": 2.0})
    f1, _, plain = sp.binscatter(df, "y", "x", n_bins=20, ties="stata")
    f2, _, weighted = sp.binscatter(df, "y", "x", n_bins=20, weights="w")
    plt.close(f1)
    plt.close(f2)
    assert plain["n"].tolist() == weighted["n"].tolist()
    np.testing.assert_allclose(plain["y_mean"], weighted["y_mean"], rtol=1e-12)


def test_refusals():
    df = pd.DataFrame({"x": np.arange(50.0), "y": np.arange(50.0) % 7})
    with pytest.raises(MethodIncompatibility, match="bins of equal width"):
        sp.binscatter(df, "y", "x", quantiles=False, ties="stata")
    with pytest.raises(MethodIncompatibility, match="ties must be"):
        sp.binscatter(df, "y", "x", method="binsreg", ties="upper")
