"""The rest of Stata's ``rddensity`` output: the conventional statistic and
the binomial tests.

``rddensity x, all`` on ``sp.datasets.lee_2008_senate()`` (Stata 18,
``rddensity`` with its defaults: unrestricted model, ``comb`` bandwidths,
triangular kernel, jackknife variance)::

            Method |      T          P>|T|
      Conventional |   -1.6506      0.0988
            Robust |   -0.8753      0.3814

followed by a table of exact binomial tests in ten symmetric windows.
``sp.rddensity`` returned the robust statistic only. The robust one is the
test; the conventional one is not bias corrected and is reported because
Stata prints it.
"""

import numpy as np
import pytest

import statspai as sp

RTOL = 1e-9

# e(f_pl) e(f_pr) e(se_pl) e(se_pr) e(se_p) e(T_p) e(pv_p)
CONVENTIONAL = {
    "density_left": 0.022189160419733,
    "density_right": 0.0180376324316414,
    "se_left": 0.0020165555127367,
    "se_right": 0.001503192714492,
    "se": 0.0025151708635498,
    "statistic": -1.650594815746339,
    "pvalue": 0.09882133818025,
}
# e(se_ql) e(se_qr) e(T_q) e(pv_q)
ROBUST = (
    0.0032884781492836,
    0.0023705365869852,
    -0.8752729886032767,
    0.3814253876174171,
)

# half-width (3 decimals), < c, >= c, p-value (4 decimals), as printed by
# Stata rddensity 3.0 (2026-05-27), `rddensity x, all`; R rddensity 2.6
# `rddensity(x)$bino` gives the same windows (first 1.080003380775450, each
# side's 20th closest distance, the larger on the left) and p-values to
# 1e-15. Stata rddensity before 3.0 used the 20th closest pooled distance
# (0.430, 8 / 12), the rule sp.rddensity followed until 1.48.
BINOMIAL = [
    (1.080, 20, 31, 0.1608),
    (2.160, 51, 55, 0.7709),
    (3.240, 88, 79, 0.5360),
    (4.320, 116, 107, 0.5923),
    (5.400, 140, 131, 0.6271),
    (6.480, 159, 151, 0.6910),
    (7.560, 193, 171, 0.2710),
    (8.640, 225, 191, 0.1056),
    (9.720, 245, 215, 0.1763),
    (10.800, 263, 241, 0.3496),
]


@pytest.fixture(scope="module")
def fit():
    return sp.rddensity(sp.datasets.lee_2008_senate(), "x")


def test_conventional_statistic_matches_stata(fit):
    got = fit.model_info["conventional"]
    for key, ref in CONVENTIONAL.items():
        assert got[key] == pytest.approx(ref, rel=RTOL), key


def test_robust_statistic_is_still_the_test(fit):
    se_l, se_r, t, p = ROBUST
    assert fit.model_info["se_left"] == pytest.approx(se_l, rel=RTOL)
    assert fit.model_info["se_right"] == pytest.approx(se_r, rel=RTOL)
    assert fit.estimate == pytest.approx(t, rel=RTOL)
    assert fit.pvalue == pytest.approx(p, rel=RTOL)
    # without the bias correction the same data look more suspicious
    assert fit.model_info["conventional"]["pvalue"] < fit.pvalue


def test_binomial_table_matches_stata(fit):
    table = fit.model_info["binomial_tests"]
    assert len(table) == len(BINOMIAL)
    for row, (half, n_left, n_right, pvalue) in zip(table.itertuples(), BINOMIAL):
        assert row.half_width == pytest.approx(half, abs=5e-4)
        assert (row.n_left, row.n_right) == (n_left, n_right)
        assert row.pvalue == pytest.approx(pvalue, abs=5e-5)
    # windows are multiples of the first (ten of them stay inside both
    # bandwidths, 19.84 / 27.12), which holds twenty observations on the
    # side where the twentieth is farther away
    first = table["half_width"].iloc[0]
    np.testing.assert_allclose(table["half_width"], first * np.arange(1, 11))
    assert first == pytest.approx(1.080003380775450, rel=1e-12)
    assert min(table.loc[0, ["n_left", "n_right"]]) == 20


def test_cutoff_other_than_zero(fit):
    lee = sp.datasets.lee_2008_senate()
    shifted = sp.rddensity(lee.assign(x=lee["x"] + 7.5), "x", c=7.5)
    assert shifted.model_info["conventional"]["statistic"] == pytest.approx(
        fit.model_info["conventional"]["statistic"], rel=1e-8
    )
    assert shifted.model_info["binomial_tests"]["n_left"].tolist() == (
        fit.model_info["binomial_tests"]["n_left"].tolist()
    )


def test_few_observations_use_every_observation_of_a_side():
    import sys

    module = sys.modules["statspai.diagnostics.rddensity"]
    # R rddensity: XL[min(binoN, Nl)] -- with fewer than 20 observations on
    # a side the first window reaches the farthest one
    x = np.linspace(-1, 1, 15)
    table = module._binomial_tests(x, n_windows=1)
    assert table["half_width"].iloc[0] == pytest.approx(1.0)
    assert (table.loc[0, "n_left"], table.loc[0, "n_right"]) == (7, 8)
    empty = module._binomial_tests(np.array([0.1, 0.2, 0.3]))
    assert len(empty) == 0
    assert list(empty.columns) == ["half_width", "n_left", "n_right", "pvalue"]
