"""Window and design options of the bunching estimators, written out."""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility, StatsPAIWarning

STAR, WIDTH, BINS = 10000.0, 200.0, 25


@pytest.fixture(scope="module")
def earnings():
    rng = np.random.default_rng(4)
    base = 14000 * rng.beta(4, 3, 6000) + 2000
    return pd.DataFrame({"z": np.concatenate([base, rng.normal(9950, 150, 500)])})


def _counts(d):
    edges = STAR + WIDTH * np.arange(-BINS, BINS + 1)
    return np.histogram(d.z, bins=edges)[0].astype(float), (edges[1:] + edges[:-1]) / 2


def _call(d, **options):
    options.setdefault("poly_order", 5)
    return sp.bunching(
        d, "z", STAR, bin_width=WIDTH, n_bins=BINS, n_bootstrap=3, **options
    )


@pytest.mark.parametrize("poly", [3, 5])
@pytest.mark.parametrize("exclude", [None, (9400, 10600), (9000, 10400)])
def test_exclude_region_is_left_out_of_the_fit(earnings, exclude, poly):
    """A dummy for every excluded bin; the option used to be ignored."""
    region = (9600, 10400)
    counts, mid = _counts(earnings)
    lo, hi = exclude or region
    out = (mid > lo) & (mid < hi)
    x = (mid - STAR) / WIDTH / BINS
    power = np.vander(x, poly + 1)
    design = np.hstack([power, np.eye(len(mid))[:, out]])
    beta = np.linalg.lstsq(design, counts, rcond=None)[0][: poly + 1]
    fitted = power @ beta
    inside = (mid > region[0]) & (mid < region[1])
    excess = (counts - fitted)[inside].sum()

    fit = _call(earnings, bunch_region=region, exclude_region=exclude, poly_order=poly)
    np.testing.assert_allclose(fit.detail["counterfactual"], fitted, rtol=1e-8)
    np.testing.assert_allclose(fit.model_info["excess_mass_raw"], excess, rtol=1e-8)
    np.testing.assert_allclose(fit.estimate, excess / beta[-1], rtol=1e-8)


def test_exclude_region_must_cover_the_bunching_region(earnings):
    with pytest.raises(MethodIncompatibility, match="does not contain"):
        _call(earnings, bunch_region=(9600, 10400), exclude_region=(9800, 10200))


def test_notch_design_is_the_same_mass_without_an_elasticity(earnings):
    kink = _call(earnings, dt=0.1)
    with pytest.warns(StatsPAIWarning, match="sp.notch"):
        notch = _call(earnings, dt=0.1, design="notch")
    assert (kink.estimate, kink.se) == (notch.estimate, notch.se)
    assert "elasticity" in kink.model_info
    assert "elasticity" not in notch.model_info


@pytest.mark.parametrize("order,width", [(2, 50.0), (3, 50.0), (4, 100.0)])
def test_kink_unified_polynomial_and_bin_width(earnings, order, width):
    h = 1000.0
    fit = sp.kink_unified(
        earnings.assign(y=earnings.z / 1000),
        y="y",
        running="z",
        cutoff=STAR,
        bandwidth=h,
        bin_width=width,
        polynomial_order=order,
    )
    r = earnings.z.to_numpy() - STAR
    edges = np.arange(-h, h + width, width)
    counts = np.histogram(r, bins=edges)[0].astype(float)
    mid = (edges[1:] + edges[:-1]) / 2
    out = np.abs(mid) < width * (1 - 1e-9)
    power = np.vander(mid / h, order + 1)
    beta = np.linalg.lstsq(power[~out], counts[~out], rcond=None)[0]
    # excess mass over the height of the density per unit of the bandwidth^2
    height = counts[~out].mean() / width
    np.testing.assert_allclose(
        fit.bunching_elasticity,
        (counts - power @ beta)[out].sum() / (height * h**2),
        rtol=1e-8,
    )
