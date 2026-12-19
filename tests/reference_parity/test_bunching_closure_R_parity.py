"""``sp.bunching`` and ``sp.notch`` against R ``bunching::bunchit``.

Reference: ``_fixtures/bunching_closure_R.json``, written by
``_fixtures/_generate_bunching_closure_R.R`` (R 4.5.2, bunching 0.8.6, used
as a black box) from the committed ``bunching_closure.csv``: 12,000 earnings
draws with excess mass just below 10,000 and a hole above it.

What agrees, and how the two are lined up
-----------------------------------------
With ``binv = "max"`` bunchit's bins are StatsPAI's (edges at the threshold
plus multiples of the bin width), and with ``correct = FALSE`` it applies no
integration-constraint shift. Then the binned counts, the counterfactual in
every bin and the excess mass B agree to the nine decimals bunchit returns
(observed 3e-10 absolute on B of about 650, 3e-12 on the counterfactual).

What differs by definition (stated, not papered over)
----------------------------------------------------
* The normalised excess mass. bunchit divides B by the mean counterfactual
  height over the excluded bins; ``sp.bunching`` divides by the counterfactual
  evaluated at the threshold itself. The test recomputes bunchit's ratio from
  StatsPAI's own output and matches it; StatsPAI's headline is 3% larger here.
* Standard errors. bunchit resamples residuals of the binned regression,
  StatsPAI resamples observations. Not compared.
* Elasticities, and for notches the marginal buncher: different formulas.
  Not compared.

Tolerances are absolute, set by bunchit's rounding to nine decimals: 5e-9 on
B and the counterfactual, 5e-9 on the ratio.
"""

from __future__ import annotations

import json
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FX = pathlib.Path(__file__).parent / "_fixtures"
R = json.loads((FX / "bunching_closure_R.json").read_text(encoding="utf-8"))
DF = pd.read_csv(FX / "bunching_closure.csv", float_precision="round_trip")
ZSTAR, WIDTH = 10000.0, 200.0
ATOL = 5e-9


@pytest.mark.parametrize("key", sorted(R["kink"]))
def test_bunching_excess_mass_and_counterfactual(key):
    ref = R["kink"][key]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sp.bunching(
            DF,
            running_var="earn",
            threshold=ZSTAR,
            bin_width=WIDTH,
            n_bins=ref["n_bins"],
            poly_order=ref["poly"],
            bunch_region=tuple(ref["region"]),
            n_bootstrap=5,
        )
    det = res.detail
    # bunchit labels a bin by its upper edge.
    np.testing.assert_allclose(det["bin_center"] + WIDTH / 2, ref["bin_upper"])
    np.testing.assert_array_equal(det["observed"], ref["freq"])
    np.testing.assert_allclose(det["counterfactual"], ref["cf"], rtol=0, atol=ATOL)
    raw = res.model_info["excess_mass_raw"]
    assert raw == pytest.approx(ref["B"], abs=ATOL)
    # bunchit's normalisation, applied to StatsPAI's numbers.
    height = det.loc[det["in_bunching_region"], "counterfactual"].mean()
    assert raw / height == pytest.approx(ref["b"], abs=ATOL)
    # StatsPAI's own: the counterfactual at the threshold.
    at_threshold = res.model_info["counterfactual_at_threshold"]
    assert res.estimate == pytest.approx(raw / at_threshold, rel=1e-12)


@pytest.mark.parametrize("key", sorted(R["notch"]))
def test_notch_excess_mass_and_counterfactual(key):
    """bunchit(notch = TRUE, force_notch = TRUE) on the same excluded range.

    The excess mass is the sum of observed minus counterfactual over the
    excluded bins at or below the notch. (Until 2026-12 ``sp.notch`` summed
    over every bin below the notch, which added the fitting residuals of the
    bins the polynomial was estimated on: 631.9 instead of 628.0 in the first
    cell.)
    """
    ref = R["notch"][key]
    lo, hi = R["window"]
    inside = DF[(DF["earn"] > lo) & (DF["earn"] <= hi)]
    assert len(inside) == R["n_window"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sp.notch(
            inside,
            x="earn",
            notch_point=ZSTAR,
            bin_width=WIDTH,
            poly_order=ref["poly"],
            exclude_range=tuple(ref["exclude"]),
            n_boot=5,
            seed=0,
        )
    np.testing.assert_allclose(res.bin_centers + WIDTH / 2, ref["bin_upper"])
    np.testing.assert_array_equal(res.observed, ref["freq"])
    np.testing.assert_allclose(res.counterfactual, ref["cf"], rtol=0, atol=ATOL)
    assert res.excess_bunching == pytest.approx(ref["B"], abs=ATOL)


def test_notch_warns_when_marginal_buncher_is_not_identified():
    """Here the hole above the notch is smaller than the excess mass below.

    The search for the marginal buncher then runs to the last bin of the
    data; the function says so instead of returning that bin silently.
    """
    lo, hi = R["window"]
    inside = DF[(DF["earn"] > lo) & (DF["earn"] <= hi)]
    with pytest.warns(sp.AssumptionWarning, match="marginal buncher"):
        res = sp.notch(
            inside,
            x="earn",
            notch_point=ZSTAR,
            bin_width=WIDTH,
            poly_order=5,
            exclude_range=tuple(R["notch"]["p5"]["exclude"]),
            n_boot=5,
            seed=0,
        )
    assert res.missing_mass < res.excess_bunching
    assert res.marginal_buncher == pytest.approx(res.bin_centers[-1])


def test_general_bunching_excess_mass_numerator():
    """Evidence for ``sp.general_bunching``, not a parity grade.

    Its elasticity is B w / (mean outside count * bandwidth^2), B the excess
    mass in the two bins that touch the cutoff under a polynomial of order 2
    ("naive") or ``polynomial_order``. No R or Stata command reports that
    ratio; bunchit reports B and the counts, so the ratio is rebuilt from
    them. Tolerance 1e-9 relative: bunchit rounds B to nine decimals.
    """
    bandwidth = 5000.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sp.general_bunching(
            DF,
            running="earn",
            cutoff=ZSTAR,
            bandwidth=bandwidth,
            bin_width=WIDTH,
            polynomial_order=4,
            n_boot=5,
        )
    for key, got in (
        ("order2", res.naive_elasticity),
        ("order4", res.bias_corrected_elasticity),
    ):
        ref = R["general"][key]
        upper = np.array(ref["bin_upper"])
        outside = ~((upper > ref["region"][0]) & (upper <= ref["region"][1]))
        mean_outside = np.array(ref["freq"], dtype=float)[outside].mean()
        expected = ref["B"] * WIDTH / (mean_outside * bandwidth**2)
        assert got == pytest.approx(expected, rel=1e-9)
