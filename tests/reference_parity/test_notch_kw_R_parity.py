"""``sp.notch`` against R ``bunching::bunchit``, with the search for z_U.

Reference: ``_fixtures/notch_kw_R.json`` (``_generate_notch_kw_R.R``, R
4.5.2, bunching 0.8.6 run as a black box) on ``_fixtures/notch_kw.csv``
(``_generate_notch_kw_data.py``): 30,000 earnings with a notch at 10,000, a
marginal buncher at 10,750 and a quarter of people who cannot respond.

Compared in six configurations (polynomial 3 to 5, bin widths 40, 50 and
100, three tax schedules, one fixed upper end): bin counts, counterfactual in
every bin, excess mass, normalised excess mass, the estimated upper end of
the excluded region, the end of the dominated range, the share of people left
in it, the marginal buncher and the reduced-form elasticity. bunchit rounds
to nine decimals, which sets the tolerances: 5e-9 absolute, and 1e-9 relative
on the marginal buncher, which is built from rounded numbers.

Conventions
-----------
* bunchit's elasticity uses the response without the friction correction. It
  is ``model_info['elasticity_observed']`` here; the headline ``elasticity``
  uses the marginal buncher, as Kleven and Waseem do.
* The search stops at the last bin before the missing mass passes the excess
  mass (on both sides).
* The parametric elasticity has no usable reference: with ``e_parametric =
  TRUE`` bunchit 0.8.6 returns the lower bound of its search on these data
  for every tax schedule tried. It is tested against the model itself.
* Standard errors: bunchit resamples residuals, StatsPAI observations. Not
  compared.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq, minimize_scalar

import statspai as sp
from statspai.bunching.notch import _parametric_elasticity

FX = pathlib.Path(__file__).parent / "_fixtures"
R = json.loads((FX / "notch_kw_R.json").read_text(encoding="utf-8"))
CASES = sorted(k for k in R if k != "_meta")
ATOL = 5e-9
ZSTAR = 10000.0


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FX / "notch_kw.csv")


def _fit(data, ref, **kw):
    forced = ref["forced"]
    upper = None if forced in (None, "NA") else ZSTAR + forced * ref["w"]
    return sp.notch(
        data,
        x="z",
        notch_point=ZSTAR,
        notch_size=ref["t1"] - ref["t0"],
        t0=ref["t0"],
        bin_width=ref["w"],
        poly_order=ref["poly"],
        exclude_range=(ZSTAR - (ref["excl_l"] + 1) * ref["w"], upper),
        **{"n_boot": 5, **kw},
    )


@pytest.mark.parametrize("case", CASES)
def test_notch_matches_bunchit(data, case):
    ref = R[case]
    res = _fit(data, ref)
    info = res.causal_result.model_info
    np.testing.assert_allclose(res.bin_centers + ref["w"] / 2, ref["bin_upper"])
    np.testing.assert_array_equal(res.observed, ref["freq"])
    np.testing.assert_allclose(res.counterfactual, ref["cf"], rtol=0, atol=ATOL)
    assert res.excess_bunching == pytest.approx(ref["B"], abs=ATOL)
    assert info["excess_bunching_normalized"] == pytest.approx(ref["b"], abs=ATOL)
    upper = info["exclude_range"][1]
    assert (upper - ZSTAR) / ref["w"] == pytest.approx(ref["zU_bin"])
    # bunchit reports the end of the dominated range rounded up
    assert np.ceil(info["dominated_region_end"]) == ref["zD"]
    assert res.friction_share == pytest.approx(ref["alpha"], abs=ATOL)
    assert res.marginal_buncher == pytest.approx(ref["marginal_buncher"], rel=1e-9)
    assert info["elasticity_observed"] == pytest.approx(ref["e"], abs=ATOL)


def test_recovers_the_planted_response(data):
    """Known truth: a quarter cannot move, the marginal buncher is at 10,750."""
    res = _fit(data, R["p3"], n_boot=200)
    se = res.causal_result.model_info["se_friction_share"]
    assert abs(res.friction_share - 0.25) < 4 * se
    assert abs(res.marginal_buncher - 10750) < 4 * res.se_marginal_buncher
    assert res.se_marginal_buncher < 30
    assert abs(res.convergence_point - 10750) <= R["p3"]["w"]
    move = (res.marginal_buncher - ZSTAR) / ZSTAR
    expected = move**2 / (2 + move) / (0.04 / 0.9)
    assert res.elasticity == pytest.approx(expected, rel=1e-12)


def test_people_exactly_at_the_notch_are_bunchers():
    """A mass at the threshold pays the low rate. Bins closed on the left
    (the old ones) put it into the hole."""
    x = np.r_[np.linspace(8000, 12000, 8001), np.full(500, ZSTAR)]
    res = sp.notch(
        pd.DataFrame({"z": x}),
        x="z",
        notch_point=ZSTAR,
        bin_width=100,
        poly_order=1,
        exclude_range=(9900, 10100),
        n_boot=2,
    )
    assert res.excess_bunching == pytest.approx(500, abs=1)
    assert abs(res.missing_mass) < 1


@pytest.mark.parametrize("e", [0.05, 0.5, 1.5])
@pytest.mark.parametrize("t0, dt", [(0.1, 0.04), (0.0, 0.005)])
def test_parametric_elasticity_inverts_the_model(e, t0, dt):
    """Find the person who is indifferent between the notch and the best point
    above it by maximising utility directly, then recover the elasticity from
    how far that person moves."""

    def utility(z, n, t):
        return (1 - t) * z - n / (1 + 1 / e) * (z / n) ** (1 + 1 / e)

    def gain(z0):
        n = z0 / (1 - t0) ** e
        best = minimize_scalar(
            lambda z: -utility(z, n, t0 + dt),
            bounds=(1e-6, 2 * z0),
            method="bounded",
            options={"xatol": 1e-12},
        )
        return utility(1.0, n, t0) + best.fun

    z0 = brentq(gain, 1 + 1e-4, 5, xtol=1e-12)
    assert _parametric_elasticity(z0 - 1, dt, t0) == pytest.approx(e, rel=1e-8)


def test_parametric_option_and_zero_inside_the_dominated_range(data):
    ref = R["p3"]
    res = _fit(data, ref, elasticity_method="parametric")
    move = (res.marginal_buncher - ZSTAR) / ZSTAR
    assert res.elasticity == pytest.approx(
        _parametric_elasticity(move, 0.04, 0.10), rel=1e-12
    )
    reduced = _fit(data, ref)
    # Kleven and Waseem, Section II.D: the reduced form overstates it
    assert 0 < res.elasticity < reduced.elasticity
    end = 0.04 / 0.86  # length of the dominated range over the notch point
    assert _parametric_elasticity(0.99 * end, 0.04, 0.10) == 0.0


def test_guards(data):
    kw = dict(x="z", notch_point=ZSTAR, bin_width=50, poly_order=3)
    with pytest.raises(sp.MethodIncompatibility, match="elasticity_method"):
        sp.notch(data, elasticity_method="other", **kw)
    with pytest.raises(sp.MethodIncompatibility, match="tax rates"):
        sp.notch(data, notch_size=0.5, t0=0.6, **kw)
    with pytest.raises(sp.DataInsufficient, match="both sides"):
        sp.notch(data[data["z"] < 9000], **kw)
    with pytest.raises(sp.DataInsufficient, match="too few bins"):
        sp.notch(
            data, **{**kw, "bin_width": 500}, exclude_range=(9000, 11500), n_boot=2
        )
