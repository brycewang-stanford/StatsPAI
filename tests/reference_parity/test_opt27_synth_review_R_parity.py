"""Two quantities of ``sp.synth`` / ``sp.geolift`` that had no comparison.

* ``method="discos"`` on one observation per unit and period, the only input
  ``sp.geolift`` can give it. It is not the estimator of R ``DiSCos`` (the call
  warns), so the reference is composed: ``quantile`` and ``quadprog``.
* ``method="bsts"`` when the treated unit has no outcome in a pre-treatment
  period: ``KFAS`` with a missing observation. The gap used to be filled with
  the value of the period before.

Fixture: ``_fixtures/_generate_opt27_synth_review.R``.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

HERE = Path(__file__).parent
R = json.loads(
    (HERE / "_fixtures/opt27_synth_review_R.json").read_text(encoding="utf-8")
)
W = dict(
    outcome="cigsale",
    unit="state",
    time="year",
    treated_unit="California",
    treatment_time=1989,
)


def _panel(donors):
    path = HERE.parents[1] / "src/statspai/datasets/data/california_prop99.csv"
    d = pd.read_csv(path)
    d = d[d.state.isin([*donors, "California"])]
    return d.assign(year=d.year.round().astype(int))


@pytest.mark.parametrize("method", ["discos", "distributional"])
def test_discos_of_a_panel_without_individuals(method):
    d, want = _panel(R["donors"]), R["discos"]
    with pytest.warns(UserWarning, match="not the DiSCo estimator"):
        fit = sp.synth(d, method=method, placebo=False, **W)
    with pytest.warns(UserWarning, match="not the DiSCo estimator"):
        lift = sp.geolift(
            d,
            outcome="cigsale",
            geo="state",
            time="year",
            treated_geos=["California"],
            treatment_time=1989,
            method=method,
        )
    for f in (fit, lift):
        np.testing.assert_allclose(f.estimate, want["att"], rtol=1e-9)
        effect = f.model_info["quantile_effects"]["effect"]
        np.testing.assert_allclose(effect, want["effect"], rtol=1e-8, atol=1e-8)
    w = fit.model_info["weights"]
    np.testing.assert_allclose(
        [w[k] for k in want["w"]], list(want["w"].values()), atol=1e-9
    )


def test_bsts_skips_a_period_without_the_treated_outcome():
    want = R["bsts_gap"]
    d = _panel(want["donors"])
    d = d[~((d.state == "California") & (d.year == want["period"]))]
    fit = sp.synth(d, method="bsts", n_simulations=20000, seed=1, **W)
    m = fit.model_info
    # The observation noise belongs at zero in both programs.
    assert want["sd"][0] < 1e-4 and m["sigma_obs"] / want["unit"] < 1e-4
    got = [m["sigma_level"] / want["unit"], m["sigma_beta"]]
    np.testing.assert_allclose(got, want["sd"][1:], rtol=1e-6)
    np.testing.assert_allclose(
        [m["regression_coefficients"][k] for k in want["donors"]],
        want["beta"],
        rtol=1e-6,
    )
    # The effect is the mean of 20,000 draws: five of its standard errors.
    assert abs(fit.estimate - want["att"]) < 5 * fit.se / np.sqrt(20000)
