"""``sp.pretrends_power`` and ``sp.pretrends_slope_for_power`` to 1e-6.

``test_pretrends_power_parity.py`` and ``test_pretrends_from_moments_stata.py``
compare with R ``pretrends`` 0.1.0 and Stata ``pretrends`` 0.5.1 as shipped,
to 1e-3. That distance is the references' numerics:

* R integrates the rejection rectangle by randomised quasi Monte Carlo at
  ``abseps = 1e-3``, solves for the slope with ``uniroot``'s default tolerance
  and uses a cutoff of 1.96. With a deterministic integrator and a tight root
  its own functions return our numbers under ``threshold=1.96``.
* Stata uses the exact normal quantile, our default. Its plugin's power moves
  with the seed; its own Mata quadrature gives our power. Its slope is a
  bisection that stops when the power is within about 1e-4 of the target.

Fixtures: ``_generate_pretrends_tight_R.R``,
``_generate_pretrends_tight_Stata.do``.
"""

from __future__ import annotations

import json
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = pathlib.Path(__file__).parent / "_fixtures"
INPUT = json.loads((FIX / "pretrends_tight_input.json").read_text(encoding="utf-8"))
R = json.loads((FIX / "pretrends_tight_R.json").read_text(encoding="utf-8"))
STATA = pd.read_csv(FIX / "pretrends_tight_Stata.csv")

RTOL = 1e-6  # observed 6.4e-7 (Bayes factor), 8e-8 (power and slope)


def _args(case):
    x = INPUT[case]
    return np.array(x["beta"]), {
        "sigma": np.array(x["sigma"]),
        "event_times": np.array(x["times"]),
    }


def _power(case, slope, **kw):
    beta, common = _args(case)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.pretrends_power(beta, slope=slope, **common, **kw)


def _slope(case, target, **kw):
    beta, common = _args(case)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = sp.pretrends_slope_for_power(beta, target_power=target, **common, **kw)
    return out["slope"]


@pytest.mark.parametrize(
    "run, kw",
    [("tight", {"threshold": 1.96}), ("tight_z", {})],
    ids=["package_cutoff_1.96", "exact_quantile"],
)
@pytest.mark.parametrize("case", list(INPUT))
def test_equal_to_r_with_a_converged_integral(case, run, kw):
    ref = R[run][case]
    for row in ref["power"]:
        out = _power(case, row["slope"], **kw)
        assert out["power"] == pytest.approx(row["power"], rel=RTOL)
        assert out["bayes_factor"] == pytest.approx(row["bayes"], rel=RTOL)
        if "lr" in row:
            assert out["likelihood_ratio"] == pytest.approx(row["lr"], rel=1e-10)
    for row in ref["slope"]:
        assert _slope(case, row["target"], **kw) == pytest.approx(
            row["slope"], rel=RTOL
        )


@pytest.mark.parametrize("case", list(INPUT))
def test_r_as_shipped_is_as_far_from_its_own_converged_value(case):
    """R's shipped slope misses its converged one by at least 2e-4: the gap of
    the older test is between two runs of the same package."""
    for shipped, tight in zip(R["shipped"][case]["slope"], R["tight"][case]["slope"]):
        assert abs(shipped["slope"] / tight["slope"] - 1) > 2e-4


def test_equal_to_stata_without_its_randomised_plugin():
    s = STATA.set_index("what")["value"]
    out = _power("stata", 0.03)
    assert out["power"] == pytest.approx(s["power_mata"], rel=RTOL)
    assert out["bayes_factor"] == pytest.approx(s["bayes_mata"], rel=RTOL)
    # the plugin: another seed, another power, scattered around that value
    plugin = s["power_plugin"].to_numpy()
    assert np.ptp(plugin) > 3e-5
    assert np.all(np.abs(plugin / s["power_mata"] - 1) < 5e-4)


def test_stata_slope_stops_before_the_target_power():
    s = STATA.set_index("what")["value"]
    stata_slope = float(s["slope_mata"])
    # by Stata's own quadrature that slope has power 0.499955, not 0.5 ...
    assert _power("stata", stata_slope)["power"] == pytest.approx(
        s["power_at_slope"], rel=RTOL
    )
    assert abs(s["power_at_slope"] - 0.5) > 4e-5
    # ... and ours has 0.5
    ours = _slope("stata", 0.5)
    assert _power("stata", ours)["power"] == pytest.approx(0.5, abs=1e-7)
    # asked for the power it did reach, we return Stata's slope
    assert _slope("stata", float(s["power_at_slope"])) == pytest.approx(
        stata_slope, rel=RTOL
    )
