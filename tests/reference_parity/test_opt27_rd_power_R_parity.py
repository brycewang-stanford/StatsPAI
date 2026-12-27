"""``sp.rdpower(target_power=)`` and the design mode of ``sp.rdsampsi``
against R ``rdpower`` 3.0 (black box; ``_generate_opt27_rd_power.R``).

* The minimum detectable effect is ``rdmde()``: the effect at which the
  two-sided power reaches the target. Tolerance 1e-9 (observed 5e-12, where
  R's iteration stops).
* ``rdsampsi()`` without data solves the same power equation. With
  ``variance = 0.35 (var_left, var_right / ratio)`` its total sample size is
  the left sample size of ``sp.rdsampsi``: 0.35 is a planning constant of
  StatsPAI, the rest is R's. Integers, compared exactly.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "opt27_rd_power_R.json").read_text(encoding="utf-8"))
SENATE = pd.read_csv(FX / "rdsenate.csv")


@pytest.mark.parametrize("cell", R["mde"], ids=str)
def test_minimum_detectable_effect(cell):
    options = dict(cell)
    want = options.pop("mde")
    where = dict(data=SENATE, y="vote", x="margin", rdrobust_version="4.0.0")
    fit = sp.rdpower(tau=1.0, **where, **options)
    assert fit.mde == pytest.approx(want, rel=1e-9)
    # an effect of that size has the target power
    again = sp.rdpower(tau=fit.mde, **where, **options)
    assert again.power == pytest.approx(cell["target_power"], rel=1e-9)
    assert f"MDE (at {100 * cell['target_power']:.4g}%)" in fit.summary()


@pytest.mark.parametrize("cell", R["design"], ids=str)
def test_design_mode_sample_size(cell):
    options = dict(cell)
    assert options.pop("n") == sp.rdsampsi(**options).n_left


@pytest.mark.parametrize("function", [sp.rdpower, sp.rdsampsi])
def test_a_cutoff_needs_data(function):
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="no data="):
        function(tau=0.3, c=1.0)
