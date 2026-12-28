"""``alpha=`` of ``sp.qreg`` against ``level()`` of Stata's ``qreg``.

The generic contract of ``tests/test_level_contract.py`` (one centre and one
standard error at every level) does not hold here, and must not: Stata puts
the level of the interval into the Hall-Sheather bandwidth of the sparsity
estimate, so the standard error moves with it. Reference: Stata 18,
``_fixtures/_generate_opt27_level_Stata.do``.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
STATA = pd.read_csv(FX / "opt27_level_Stata.csv").set_index(["vce", "level", "term"])
d = pd.read_csv(FX / "opt27_level.csv")


# The unique vertex of a linear programme and closed forms after it: the two
# programs agree to about 1e-14.
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("level", [90, 99])
@pytest.mark.parametrize("vce", ["iid", "robust"])
def test_qreg_level(vce, level):
    fit = sp.qreg(d, "y ~ d + x1 + x2", vce=vce, alpha=1 - level / 100)
    want = STATA.loc[(vce, level)]
    terms = list(want.index)
    got = np.column_stack([fit.std_errors[terms], fit.conf_int().loc[terms]])
    np.testing.assert_allclose(got, want[["se", "lower", "upper"]], rtol=1e-9)
