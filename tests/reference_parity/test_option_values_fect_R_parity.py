"""``sp.fect`` pre-trend test options and penalty grid against R ``fect``.

``tost_threshold``, ``f_threshold``, ``proportion`` and ``pre_periods`` with
jackknife standard errors, which are deterministic, and the ``nlambda`` grid.

fect's F statistic uses ``cov()`` of the raw jackknife replicates, StatsPAI
their jackknife covariance: ``F_fect = F * (n - 1)^2 / n`` with ``n`` units
(see ``test_synth_family_R_parity``). The equivalence p-value is therefore
checked at fect's F.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

pytestmark = pytest.mark.filterwarnings("ignore")

_FX = Path(__file__).parent / "_fixtures"
REF = json.loads((_FX / "option_values_fect_R.json").read_text(encoding="utf-8"))
OPTIONS = {
    "default": {},
    "tost_threshold": {"tost_threshold": 0.5},
    "f_threshold": {"f_threshold": 0.1},
    "proportion_high": {"proportion": 0.9},
    "pre_periods": {"pre_periods": (-3, -1)},
}


@pytest.fixture(scope="module")
def panel():
    return pd.read_csv(_FX / "synth_family_fect.csv")


@pytest.mark.parametrize("case", OPTIONS)
def test_pretrend_test_options(panel, case):
    ref = REF[case]
    fit = sp.fect(
        panel,
        "Y",
        "D",
        "id",
        "time",
        vce="jackknife",
        tol=1e-12,
        max_iter=20000,
        **OPTIONS[case],
    )
    got = fit.model_info["pretrend_test"]
    n = panel["id"].nunique()
    for key in ("df1", "df2", "N_bar"):
        assert got[key] == ref[key]
    assert got["f_threshold"] == ref["f.threshold"]
    scale = (n - 1) ** 2 / n
    pairs = [
        (got["tost_threshold"], ref["tost.threshold"]),
        (got["tost_equiv_p"], ref["tost.equiv.p"]),
        (got["f_stat"] * scale, ref["f.stat"]),
    ]
    for value, target in pairs:
        np.testing.assert_allclose(value, target, rtol=1e-8)
    k, d2, ncp = got["df1"], got["df2"], got["N_bar"] * got["f_threshold"]
    np.testing.assert_allclose(
        got["f_equiv_p"], stats.ncf.cdf(got["f_stat"], k, d2, ncp), rtol=1e-12
    )
    np.testing.assert_allclose(
        stats.ncf.cdf(got["f_stat"] * scale, k, d2, ncp), ref["f.equiv.p"], rtol=1e-7
    )


@pytest.mark.parametrize("nlambda", [5, 8])
def test_nlambda_grid(panel, nlambda):
    fit = sp.fect(
        panel,
        "Y",
        "D",
        "id",
        "time",
        method="mc",
        cv=True,
        nlambda=nlambda,
        tol=1e-10,
        max_iter=20000,
        random_state=1,
    )
    grid = REF["nlambda"][str(nlambda)]
    np.testing.assert_allclose(fit.model_info["cv"]["grid"], grid, rtol=1e-8)
