"""``sp.mgwr`` search options against PySAL ``mgwr`` 2.2.1, the authors' program.

R's GWmodel stops the back-fitting on another rule and Stata has no
multiscale GWR, so the reference is the package of Oshan, Li, Kang, Wolf and
Fotheringham.  ``_fixtures/_generate_opt27_mgwr.py`` writes the numbers.
"""

import json
import pathlib

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FX = pathlib.Path(__file__).parent / "_fixtures"
R = json.loads((FX / "opt27_mgwr.json").read_text(encoding="utf-8"))

FIXED = dict(kernel="gaussian", fixed=True)
CASES = {
    "aic": dict(criterion="AIC"),
    "aic_fixed": dict(criterion="AIC", **FIXED),
    "init": dict(bw_init=60),
    "init_fixed": dict(bw_init=90000.0, **FIXED),
    "max": dict(bw_max=100),
    "max_each": dict(bw_min=[40, 30, 50], bw_max=[90, 120, 110]),
    "same_times": dict(bws_same_times=1, bw_init=60),
    "search_loose": dict(search_tol=3.0e4, **FIXED),
    "search_short": dict(search_max_iter=6, **FIXED),
}


@pytest.fixture(scope="module")
def georgia():
    d = pd.read_csv(FX / "r2_spatial_georgia.csv")
    y = d["PctBach"].to_numpy(float)
    X = d[["PctFB", "PctBlack"]].to_numpy(float)
    return (
        d[["X", "Y"]].to_numpy(float),
        (y - y.mean()) / y.std(),
        (X - X.mean(axis=0)) / X.std(axis=0),
    )


@pytest.mark.parametrize("name", list(CASES))
def test_search_options(georgia, name):
    ref = R[name]
    fit = sp.mgwr(*georgia, **CASES[name])
    assert list(fit.bws) == ref["bws"]
    assert fit.bw_init == ref["bw_init"]
    assert fit.n_iter == ref["sweeps"]
    np.testing.assert_allclose(fit.params, ref["params"], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(fit.bse, ref["bse"], rtol=1e-9)
    for key in ("aic", "aicc", "bic"):
        assert getattr(fit, key) == pytest.approx(ref[key], rel=1e-10)


def test_the_options_reach_the_search():
    """Each case changes the bandwidths, so the comparison is not empty."""
    base = R["init"]["bws"]
    assert R["max"]["bws"] != base and R["max_each"]["bws"] != base
    assert R["search_loose"]["bws"] != R["init_fixed"]["bws"]
    assert R["search_short"]["bws"] != R["init_fixed"]["bws"]
