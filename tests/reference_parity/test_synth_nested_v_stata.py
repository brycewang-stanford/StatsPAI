"""``sp.synth(v_search="multistart")`` against Stata ``synth, nested``.

Four simulated panels, six predictors, 25 donors, treated unit outside the
donors' hull. Stata 18, ``synth ..., nested allopt``
(``_generate_synth_nested_v_Stata.do``). Until 1.64 this search, the default
through 1.65, went to
predictor weights 1e-16 apart, lost the inner weights to rounding and reported
pre-treatment fits no predictor weights give: an RMSPE of 0.562 on panel 0,
where Stata has 0.7586.

Both programs search from several points and can stop at a local minimum, so
the fits agree to 1e-3 and not to 1e-6; the global search is the lower bound.
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
PANELS = [0, 2, 6, 10]
X = [f"x{i}" for i in range(1, 7)]


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "synth_nested_v.csv")


@pytest.fixture(scope="module")
def stata():
    return pd.read_csv(FIX / "synth_nested_v_Stata.csv")


def fit(d, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.synth(
            d,
            outcome="y",
            unit="unit",
            time="time",
            treated_unit=1,
            treatment_time=15,
            covariates=X,
            placebo=False,
            **kwargs,
        )


def rmspe(d, weights):
    y = d.pivot(index="time", columns="unit", values="y").loc[:14]
    return float(np.sqrt(np.mean((y[1] - y[weights.index] @ weights) ** 2)))


@pytest.mark.parametrize("panel", PANELS)
def test_multistart_search_is_as_good_as_statas(data, stata, panel):
    d = data[data.panel == panel]
    s = stata[stata.panel == panel]
    ref = float(s.rmspe.iloc[0])
    ours = fit(d, v_search="multistart").model_info["pre_treatment_mspe"] ** 0.5
    best = fit(d, v_search="global").model_info["pre_treatment_mspe"] ** 0.5
    # the global minimum, reached by neither program's search from below
    assert best <= min(ours, ref) * (1 + 5e-5)
    assert ours == pytest.approx(ref, rel=1e-3)
    assert best == pytest.approx(ref, rel=5e-5)
    # Stata's printed weights give Stata's fit: the data are the same
    assert rmspe(d, s.set_index("unit").weight) == pytest.approx(ref, rel=2e-3)
