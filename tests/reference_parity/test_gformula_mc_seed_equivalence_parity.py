"""``sp.gformula_mc`` against R ``gfoRmula``: seed-replication equivalence (T3).

The Monte-Carlo parametric g-formula is random by construction, so a single
run on each side proves nothing. Fixed data (``_fixtures/teffects_wide.csv``,
1000 units, two periods), the same parametric models on both sides

    L1 ~ L0 + A0            (normal, drawn with the residual SD)
    Y  ~ L0 + A0 + L1 + A1  (linear, end of follow-up)

baseline ``L0`` resampled from the data, and 40 well-separated seeds
(``1000 + 100000 k``) of 20000 simulated histories each. The R side is
``gfoRmula::gformula_continuous_eof`` 1.1.1 with ``sim_trunc = FALSE``
(by default gfoRmula truncates simulated covariates to their observed
range, which StatsPAI does not), frozen in ``gformula_mc_R.json`` by
``_generate_gformula_mc_R.R``.

Pre-stated equivalence bound: the two seed means differ by less than 0.1
sampling standard errors of the estimate, judged by two one-sided tests at
5% (the 90% interval of the difference of seed means lies inside the
bound). The sampling SE is the analytic SE of the iterated-conditional-
expectation estimator under the same nested linear models
(``sp.gformula_ice_fn``), 0.0692; the seed-to-seed SD is about a tenth of
it on both sides.

Deterministic core, pinned exactly: with linear models the Monte-Carlo
mean has a closed-form limit in the fitted coefficients. Computed from
gfoRmula's own coefficients (in the fixture) it equals StatsPAI's ICE value
to 1e-12, and each side's seed mean is within Monte-Carlo error of it.

gfoRmula simulates both interventions on common random numbers, so its
always-minus-never contrast is the closed-form limit in every seed.
``common_random_numbers=True`` does the same and equals gfoRmula's contrast at
any seed; by default StatsPAI draws the two arms independently.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

FX = Path(__file__).parent / "_fixtures"
REF = json.loads((FX / "gformula_mc_R.json").read_text(encoding="utf-8"))
WIDE = pd.read_csv(FX / "teffects_wide.csv")
KW = dict(
    treatment_cols=["A0", "A1"],
    confounder_cols=[["L0"], ["L1"]],
    outcome_col="Y",
)
BOUND_IN_SAMPLING_SE = 0.1


def _limit(a: float) -> float:
    """Closed-form g-formula mean under (a, a) from gfoRmula's coefficients."""
    cl, cy = REF["coef_L"], REF["coef_Y"]
    m0 = float(WIDE["L0"].mean())
    l1 = cl["(Intercept)"] + cl["lag1_L"] * m0 + cl["lag1_A"] * a
    return (
        cy["(Intercept)"]
        + cy["lag1_L"] * m0
        + cy["lag1_A"] * a
        + cy["L"] * l1
        + cy["A"] * a
    )


@pytest.fixture(scope="module")
def ice():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {
            a: sp.gformula_ice_fn(
                WIDE, id_col="id", time_col="id", treatment_strategy=[a, a], **KW
            )
            for a in (0, 1)
        }


@pytest.fixture(scope="module")
def py_seeds():
    out = {0: [], 1: []}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for seed in REF["seeds"]:
            for a in (0, 1):
                fit = sp.gformula_mc(
                    WIDE,
                    strategy=(a, a),
                    n_simulations=REF["meta"]["nsimul"],
                    bootstrap=0,
                    seed=int(seed) + a,
                    **KW,
                )
                out[a].append(fit.value)
    return {a: np.asarray(v) for a, v in out.items()}


def test_design_of_the_study():
    seeds = np.asarray(REF["seeds"])
    assert len(seeds) == 40 and np.all(np.diff(seeds) == 100000)
    assert REF["meta"]["sim_trunc"] is False


@pytest.mark.parametrize("arm,key", [(1, "always"), (0, "never")])
def test_closed_form_limit_from_gformulas_coefficients_is_the_ice_value(ice, arm, key):
    # deterministic on both sides: least squares fits, 1e-12
    assert ice[arm].value == pytest.approx(_limit(arm), rel=1e-12)


@pytest.mark.parametrize("arm,key", [(1, "always"), (0, "never")])
def test_seed_means_are_equivalent(py_seeds, ice, arm, key):
    py = py_seeds[arm]
    r = np.asarray(REF[key], dtype=float)
    bound = BOUND_IN_SAMPLING_SE * ice[arm].se
    diff = py.mean() - r.mean()
    se = np.sqrt(py.var(ddof=1) / len(py) + r.var(ddof=1) / len(r))
    df = len(py) + len(r) - 2
    half = stats.t.ppf(0.95, df) * se
    # TOST at 5%: the 90% interval of the difference lies inside the bound
    assert -bound < diff - half and diff + half < bound
    # the study can tell: the interval is several times narrower than the bound
    assert half < bound / 2


@pytest.mark.parametrize("arm,key", [(1, "always"), (0, "never")])
def test_each_side_is_within_monte_carlo_error_of_the_limit(py_seeds, arm, key):
    target = _limit(arm)
    for values in (py_seeds[arm], np.asarray(REF[key], dtype=float)):
        mc_se = values.std(ddof=1) / np.sqrt(len(values))
        assert abs(values.mean() - target) < 4 * mc_se


@pytest.mark.parametrize("arm,key", [(1, "always"), (0, "never")])
def test_seed_to_seed_spread_is_comparable(py_seeds, arm, key):
    ratio = py_seeds[arm].std(ddof=1) / np.std(REF[key], ddof=1)
    assert 0.5 < ratio < 2.0


def test_gformulas_contrast_is_the_limit_in_every_seed():
    """gfoRmula uses common random numbers across interventions."""
    contrast = np.asarray(REF["always"]) - np.asarray(REF["never"])
    np.testing.assert_allclose(contrast, _limit(1) - _limit(0), rtol=1e-12)


@pytest.mark.parametrize("seed", [1, 2])
def test_contrast_with_common_random_numbers_equals_gformula(seed):
    fit = sp.gformula_mc(
        WIDE,
        strategy=(1, 1),
        control_strategy=(0, 0),
        n_simulations=500,
        bootstrap=0,
        seed=seed,
        common_random_numbers=True,
        **KW,
    )
    assert fit.contrast_value == pytest.approx(
        REF["always"][0] - REF["never"][0], rel=1e-12
    )
