"""``sp.honest_did_from_result`` against R ``HonestDiD`` on its own example.

``test_honest_did_moments_R_parity.py`` compares
``sp.honest_did_from_moments`` with ``HonestDiD`` 0.2.8 on the package's
``BCdata_EventStudy`` coefficients (4 pre, 4 post) and only checks
``sp.honest_did_from_result`` as an alias on a simulated fit. Here the
result-object entry point is given those same R coefficients and covariance,
wrapped as an event-study result, and held to the same R numbers
(``_fixtures/honest_did_moments_R.json`` from
``_generate_honest_did_moments_R.R``).

Tolerances, as in the moments module and for the same reasons:

* relative magnitudes with the conditional test: both sides search the same
  fixed grid, so the interval ends are the same grid points (1e-10);
* smoothness (FLCI): ``HonestDiD`` takes the folded-normal quantile from a
  simulation and optimises on a coarse grid, StatsPAI solves both exactly;
  the interval ends agree to 1e-3 (observed 8e-4).
"""

from __future__ import annotations

import json
import pathlib
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.core.results import CausalResult

_FIX = pathlib.Path(__file__).parent / "_fixtures"
R = json.loads((_FIX / "honest_did_moments_R.json").read_text(encoding="utf-8"))
B = np.asarray(R["betahat"], dtype=float)
S = np.asarray(R["sigma"], dtype=float)
K = R["num_pre"]
TARGETS = {"e0": {"e": 0}, "avg": {"l_vec": "average"}}


@pytest.fixture(scope="module")
def event_study() -> CausalResult:
    """R's coefficients as a dynamic event study with a universal base period.

    Relative time -1 is the omitted reference, as in ``BCdata_EventStudy``.
    """
    times = list(range(-K - 1, -1)) + list(range(len(B) - K))
    detail = pd.DataFrame({"relative_time": times, "att": B, "se": np.sqrt(np.diag(S))})
    return CausalResult(
        method="event study (moments from R HonestDiD)",
        estimand="ATT",
        estimate=float(B[K]),
        se=float(np.sqrt(S[K, K])),
        pvalue=0.5,
        ci=(0.0, 1.0),
        alpha=0.05,
        n_obs=1000,
        detail=detail,
        model_info={"vcov": S, "aggregation": "dynamic", "base_period": "universal"},
    )


def test_fixture_names_its_versions():
    assert R["meta"]["HonestDiD"] == "0.2.8"


@pytest.mark.parametrize("tgt", sorted(TARGETS))
def test_relative_magnitudes_match_r(event_study, tgt):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = sp.honest_did_from_result(
            event_study,
            method="relative_magnitude",
            honestdid_method="Conditional",
            m_grid=R["Mbar"],
            grid_expand=False,  # HonestDiD's fixed +/-20 sd grid
            **TARGETS[tgt],
        )
    np.testing.assert_allclose(out["ci_lower"], R[f"rm_{tgt}"]["lb"], atol=1e-10)
    np.testing.assert_allclose(out["ci_upper"], R[f"rm_{tgt}"]["ub"], atol=1e-10)


@pytest.mark.parametrize("tgt", sorted(TARGETS))
def test_flci_matches_r(event_study, tgt):
    out = sp.honest_did_from_result(
        event_study, method="smoothness", m_grid=R["M"], **TARGETS[tgt]
    )
    np.testing.assert_allclose(out["ci_lower"], R[f"sd_{tgt}"]["lb"], atol=1e-3)
    np.testing.assert_allclose(out["ci_upper"], R[f"sd_{tgt}"]["ub"], atol=1e-3)


@pytest.mark.parametrize("tgt", sorted(TARGETS))
def test_result_and_moments_entry_points_return_the_same_table(event_study, tgt):
    kw = dict(method="smoothness", m_grid=R["M"], **TARGETS[tgt])
    a = sp.honest_did_from_result(event_study, **kw)
    b = sp.honest_did_from_moments(B, S, num_pre_periods=K, **kw)
    np.testing.assert_allclose(a.to_numpy(float), b.to_numpy(float), rtol=1e-12)
