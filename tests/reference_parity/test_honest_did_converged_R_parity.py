"""The smoothness FLCI against R ``HonestDiD`` 0.2.8 without its approximations.

``findOptimalFLCI`` as shipped is off its own optimum for three numerical
reasons: the folded-normal quantile comes from 1e6 draws, the cone program is
solved to 1e-8, and the search over the standard error stops at a step of
``eps^(1/3)``. ``_fixtures/_generate_honest_did_tight_R.R`` removes them one
after the other and leaves the convex program alone:

* ``stock``: as shipped. The interval is up to 6e-2 away (relative, at an end
  close to zero).
* ``exactq``: the quantile alone is exact. The gap falls to at most 1e-5.
* ``tight``: all three. The gap is at most 1e-6, except where the cone solver
  returns a longer interval than ours, which no estimator in the class may do.

23 intervals on ``BCdata_EventStudy`` and on the ``mpdta`` event study, two
covariances, ``M`` of 0.01 and 0.02, 90% and 95%.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pytest

import statspai as sp
from statspai.did._flci import breakdown_m_sd, flci_delta_sd

FIX = pathlib.Path(__file__).parent / "_fixtures"
REF = json.loads((FIX / "honest_did_tight_R.json").read_text(encoding="utf-8"))
BREAKDOWN = json.loads(
    (FIX / "honest_breakdown_tight_R.json").read_text(encoding="utf-8")
)["breakdown"]
CASES = REF["cases"]
IDS = [f"{c['id']}-{c['M']}" for c in CASES]


def _args(c):
    return np.array(c["b"]), np.array(c["S"]), c["npre"], np.array(c["l"], float)


def _fit(c, m):
    b, S, npre, l_post = _args(c)
    return flci_delta_sd(b, S, npre, l_post.size, m, l_post, c["alpha"])


def _gap(r, ref):
    return max(abs(r.ci_lower / ref["lb"] - 1), abs(r.ci_upper / ref["ub"] - 1))


@pytest.mark.parametrize("c", CASES, ids=IDS)
def test_flci_equals_honestdid_run_to_convergence(c):
    r = _fit(c, c["M"])
    shorter = r.half_length <= c["tight"]["half"] * (1 + 1e-13)
    assert r.half_length == pytest.approx(c["tight"]["half"], rel=1e-8)
    assert _gap(r, c["tight"]) < (1e-5 if shorter else 1e-6)


def test_only_flat_optima_with_a_longer_r_interval_exceed_1e6():
    loose = {i for i, c in zip(IDS, CASES) if _gap(_fit(c, c["M"]), c["tight"]) > 1e-6}
    # the same program twice: HonestDiD's example with equal weights appears
    # under two names
    assert loose <= {"moments_e0-0.01", "moments_avg-0.01", "bc_flci_avg-0.01"}


@pytest.mark.parametrize("c", CASES, ids=IDS)
def test_the_simulated_quantile_is_the_gap_to_the_shipped_function(c):
    r = _fit(c, c["M"])
    assert _gap(r, c["exactq"]) < 1.1e-5
    assert _gap(r, c["stock"]) > _gap(r, c["exactq"])


@pytest.mark.parametrize("b", BREAKDOWN, ids=lambda b: b["id"])
def test_honestdids_converged_interval_ends_at_zero_at_the_breakdown(b):
    """R's interval at our breakdown value ends at zero, to 1e-6 of its length.
    ``test_did_synth_R_parity.py`` compares the value itself with a root found
    in R (1e-9)."""
    c = CASES[[c["id"] for c in CASES].index(b["id"])]
    beta, S, npre, l_post = _args(c)
    m = breakdown_m_sd(beta, S, npre, l_post.size, l_post, c["alpha"])
    assert m == pytest.approx(b["M"], rel=1e-9)
    assert min(abs(b["lb"]), abs(b["ub"])) < 1e-6 * (b["ub"] - b["lb"])
    assert _fit(c, m).half_length == pytest.approx(b["half"], rel=2e-7)


def test_public_functions_return_these_intervals():
    c = CASES[IDS.index("moments_e0-0.02")]
    table = sp.honest_did_from_moments(
        c["b"],
        c["S"],
        num_pre_periods=c["npre"],
        method="smoothness",
        m_grid=[c["M"]],
        e=0,
    )
    assert table["ci_lower"].iloc[0] == pytest.approx(c["tight"]["lb"], rel=1e-6)
    assert table["ci_upper"].iloc[0] == pytest.approx(c["tight"]["ub"], rel=1e-6)
