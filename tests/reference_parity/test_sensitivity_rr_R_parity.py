"""``sp.sensitivity_rr`` vs R ``HonestDiD`` 0.2.8 on the same coefficients.

Since 1.62.0 ``sp.sensitivity_rr`` returns the Rambachan-Roth confidence
sets, computed by the native HonestDiD implementation behind
``sp.honest_did`` (not the R backend). HonestDiD reports the smallest and
largest accepted point of its 1,000-point grid, so:

* ``honestdid_method="Conditional"`` (relative magnitudes and smoothness)
  uses no simulation: the native sets accept the same grid points, compared
  at ``atol=1e-12`` (observed below 5e-15). T2.
* Where the set reaches the end of HonestDiD's grid, HonestDiD reports the
  grid end; ``sp.honest_did`` extends the grid (``grid_expand=True``), so
  the native set is wider there, and equals HonestDiD's with
  ``grid_expand=False``. Asserted, not hidden.
* ``"C-LF"`` (HonestDiD's default for relative magnitudes) simulates its
  first-stage critical value with each side's RNG (10,000 NumPy draws,
  1,000 R draws): within one grid step. A stochastic screen (S).
* ``"FLCI"`` (the default for smoothness): HonestDiD simulates the
  folded-normal quantile (1e6 draws) and searches the optimal ``h`` by
  bisection, so the shipped package's half-length is 1.16e-3 off the
  program's optimum and its centre up to 1.3% of the half-length off
  (``test_honest_did_options_R_parity.py`` pins the FLCI program to 1e-7
  with the exact quantile). T4, bounded here.
* HonestDiD's conditional ``Delta^SD`` test stops with a singular solve
  ("Lapack routine dgesv: system is exactly singular") on ``corr42`` at
  every ``M > 0``; the generator records the message and those rows are
  skipped here (the native test runs there; ``M = 0`` is compared).

Fixture: ``_fixtures/sensitivity_rr_R.json`` from
``_fixtures/_generate_sensitivity_rr_inputs.py`` (inputs, including the
covariance ``sp.event_study`` reports on the docstring panel) and
``_fixtures/_generate_sensitivity_rr_R.R``.
"""

from __future__ import annotations

import json
import pathlib
import warnings

import numpy as np
import pytest

import statspai as sp

_FIX = pathlib.Path(__file__).parent / "_fixtures"
INP = json.loads((_FIX / "sensitivity_rr_inputs.json").read_text(encoding="utf-8"))
REF = json.loads((_FIX / "sensitivity_rr_R.json").read_text(encoding="utf-8"))
FLCI = json.loads((_FIX / "sensitivity_rr_flci_R.json").read_text(encoding="utf-8"))
CASES = sorted(k for k in REF if not k.startswith("_"))

pytestmark = pytest.mark.slow  # ~30 s: 16 tables of test inversions


def _arr(values):
    return np.array([np.nan if v in (None, "NA") else v for v in values], float)


def _run(key, **kw):
    c = REF[key]
    i = INP[c["case"]]
    with warnings.catch_warnings():
        # The native path must not fall back (honest_did's fallbacks are
        # UserWarnings). NumPy RuntimeWarnings are let through: on corr42
        # under smoothness, M > 0, the conditional test meets the same
        # degenerate basis (zero variance of the selected direction) at
        # which HonestDiD's solve stops, and _arp divides through it.
        warnings.simplefilter("error", UserWarning)
        return sp.sensitivity_rr(
            i["betahat"],
            sigma=i["sigma"],
            num_pre_periods=i["npre"],
            Mbar=c["M"],
            method=c["restriction"],
            honestdid_method=c["method"],
            l_vec=i["l_vec"],
            **kw,
        )


def test_fixture_covers_both_restrictions_and_all_methods():
    seen = {(REF[k]["restriction"], REF[k]["method"]) for k in CASES}
    assert seen == {
        ("relative_magnitude", "Conditional"),
        ("relative_magnitude", "C-LF"),
        ("smoothness", "Conditional"),
        ("smoothness", "FLCI"),
    }
    assert REF["_provenance"]["HonestDiD"] == "0.2.8"


@pytest.mark.parametrize("key", [k for k in CASES if k.endswith("|Conditional")])
def test_conditional_set_is_honestdid(key):
    c = REF[key]
    out = _run(key)
    assert out.interval == "arp_conditional"
    lb, ub = _arr(c["lb"]), _arr(c["ub"])
    extended = set(out.table.attrs.get("grid_extended_at") or [])
    compared = 0
    for j, m in enumerate(c["M"]):
        if np.isnan(lb[j]):
            assert c["error"][j], (key, m)  # HonestDiD stopped: recorded
            continue
        if m in extended:
            # HonestDiD stops at its grid end; the native set goes on.
            assert out.ci_lower[j] <= lb[j] + 1e-12 and out.ci_upper[j] >= ub[j] - 1e-12
            continue
        assert out.ci_lower[j] == pytest.approx(lb[j], abs=1e-12), (key, m)
        assert out.ci_upper[j] == pytest.approx(ub[j], abs=1e-12), (key, m)
        compared += 1
    assert compared >= 1


def test_grid_end_rows_equal_honestdid_without_extension():
    """es80, Mbar = 2: the set reaches HonestDiD's grid end. With the grid
    held fixed (grid_expand=False, HonestDiD's behaviour) the bounds agree."""
    key = "es80|relative_magnitude|Conditional"
    c, i = REF[key], INP["es80"]
    out = _run(key)
    assert 2.0 in out.table.attrs["grid_extended_at"]
    j = c["M"].index(2.0)
    fixed = sp.honest_did_from_moments(
        i["betahat"],
        i["sigma"],
        num_pre_periods=i["npre"],
        m_grid=[2.0],
        method="relative_magnitude",
        honestdid_method="Conditional",
        l_vec=i["l_vec"],
        grid_expand=False,
    )
    assert fixed["ci_lower"].iloc[0] == pytest.approx(c["lb"][j], abs=1e-12)
    assert fixed["ci_upper"].iloc[0] == pytest.approx(c["ub"][j], abs=1e-12)
    assert out.ci_upper[j] > c["ub"][j]


@pytest.mark.parametrize(
    "key", [k for k in CASES if k.endswith("relative_magnitude|C-LF")]
)
def test_clf_hybrid_within_one_grid_step(key):
    """Stochastic screen: the first-stage critical value is simulated."""
    c = REF[key]
    out = _run(key)
    assert out.interval == "arp_c_lf"
    step = 40.0 * out.att_se / 999.0  # HonestDiD's grid: +/- 20 sd, 1,000 points
    extended = set(out.table.attrs.get("grid_extended_at") or [])
    for j, m in enumerate(c["M"]):
        if m in extended:
            continue
        assert abs(out.ci_lower[j] - c["lb"][j]) <= step * (1 + 1e-9), (key, m)
        assert abs(out.ci_upper[j] - c["ub"][j]) <= step * (1 + 1e-9), (key, m)


@pytest.mark.parametrize("key", [k for k in CASES if k.endswith("|FLCI")])
def test_flci_within_honestdid_simulation_error(key):
    c = REF[key]
    out = _run(key)
    assert out.interval == "flci"
    lb, ub = np.asarray(c["lb"]), np.asarray(c["ub"])
    half_r = (ub - lb) / 2
    half = (out.ci_upper - out.ci_lower) / 2
    centre_gap = np.abs((out.ci_upper + out.ci_lower) / 2 - (ub + lb) / 2)
    assert np.all(np.abs(half - half_r) / half_r <= 2e-3), key
    assert np.all(centre_gap / half_r <= 2e-2), key


@pytest.mark.parametrize("case", sorted(k for k in FLCI if not k.startswith("_")))
def test_flci_is_honestdids_program_at_tight_tolerance(case):
    """HonestDiD's own program with the exact folded-normal quantile, ECOS at
    1e-10 and ``h`` by ``optimize``: half-length and centre agree, so the
    1.2e-3 gap above is the shipped package's simulated quantile and step."""
    ref, i = FLCI[case], INP[case]
    out = sp.sensitivity_rr(
        i["betahat"],
        sigma=i["sigma"],
        num_pre_periods=i["npre"],
        Mbar=ref["M"],
        method="smoothness",
        honestdid_method="FLCI",
        l_vec=i["l_vec"],
    )
    half = (out.ci_upper - out.ci_lower) / 2
    np.testing.assert_allclose(half, ref["half"], rtol=1e-8)
    centre = (out.ci_upper + out.ci_lower) / 2
    ref_centre = (np.asarray(ref["ub"]) + np.asarray(ref["lb"])) / 2
    # The half-length is flat in h, which leaves the centre at 6e-7 of it.
    assert np.max(np.abs(centre - ref_centre) / half) < 1e-6


def test_target_is_the_post_period_average_by_default():
    """With no e / l_vec the target is mean(beta_post): sp.event_study's ATT."""
    i = INP["es80"]
    b = np.asarray(i["betahat"])
    S = np.asarray(i["sigma"])
    post = slice(i["npre"], None)
    out = sp.sensitivity_rr(
        b,
        sigma=S,
        num_pre_periods=i["npre"],
        Mbar=[0.0],
        honestdid_method="Conditional",
    )
    lv = np.full(i["npost"], 1.0 / i["npost"])
    assert out.att == pytest.approx(lv @ b[post], rel=1e-14)
    assert out.att == pytest.approx(INP["_provenance"]["es80_att"], rel=1e-12)
    assert out.att_se == pytest.approx(np.sqrt(lv @ S[post, post] @ lv), rel=1e-14)
    key = "es80|relative_magnitude|Conditional"
    assert out.ci_lower[0] == pytest.approx(REF[key]["lb"][0], abs=1e-12)
