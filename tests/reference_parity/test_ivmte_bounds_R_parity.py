"""sp.ivmte_bounds against R ``ivmte`` (Shea and Torgovitsky), the reference
implementation of Mogstad, Santos and Torgovitsky (2018), on a frozen
fixture.

Reference. ``_fixtures/_generate_ivmte_bounds_R.R`` ran ivmte 1.4.0 with
the free solver lpSolveAPI under R 4.5.2 and wrote
``_fixtures/ivmte_bounds_R.json`` at 17 significant digits (versions
inside). No R runs at test time.

Data. ``_fixtures/ivmte_bounds_discrete.csv`` (2,000 rows, instrument with
four values, and its binary coarsening) and
``_fixtures/ivmte_bounds_continuous.csv`` (1,500 rows, continuous
instrument), written by ``_fixtures/_generate_ivmte_bounds_data.py``.

The convention compared. ``ivmte`` first minimises the sum of absolute
deviations of the moments, then bounds the target over the MTRs whose
criterion is within ``(1 + criterion.tol)`` of that minimum.
``sp.ivmte_bounds(criterion_tol=)`` is that estimator; the default
(``criterion_tol=None``) is a different relaxation of the moments, with no
counterpart in R, and is tested here only through properties that must
hold for it. The generator's header lists what is passed to ``ivmte`` so
that both state the same problem (saturated cell-mean moments, polynomial
MTRs, logit propensity score, ``point = FALSE``).

Tolerance. Both sides solve the same two linear programs: 1e-8 relative
with an absolute floor of 1e-10 (observed at most 7e-12 on 43 cases). The
floor is for bounds that are zero up to solver noise.

What is not strict. Shape restrictions are imposed on a grid of ``u``:
51 equally spaced points here, ivmte's audit grid there, and ivmte states a
decreasing MTE as differences between neighbouring grid points. For linear
MTRs both are exact, and so is an outcome bound on quadratic MTRs whose
optimum binds at ``u = 0`` or ``1``. With cubic MTRs the grids bind at
different interior points and one bound differs by 2e-4. With 2,000 points
on both sides (``shape_grid=2001`` here, ``initgrid.nu = audit.nu = 2000``
there) the same case agrees to 1e-6.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility

FIX = Path(__file__).parent / "_fixtures"
REF = json.loads((FIX / "ivmte_bounds_R.json").read_text(encoding="utf-8"))
STRICT = [c for c in REF["cases"] if c["degree"] <= 2]
CUBIC = [c for c in REF["cases"] if c["degree"] == 3]


@pytest.fixture(scope="module")
def frames():
    disc = pd.read_csv(FIX / "ivmte_bounds_discrete.csv", float_precision="round_trip")
    for j in (1, 2, 3):
        disc[f"z{j}"] = (disc["z"] == j).astype(float)
    cont = pd.read_csv(
        FIX / "ivmte_bounds_continuous.csv", float_precision="round_trip"
    )
    for frame in (disc, cont):
        frame["yr"] = 1 - frame["y"]
    return {
        # design: (data, instruments, n_propensity_bins)
        "z4": (disc, ["z1", "z2", "z3"], 8),
        "zb": (disc, ["zb"], 8),
        "bins": (cont, ["z1"], 5),
    }


def _bounds(frames, case, **override):
    data, instruments, n_bins = frames[case["design"]]
    kw = dict(
        target=case["target"],
        late_bounds=tuple(case["late"]) if case.get("late") else None,
        basis_degree=case["degree"],
        n_propensity_bins=n_bins,
        bounds_outcome=(case["lb"], case["ub"]),
        decreasing_mte=case["decreasing"],
        criterion_tol=case["criterion_tol"],
        include_bmw_point=False,
    )
    kw.update(override)
    return sp.ivmte_bounds(case["outcome"], "d", instruments, data=data, **kw)


def test_fixture_versions():
    assert REF["versions"]["ivmte"] == "1.4.0"
    assert len(STRICT) == 43 and len(CUBIC) == 1


@pytest.mark.parametrize("case", STRICT, ids=[c["id"] for c in STRICT])
def test_bounds_match_ivmte(frames, case):
    out = _bounds(frames, case)
    assert out.lp_status == ("optimal", "optimal")
    assert out.lower_bound == pytest.approx(case["lower"], rel=1e-8, abs=1e-10)
    assert out.upper_bound == pytest.approx(case["upper"], rel=1e-8, abs=1e-10)
    # the minimum of the criterion, step one of the estimator
    assert out.extra["criterion_min"] == pytest.approx(
        case["criterion_min"], rel=1e-8, abs=1e-10
    )


def test_cubic_mtrs_agree_up_to_the_shape_grid(frames):
    case = CUBIC[0]
    out = _bounds(frames, case)
    # audit grids differ; see the module docstring
    assert out.lower_bound == pytest.approx(case["lower"], abs=3e-4)
    assert out.upper_bound == pytest.approx(case["upper"], abs=3e-4)


def test_cubic_mtrs_agree_on_a_fine_shape_grid(frames):
    case = REF["cubic_fine"]
    out = _bounds(frames, case, shape_grid=2001)
    assert out.lower_bound == pytest.approx(case["lower"], rel=1e-6)
    assert out.upper_bound == pytest.approx(case["upper"], rel=1e-6)
    assert out.extra["criterion_min"] == pytest.approx(
        case["criterion_min"], rel=1e-6, abs=1e-9
    )


def test_shape_grid_needs_both_ends(frames):
    with pytest.raises(MethodIncompatibility, match="shape_grid"):
        _bounds(frames, CUBIC[0], shape_grid=1)


def test_fixture_has_partially_identified_and_binding_cases():
    """The comparison is not only of collapsed intervals."""
    width = {c["id"]: c["upper"] - c["lower"] for c in STRICT}
    assert sum(w > 0.05 for w in width.values()) >= 7
    by = {(c["design"], c["outcome"], c["target"], c["decreasing"]): c for c in STRICT}
    free = by[("zb", "yr", "ate", False)]
    tied = by[("zb", "yr", "ate", True)]
    # a decreasing MTE that binds raises the minimum criterion
    assert tied["criterion_min"] > free["criterion_min"] + 0.05


def test_point_identified_bounds_equal_the_polynomial_mte_estimate(frames):
    """Two instrument cells and linear MTRs: four moments, four parameters.
    The bounds collapse to the estimate of sp.mte, whose separate
    regressions fit the same four cell means exactly. This ties the ATT and
    ATU weights to sp.mte's (compared with Stata mtefe elsewhere)."""
    data, instruments, _ = frames["zb"]
    point = sp.mte("y", "d", instruments, data=data, poly_degree=1, trim=0.0)
    for target, want in (("ate", point.ate), ("att", point.att), ("atu", point.atu)):
        out = sp.ivmte_bounds(
            "y",
            "d",
            instruments,
            data=data,
            target=target,
            basis_degree=1,
            criterion_tol=0.0,
            include_bmw_point=False,
        )
        assert out.lower_bound == pytest.approx(want, rel=1e-7)
        assert out.upper_bound == pytest.approx(want, rel=1e-7)


def test_prte_of_a_uniform_shift_is_the_late_between_the_two_propensities():
    """Identity. Moving everyone from propensity p to p' gives the LATE on
    (p, p'), so the PRTE weights for a population at 0.4 moved to 0.6 must
    equal the LATE weights on (0.4, 0.6)."""
    from statspai.iv.ivmte_lp import _target_weights

    old = np.full(500, 0.4)
    c_prte = _target_weights("prte", 2, old, policy_prob=np.full(500, 0.6))
    c_late = _target_weights("late", 2, old, late_bounds=(0.4, 0.6))
    np.testing.assert_allclose(c_prte, c_late, rtol=1e-12)


def test_default_rule_contains_the_criterion_bounds_when_moments_fit(frames):
    """With a zero minimum criterion the two-step set imposes the moments
    exactly, and the default rule allows each a positive slack, so the
    default interval contains the two-step one."""
    case = next(
        c
        for c in STRICT
        if (c["design"], c["degree"], c["target"], c["outcome"])
        == ("zb", 2, "ate", "y")
        and c["lb"] == 0
    )
    assert case["criterion_min"] == 0
    tight = _bounds(frames, case)
    loose = _bounds(frames, case, criterion_tol=None)
    assert loose.lower_bound <= tight.lower_bound + 1e-9
    assert loose.upper_bound >= tight.upper_bound - 1e-9
    # and by no more than the slack allows: a few 1e-3 here
    assert loose.upper_bound - loose.lower_bound == pytest.approx(
        tight.upper_bound - tight.lower_bound, abs=0.01
    )


def test_default_rule_warns_when_it_has_no_solution(frames):
    """Eight cell means, quadratic MTRs in [0, 1]: no MTR pair meets every
    moment within its residual slack, so the default rule has no solution.
    It says so; the two-step estimator solves the same problem."""
    case = next(
        c
        for c in STRICT
        if (c["design"], c["degree"], c["target"], c["outcome"])
        == ("z4", 2, "ate", "y")
        and c["criterion_tol"] == 1e-4
    )
    with pytest.warns(sp.StatsPAIWarning, match="criterion_tol"):
        out = _bounds(frames, case, criterion_tol=None)
    assert np.isnan(out.lower_bound) and np.isnan(out.upper_bound)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ok = _bounds(frames, case)
    assert ok.lower_bound == pytest.approx(case["lower"], rel=1e-8)


def test_criterion_tol_is_validated(frames):
    data, instruments, _ = frames["zb"]
    with pytest.raises(sp.MethodIncompatibility, match="criterion_tol"):
        sp.ivmte_bounds("y", "d", instruments, data=data, criterion_tol=-1.0)
