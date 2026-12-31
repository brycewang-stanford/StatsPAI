"""Tests for the queryable parity index (sp.parity_status / matrix / summary).

These lock four guarantees that make the parity claim auditable:

1. **API contract** — parity_status / parity_matrix / parity_summary behave.
2. **Taxonomy + artifact existence** — every record uses a valid grade and
   names test artifacts that actually exist on disk (no phantom evidence).
3. **No drift** — the committed snapshot equals a fresh regeneration from the
   parity artifacts (the CI drift gate, mirrored as a unit test).
4. **Reconciliation** — the index never grants a verified grade that the
   registry's own ``validation_status`` contradicts in the dangerous
   direction, and known benign divergences stay bounded.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

import statspai as sp
from statspai import parity as parity_mod

REPO_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
#  1. API contract
# --------------------------------------------------------------------------- #
def test_parity_status_bit_exact_function():
    rec = sp.parity_status("regress")
    assert rec["status"] == "bit-exact"
    assert rec["reference"]  # a named reference, not empty
    assert rec["test"]  # at least one backing artifact
    assert "rel_vs_R" in rec["headline"]


def test_parity_status_unverified_is_honest():
    # A registered function with no parity evidence returns an explicit,
    # non-raising unverified record (the honest gap, not a crash).
    # Picked from the index, not named: every estimator named here so far
    # has since acquired evidence and turned this test red.
    unverified = sp.parity_matrix(status="unverified", fmt="records")
    if not unverified:
        pytest.skip("every registered function carries parity evidence")
    rec = sp.parity_status(unverified[0]["function"])
    assert rec["status"] == "unverified"
    assert rec["notes"]


def test_parity_status_unknown_raises():
    with pytest.raises(KeyError):
        sp.parity_status("definitely_not_a_statspai_function_xyz")


def test_parity_matrix_covers_every_registered_function():
    rows = sp.parity_matrix(fmt="records")
    funcs = {r["function"] for r in rows}
    registered = set(sp.list_functions())
    assert funcs == registered
    assert len(rows) == len(registered)


def test_parity_matrix_status_filter():
    rows = sp.parity_matrix(status="bit-exact")
    assert rows  # non-empty
    assert all(r["status"] == "bit-exact" for r in rows)


def test_parity_matrix_rejects_bad_status():
    with pytest.raises(ValueError):
        sp.parity_matrix(status="not-a-grade")


def test_parity_summary_accounting_is_consistent():
    s = sp.parity_summary()
    assert s["total_functions"] == len(sp.list_functions())
    assert sum(s["by_status"].values()) == s["total_functions"]
    assert s["verified"] + s["unverified"] == s["total_functions"]
    assert s["by_status"]["bit-exact"] >= 50


# --------------------------------------------------------------------------- #
#  2. Taxonomy + artifact existence
# --------------------------------------------------------------------------- #
def test_every_record_uses_a_valid_grade():
    for rec in parity_mod._load_index()["records"]:
        assert rec["status"] in parity_mod.TAXONOMY


def test_verified_records_name_existing_artifacts():
    # No phantom evidence: every test path on a verified record must exist.
    missing = []
    for rec in parity_mod._load_index()["records"]:
        if rec["status"] == "unverified":
            continue
        for rel in rec.get("test", []):
            if not (REPO_ROOT / rel).exists():
                missing.append((rec["function"], rel))
    assert not missing, f"parity records cite non-existent artifacts: {missing}"


def test_bit_exact_and_aligned_have_a_named_reference():
    for rec in parity_mod._load_index()["records"]:
        if rec["status"] in {"bit-exact", "aligned"}:
            assert rec["reference"], f"{rec['function']} has no named reference"


# --------------------------------------------------------------------------- #
#  3. Drift gate (snapshot == fresh regeneration)
# --------------------------------------------------------------------------- #
def _load_generator():
    path = REPO_ROOT / "scripts" / "build_parity_index.py"
    spec = importlib.util.spec_from_file_location("build_parity_index", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_snapshot_matches_fresh_regeneration():
    gen = _load_generator()
    fresh, _warnings = gen.build_index()
    committed = parity_mod._load_index()
    fresh_by_fn = {r["function"]: r for r in fresh["records"]}
    committed_by_fn = {r["function"]: r for r in committed["records"]}
    assert set(fresh_by_fn) == set(
        committed_by_fn
    ), "parity snapshot is stale — run: python scripts/build_parity_index.py"
    for fn, rec in fresh_by_fn.items():
        assert (
            rec["status"] == committed_by_fn[fn]["status"]
        ), f"parity status drift for {fn} — regenerate the snapshot"


def test_no_committed_golden_underperforms_its_budget():
    # The generator emits a warning for any module whose committed golden
    # exceeds its own registered tolerance. There must be none.
    gen = _load_generator()
    _index, warnings = gen.build_index()
    budget_violations = [w for w in warnings if "exceeds registered" in w]
    assert not budget_violations, budget_violations


def test_public_parity_doc_is_in_sync():
    gen = _load_generator()
    fresh, _warnings = gen.build_index()
    total = len(sp.list_functions())
    expected = gen.render_parity_doc(fresh, total)
    committed = (REPO_ROOT / "docs" / "parity.md").read_text(encoding="utf-8")
    assert (
        committed == expected
    ), "docs/parity.md is stale — run: python scripts/build_parity_index.py"


# --------------------------------------------------------------------------- #
#  4. Reconciliation with registry validation_status
# --------------------------------------------------------------------------- #
# The registry derives ``validation_status`` from this index via
# ``statspai._parity_taxonomy.validation_tier_for`` (see
# ``registry._apply_validation_evidence``), so the two systems agree by
# construction for every *stable* symbol. The tests below hold that
# construction in place: they fail if someone reintroduces an independent
# tier assignment on either side.
#
# One carve-out is enumerated rather than allowlisted away. The registry tier
# and the evidence grade are orthogonal vocabularies (see the JSS terminology
# table): a function whose *API* is still experimental keeps the experimental
# tier even when its *numbers* are parity-backed, because promoting it would
# promise signature stability the package has not committed to.
_EXPERIMENTAL_WITH_PARITY_EVIDENCE = {
    "did_multiplegt_dyn",
    # 2026-10: known-truth recovery of the corrected coefficient under 15%
    # annotation noise (tests/reference_parity/test_oct2026_second_pass.py).
    # The API stays experimental; the evidence is about the point estimate.
    "llm_annotator_correct",
    # 2026-11: known-truth recovery of a planted effect of 1.0 when the words
    # carry the confounder (raw contrast 1.8), and the documented bias left by
    # hash-bucket collisions (tests/reference_parity/test_oct2026_third_pass.py).
    # The API stays experimental; the evidence is about the point estimate.
    "text_treatment_effect",
}


def _registry_and_index():
    from statspai import registry as R

    sp.list_functions()
    idx = {r["function"]: r["status"] for r in sp.parity_matrix(fmt="records")}
    return R._REGISTRY, idx


def test_validation_status_certified_is_backed_by_index():
    """No tier may claim evidence the index cannot produce an artifact for."""
    reg, idx = _registry_and_index()
    unbacked = sorted(
        fn
        for fn, spec in reg.items()
        if getattr(spec, "validation_status", None) in {"certified", "validated"}
        and idx.get(fn, "unverified") == "unverified"
    )
    assert not unbacked, (
        "validation_status claims certified/validated for functions the parity "
        f"index cannot back with an artifact: {unbacked}"
    )


def test_index_evidence_is_not_understated_by_the_registry():
    """The reverse direction: evidence must not be silently discarded.

    The registry used to under-state 85 functions that hold cross-language
    parity evidence, because its README scan reads one API name per module
    row while a module exercises several. Guarding only the over-claim
    direction let that gap grow unnoticed.
    """
    from statspai._parity_taxonomy import NON_ESTIMATOR_LEAVES, validation_tier_for

    reg, idx = _registry_and_index()
    understated = []
    for fn, status in idx.items():
        spec = reg.get(fn)
        if spec is None or spec.stability != "stable":
            continue
        if fn in NON_ESTIMATOR_LEAVES:
            continue
        expected = validation_tier_for(status)
        if expected == "api_stable":
            continue
        if spec.validation_status != expected:
            understated.append((fn, status, spec.validation_status, expected))
    assert not understated, (
        "the parity index holds evidence the registry tier does not reflect "
        f"(function, grade, tier, expected): {understated}"
    )


def test_non_estimator_leaves_never_carry_a_validation_tier():
    """Dataset loaders and DGP helpers must not read as validated."""
    from statspai._parity_taxonomy import NON_ESTIMATOR_LEAVES

    reg, _ = _registry_and_index()
    marked = sorted(
        fn
        for fn in NON_ESTIMATOR_LEAVES
        if fn in reg
        and getattr(reg[fn], "validation_status", None) in {"certified", "validated"}
    )
    assert not marked, (
        "non-estimator symbols carry a validation tier; they appear in parity "
        f"tests because they build the fixture, not because they were "
        f"compared against anything: {marked}"
    )


def test_registry_index_divergence_is_zero_for_stable_symbols():
    """The headline invariant: one function, one story."""
    from statspai._parity_taxonomy import NON_ESTIMATOR_LEAVES, validation_tier_for

    reg, idx = _registry_and_index()
    diverged = []
    for fn, spec in reg.items():
        if spec.stability != "stable" or fn in NON_ESTIMATOR_LEAVES:
            continue
        expected = validation_tier_for(idx.get(fn, "unverified"))
        if spec.validation_status != expected:
            diverged.append((fn, spec.validation_status, expected))
    assert not diverged, (
        "registry validation_status and the parity index disagree for stable "
        f"symbols (function, registry, expected-from-index): {diverged}"
    )


def test_experimental_parity_carve_out_is_enumerated():
    """Experimental APIs with parity evidence stay listed, not forgotten."""
    reg, idx = _registry_and_index()
    found = {
        fn
        for fn, spec in reg.items()
        if spec.stability == "experimental"
        and idx.get(fn, "unverified") != "unverified"
    }
    assert found == _EXPERIMENTAL_WITH_PARITY_EVIDENCE, (
        "the set of experimental-API-but-parity-backed functions changed; "
        "update _EXPERIMENTAL_WITH_PARITY_EVIDENCE deliberately (promoting "
        f"stability is an API promise, not a bookkeeping fix). Found: {found}"
    )


def test_track_a_aliases_are_all_proven():
    """Every alias credit traces to the pytest that measured it."""
    from statspai._parity_taxonomy import (
        ALIAS_PROOF_TEST,
        REFUTED_ALIASES,
        TRACK_A_ALIASES,
    )

    assert (REPO_ROOT / ALIAS_PROOF_TEST).exists(), (
        f"the alias proof suite {ALIAS_PROOF_TEST} is missing; without it "
        "every alias credit in the index is an unbacked assertion."
    )
    idx = {r["function"]: r for r in sp.parity_matrix(fmt="records")}
    for alias, proof in TRACK_A_ALIASES.items():
        rec = idx.get(alias)
        assert rec is not None, f"alias {alias} carries no index record"
        assert ALIAS_PROOF_TEST in (
            rec.get("test") or []
        ), f"alias {alias} is credited without citing {ALIAS_PROOF_TEST}"
        assert proof.legs, f"alias {alias} registers no measured leg"
    for refuted in REFUTED_ALIASES:
        assert refuted not in TRACK_A_ALIASES, (
            f"{refuted} is recorded as a refuted alias but is back in the "
            "alias table"
        )


def test_wheel_only_tiers_match_the_source_tree():
    """Re-applying the evidence pass from a blank registry is idempotent.

    Tiers and notes come only from the packaged ``_parity_index.json`` (no
    test-tree scan since 1.31.0), so clearing every tier and note and
    re-running the pass must restore the same grades, and no certified
    symbol may come back without an evidence note. That the whole
    ``describe_function`` record is identical in a detached install is
    checked end to end by ``tests/test_registry_install_independence.py``.
    """
    from statspai import registry as R

    R._ensure_full_registry()
    source_tree = {fn: spec.validation_status for fn, spec in R._REGISTRY.items()}
    saved_notes = {fn: list(spec.validation_notes) for fn, spec in R._REGISTRY.items()}
    try:
        R._VALIDATION_EVIDENCE_APPLIED = False
        for spec in R._REGISTRY.values():
            spec.validation_notes.clear()
            spec.validation_status = "api_stable"
        R._apply_validation_evidence()
        wheel_only = {fn: spec.validation_status for fn, spec in R._REGISTRY.items()}
        unnoted = sorted(
            fn
            for fn, spec in R._REGISTRY.items()
            if spec.validation_status == "certified" and not spec.validation_notes
        )
    finally:
        R._VALIDATION_EVIDENCE_APPLIED = False
        for fn, spec in R._REGISTRY.items():
            spec.validation_notes[:] = saved_notes[fn]
            spec.validation_status = source_tree[fn]
        R._VALIDATION_EVIDENCE_APPLIED = True

    drifted = sorted(fn for fn in source_tree if source_tree[fn] != wheel_only[fn])
    assert not drifted, (
        "validation_status differs between an installed wheel and a source "
        f"checkout for: {drifted[:20]}"
    )
    assert (
        not unnoted
    ), f"certified without an evidence note in the wheel-only path: {unnoted[:20]}"


def test_python_reference_rows_are_pinned():
    """Certified rows compared against a Python reference must stay enumerated.

    The manuscript states that every certified symbol links to a named R or
    Stata parity module. Two rows follow CLAUDE.md §5.1's "use the
    implementation the method's authors maintain" rule to a Python package
    instead, so the claim has to name them. If a third appears without the
    prose being updated, that sentence becomes false.
    """
    from statspai._parity_taxonomy import CROSS_LANGUAGE_STATUSES, PYTHON_REFERENCE_ROWS

    idx = {r["function"]: r for r in sp.parity_matrix(fmt="records")}
    python_only = {
        fn
        for fn, rec in idx.items()
        if rec.get("status") in CROSS_LANGUAGE_STATUSES
        and not (set(rec.get("sides") or []) & {"R", "Stata"})
    }
    assert python_only == set(PYTHON_REFERENCE_ROWS), (
        "the set of certified rows without an R/Stata side changed; update "
        "_parity_taxonomy.PYTHON_REFERENCE_ROWS and the manuscript sentence "
        f"that enumerates them. Found: {sorted(python_only)}"
    )


def test_every_certified_row_names_its_reference():
    """No certified grade may rest on an unnamed reference implementation."""
    from statspai import registry as R
    from statspai._parity_taxonomy import CROSS_LANGUAGE_STATUSES

    sp.list_functions()
    idx = {r["function"]: r for r in sp.parity_matrix(fmt="records")}
    unnamed = sorted(
        fn
        for fn, spec in R._REGISTRY.items()
        if spec.validation_status == "certified"
        and not str(idx.get(fn, {}).get("reference") or "").strip()
    )
    assert not unnamed, f"certified without a named reference implementation: {unnamed}"
    graded = sorted(
        fn
        for fn, spec in R._REGISTRY.items()
        if spec.validation_status == "certified"
        and idx.get(fn, {}).get("status") not in CROSS_LANGUAGE_STATUSES
    )
    assert not graded, f"certified without a cross-package parity grade: {graded}"


# --------------------------------------------------------------------------- #
#  4. A cross-language grade must rest on a cross-language comparison
# --------------------------------------------------------------------------- #
def test_every_frozen_cross_language_promotion_is_backed():
    """build_frozen_promotion_records raises on an unbacked R/Stata claim.

    Through 1.27.0, 32 promotions were graded bit-exact against R or Stata on
    closed-form tests that never consulted either. The builder now refuses
    such an entry; this runs it so CI enforces that without regenerating.
    """
    gen = _load_generator()
    records = gen.build_frozen_promotion_records()
    assert records, "no frozen promotions were built"


def test_unbacked_cross_language_promotion_is_refused(tmp_path):
    gen = _load_generator()
    closed_form = tmp_path / "test_closed_form_only.py"
    closed_form.write_text(
        "def test_identity():\n    assert 1 + 1 == 2\n", encoding="utf-8"
    )
    meta = {
        "status": "bit-exact",
        "reference": "an R package said to use the same formula",
        "tolerance": "0",
        "sides": ["py", "R"],
        "test": [str(closed_form)],
        "note": "",
    }
    with pytest.raises(ValueError, match="claims sides"):
        gen._check_external_evidence("fake_fn", meta)
    # the same entry is fine once it says where embedded constants came from
    gen._check_external_evidence("fake_fn", {**meta, "provenance": "captured live"})
    # and an entry may not claim an R side by omitting `sides`
    with pytest.raises(ValueError, match="no 'sides'"):
        gen._check_external_evidence(
            "fake_fn", {k: v for k, v in meta.items() if k != "sides"}
        )


def test_summary_names_a_known_value_reference_without_contradicting_itself():
    """An analytical-only row with a software-computed known value says so.

    It used to render "no external software reference vs <reference>",
    which named a reference in the same breath as denying one.
    """
    with_ref = parity_mod.ParityStatus(
        function="fake_fn",
        status="analytical-only",
        reference="mvtnorm::qmvnorm as the known value",
        tolerance="margin 0.005",
    ).summary()
    assert "no external software reference" not in with_ref
    assert "against mvtnorm::qmvnorm as the known value" in with_ref
    assert "not graded as cross-language parity" in with_ref

    without_ref = parity_mod.ParityStatus(
        function="fake_fn", status="analytical-only"
    ).summary()
    assert "no external software reference" in without_ref


# --------------------------------------------------------------------------- #
#  5. The claim
# --------------------------------------------------------------------------- #


def test_claim_is_counted_from_the_ledgers():
    s = sp.parity_summary()
    claim = s["claim"]
    assert claim["holds"] and claim["open"] == []
    total = s["denominators"]["estimator"]["total"]
    compared = s["estimators_by_reference_language"]["R_or_Stata"]
    for text in (claim["statement"], claim["statement_zh"]):
        for number in (total, compared, total - compared):
            assert f"{number:,}" in text
        assert sp.__version__ in text
    assert claim["as_of"][:4] in claim["statement"]


def _claim(rows, reasons=(), **basis):
    basis = {"searched_on": "2026-12-31", "open": [], **basis}
    return parity_mod.build_claim(rows, basis, dict.fromkeys(reasons, {}))


def test_claim_is_withheld_while_something_is_open():
    done = {"function": "feols", "status": "bit-exact", "sides": ["R"]}
    bare = {"function": "bridge", "status": "analytical-only"}
    assert _claim([done, bare], ["bridge"])["statement"].startswith(
        "As of 31 December 2026, 1 of the 2 estimators"
    )
    # an estimator with neither a comparison nor a reason
    held = _claim([done, bare])
    assert not held["holds"] and held["open"] == ["bridge"]
    assert held["statement"] is None and held["statement_zh"] is None
    # an entry the build found open, and a search that was never dated
    assert _claim([done], open=["ivreg"])["open"] == ["ivreg"]
    assert not _claim([done], searched_on=None)["holds"]
