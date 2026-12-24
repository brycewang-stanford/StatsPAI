"""New functions and options agree with R / Stata, or show why they cannot.

The gate is ``test_every_new_function_is_accepted``. The rest shows that it
refuses what it should, on a real card for ``sp.cohen_kappa``, which R and
Stata both compute. The standard is docs/dev/handbook/parity_acceptance.md.
"""

from __future__ import annotations

import copy

import pytest

accept = pytest.importorskip(
    "scripts.parity_acceptance", reason="needs a source checkout"
)
build = pytest.importorskip("scripts.build_parity_index")
probe = pytest.importorskip("scripts._parity_probe")

FIX = "tests/reference_parity/_fixtures/"
FILE = "tests/reference_parity/test_parts_m1_misc_parity.py::"
VCD = FILE + "test_kappa_standard_error_and_interval_match_vcd"
KAP = FILE + "test_kappa_null_z_matches_stata_kap"
KAPPA = {
    "programs": {
        "R": {
            "status": "compared",
            "reference": "vcd::Kappa",
            "version": "vcd 1.4-13",
            "evidence": [VCD],
            "fixtures": [FIX + "parts_m1_misc_R.json"],
            "generator": FIX + "_generate_parts_m1_misc.R",
        },
        "Stata": {
            "status": "compared",
            "reference": "kap",
            "version": "18 MP",
            "evidence": [KAP],
            "fixtures": [FIX + "parts_m1_misc_Stata.csv"],
            "generator": FIX + "_generate_parts_m1_misc.do",
        },
    },
    "quantities": {
        "estimate": VCD,
        "std_error": VCD,
        "interval": VCD,
        "p_value": "none: the tests compare z, of which it is a fixed function",
    },
    "options_not_compared": {"alpha": "only scales the interval compared at 0.05"},
}
NOT_FOUND = {
    "R": {"status": "no_reference", "searched": "CRAN: none. GitHub: none."},
    "Stata": {"status": "no_reference", "searched": "ssc describe r(601); search: 0"},
}


@pytest.fixture(scope="module")
def measured():
    """The card's evidence, actually run."""
    return accept.measure("cohen_kappa", KAPPA)


@pytest.fixture()
def card(measured):
    return {**copy.deepcopy(KAPPA), "measured": copy.deepcopy(measured)}


def problems(card):
    return " | ".join(accept.check_card("cohen_kappa", card))


def test_every_new_function_is_accepted():
    failed = accept.gaps()
    assert failed == {}, "\n".join(
        f"{name}: {why}" for name, whys in failed.items() for why in whys
    )


def test_a_function_that_agrees_is_accepted(card):
    assert problems(card) == ""


def test_the_list_of_older_functions_is_closed(tmp_path, monkeypatch):
    longer = tmp_path / "list.txt"
    longer.write_bytes(accept.BASELINE.read_bytes() + b"my_new_estimator\n")
    monkeypatch.setattr(accept, "BASELINE", longer)
    with pytest.raises(ValueError, match="needs a card"):
        accept.baseline()


def test_a_function_without_a_card_is_refused(monkeypatch):
    monkeypatch.setattr(accept, "baseline", lambda: set())
    assert "no acceptance card" in accept.gaps(["cohen_kappa"])["cohen_kappa"][0]


def test_a_gap_above_the_target_is_refused(card):
    (node,) = [k for k in card["measured"]["tests"] if k.startswith(KAP + "[linear")]
    card["measured"]["tests"][node]["worst"] = 2e-6
    assert "off by 2.0e-06" in problems(card)


def test_a_skipped_comparison_is_refused(card):
    for rec in card["measured"]["tests"].values():
        rec["outcome"] = "skipped"
    assert "did not pass" in problems(card)


def test_an_option_nobody_compared_is_refused(card):
    card["options_not_compared"] = {}
    assert "['alpha']" in problems(card)


def test_each_choice_of_an_option_needs_its_own_comparison():
    params = {
        "vce": {"default": "iid", "required": False, "choices": ["iid", "hc1"]},
        "center": {"default": True, "required": False, "choices": [True, False]},
        "bw": {"default": None, "required": False, "choices": []},
        "y": {"default": None, "required": True, "choices": []},
    }
    missing = accept.uncovered_options(params, [{"y": "'y'"}], {})
    assert missing == ["vce=hc1", "center=False", "bw"]
    calls = [{"vce": "'hc1'", "bw": "0.3"}, {"center": "False"}]
    assert accept.uncovered_options(params, calls, {}) == []


def test_a_changed_reference_must_be_measured_again(card):
    card["measured"]["inputs"][FIX + "parts_m1_misc_R.json"] = "0" * 64
    assert "changed since it was measured" in problems(card)


def test_a_reference_no_test_reads_is_refused(card):
    card["measured"]["unread"] = ["tests/other_R.json"]
    assert "no evidence test reads" in problems(card)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"status": "blocked"}, "expected one of"),
        ({"status": "no_reference", "searched": ""}, "'searched' is empty"),
        ({"status": "no_reference", "searched": "none known"}, "what cran returned"),
        ({"status": "waived", "reason": "hard"}, "'approved_by' is empty"),
        ({"status": "stochastic", "reason": "random"}, "takes no seed"),
        ({"generator": FIX + "epi_extra_R.json"}, "not a R script"),
        ({"version": "TODO"}, "'version' is empty"),
        (
            {"exceptions": [{"quantity": "se", "kind": "close", "reason": "x"}]},
            "kind 'close'",
        ),
        (
            {
                "exceptions": [
                    {
                        "quantity": "se",
                        "kind": "convention",
                        "reason": "ddof",
                        "evidence": VCD,
                    }
                ]
            },
            "no 'switch'",
        ),
    ],
)
def test_an_excuse_that_shows_nothing_is_refused(card, change, message):
    card["programs"]["R"].update(change)
    assert message in problems(card)


def test_a_missing_standard_error_is_refused(card):
    del card["quantities"]["std_error"]
    assert "quantities.std_error" in problems(card)


def test_no_reference_still_needs_a_known_answer(card):
    assert "known_truth" in problems({**card, "programs": NOT_FOUND})


def test_an_estimator_cannot_be_called_not_numeric():
    assert "counts it as an estimator" in problems({"not_numeric": "a helper"})


def test_the_probe_measures_the_real_gap(monkeypatch):
    monkeypatch.setattr(probe, "STATE", {"node": "t", "phase": "call"})
    monkeypatch.setattr(probe, "TESTS", {})
    probe._record([1.0, 2.0002], [1.0, 2.0])
    assert probe.TESTS["t"]["n"] == 2
    assert probe.TESTS["t"]["worst"] == pytest.approx(1e-4, rel=1e-8)


def test_checks_that_hide_a_gap_are_found():
    import ast

    src = "def test_x():\n    assert abs(a - b) < 1e-3\n    assert np.isclose(a, b)\n"
    assert len(accept._loose_checks(ast.parse(src))) == 2
    fine = "def test_x():\n    assert_allclose(a, b, rtol=1e-9)\n    assert g < 1e-7\n"
    assert accept._loose_checks(ast.parse(fine)) == []


def test_the_index_reads_the_card(card):
    both = accept.ledger_entries({"cohen_kappa": card})
    assert both["promotions"]["cohen_kappa"]["status"] == "bit-exact"
    assert both["promotions"]["cohen_kappa"]["sides"] == ["py", "R", "Stata"]
    build._check_external_evidence("cohen_kappa", both["promotions"]["cohen_kappa"])

    card["programs"]["Stata"] = NOT_FOUND["Stata"]
    one = accept.ledger_entries({"cohen_kappa": card})
    assert one["promotions"]["cohen_kappa"]["sides"] == ["py", "R"]
    assert set(one["second_side"]["cohen_kappa"]) <= build._SECOND_SIDE_FIELDS

    none = {"programs": NOT_FOUND, "known_truth": [VCD]}
    entry = accept.ledger_entries({"cohen_kappa": none})["ceiling"]["cohen_kappa"]
    assert entry["kind"] in build.CEILING_KINDS
    assert set(entry) <= set(build._CEILING_REQUIRED + build._CEILING_OPTIONAL)


def test_a_card_and_a_ledger_entry_cannot_disagree(card, monkeypatch):
    monkeypatch.setattr(
        build.acceptance, "new_function_cards", lambda: {"cohen_kappa": card}
    )
    with pytest.raises(ValueError, match="have an acceptance card"):
        build._add_cards("promotions", {"cohen_kappa": {}})


def _without(monkeypatch, *known):
    """``cohen_kappa`` as if only the arguments ``known`` predated the standard."""
    now = accept._parameters("cohen_kappa")
    before = {p: [repr(c) for c in now[p]["choices"]] for p in known}
    monkeypatch.setattr(accept, "_old_options", lambda: {"cohen_kappa": before})


OLD = ("rater_a", "rater_b", "alpha")


def test_the_list_of_older_options_is_closed(tmp_path, monkeypatch):
    longer = tmp_path / "list.txt"
    longer.write_bytes(accept.OLD_OPTIONS.read_bytes() + b"regress\tmine\n")
    monkeypatch.setattr(accept, "OLD_OPTIONS", longer)
    accept._old_options.cache_clear()
    with pytest.raises(ValueError, match="needs a card"):
        accept._old_options()
    accept._old_options.cache_clear()


def test_a_new_option_of_an_older_function_needs_a_card(monkeypatch):
    _without(monkeypatch, *OLD, "weights")
    (why,) = accept.gaps(["cohen_kappa"])["cohen_kappa"]
    assert "new options ['test_se=null', 'test_se=asymptotic']" in why


def test_a_new_option_is_accepted_once_compared(card, monkeypatch):
    # alpha is older, so the card does not have to speak for it
    card["options_not_compared"] = {}
    _without(monkeypatch, *OLD)
    monkeypatch.setattr(accept, "load_cards", lambda: {"cohen_kappa": card})
    assert set(accept.new_options("cohen_kappa")) == {"weights", "test_se"}
    assert accept.gaps(["cohen_kappa"]) == {}
    for call in card["measured"]["calls"]:
        call.pop("test_se", None)
    assert "['test_se=asymptotic']" in accept.gaps(["cohen_kappa"])["cohen_kappa"][0]


def test_a_new_choice_of_an_older_argument_counts(monkeypatch):
    now = {
        "vce": {"default": "iid", "required": False, "choices": ["iid", "hc9"]},
        "kernel": {"default": "tri", "required": False, "choices": ["tri", "uni"]},
    }
    monkeypatch.setattr(accept, "_parameters", lambda name: now)
    before = {"f": {"vce": ["'iid'"], "kernel": ["'tri'", "'uni'"]}}
    monkeypatch.setattr(accept, "_old_options", lambda: before)
    assert accept._listed(accept.new_options("f")) == ["vce=hc9"]


def test_choices_the_schema_does_not_list_are_read():
    # a bandwidth is also a number, so the schema can list no choices
    bandwidth = accept._parameters("npregress")["bandwidth"]
    assert not bandwidth["listed"]
    assert {"cv", "aicc", "rot"} <= set(bandwidth["choices"])
    # stated only by the code, and written down in _enum_seeds.ACCEPTS
    assert "hc0" in accept._parameters("truncreg")["robust"]["choices"]
    assert accept._parameters("lp_did")["vce"]["choices"] == ["cluster <column>"]
    assert accept._used("cluster <column>", {"'cluster state'"})
    assert not accept._used("cluster <column>", {"'robust'"})


def test_documentation_and_code_are_both_read():
    doc = "x : str\n    ``'a'`` or ``'b'``.\n\ny, z : float\n    Not 'c d e'.\n"
    entries = accept._doc_entries(doc)
    assert [w for _, w in accept._QUOTED.findall(entries["x"])] == ["a", "b"]
    assert entries["y"] == entries["z"]
    assert accept._QUOTED.findall(entries["z"]) == []

    def helper(mode):
        return mode in ("fast", "exact")

    assert accept._compared_literals(helper)["mode"] == {"fast", "exact"}


def test_an_excused_option_needs_a_reason(monkeypatch):
    _without(monkeypatch, *OLD, "weights")
    options = accept.new_options("cohen_kappa")
    excuse = {"options_not_compared": {"test_se": "prints progress only"}}
    assert accept.check_card("cohen_kappa", excuse, options) == []
    excuse["options_not_compared"]["test_se"] = "TODO"
    assert "no reason" in accept.check_card("cohen_kappa", excuse, options)[0]


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(accept.load_cards()) or [None])
def test_the_measurements_still_hold(name):
    """Nightly: run every card's evidence again on the current code."""
    if name is None:
        pytest.skip("no function has been added since the standard took effect")
    card = accept.load_cards()[name]
    if not accept._evidence_ids(card):
        pytest.skip("the card compares nothing")
    card["measured"] = accept.measure(name, card)
    options = accept.new_options(name) if name in accept.baseline() else None
    assert accept.check_card(name, card, options) == []
