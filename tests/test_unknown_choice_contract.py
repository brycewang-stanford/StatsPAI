"""A misspelt choice is refused, not computed as another choice.

``sp.bauer_sinning(model="Logit")`` returned the probit decomposition, and
``sp.rdmc(pooling="mean")`` the equal-weight one: the option was compared with
one value and everything else fell through to ``else``. The example on the card
of every function is run once per enumerated option with a value that does not
exist. The call must raise, or a warning must name the value.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import inspect
import io
import warnings
from typing import Dict, List, Tuple

import pytest

import statspai as sp
from statspai._input_validation import require_choice
from statspai.exceptions import MethodIncompatibility
from tests._frame_scan import _call
from tests._units_scan import _first_call, examples

UNKNOWN = "zz_unknown"

FREE = "free text for the language model; the listed domains have built-in priors"
INERT = "checked when it is used; the example runs in a mode that does not use it"

#: (function, argument) -> why the example runs with an unknown value
EXEMPT: Dict[Tuple[str, str], str] = {
    ("bma", "search"): INERT,
    ("collapse", "weight_type"): INERT,
    ("conley_sensitivity", "method"): INERT,
    ("did", "se_method"): INERT,
    ("eregress", "endogenous_kind"): INERT,
    ("garch", "variance_form"): INERT,
    ("hdfe_ols", "conley_kernel"): INERT,
    ("hdfe_ols", "conley_time_kernel"): INERT,
    ("hypotheses", "joint_test"): INERT,
    ("llm_sensitivity_priors", "domain"): FREE,
    ("llm_unobserved_confounders", "domain"): FREE,
    ("lprobust", "bwselect"): INERT,
    ("mediate_ipw", "confounder_model"): INERT,
    ("mediate_ipw", "mediator_model"): INERT,
    ("npiv_cf", "kernel"): INERT,
    ("panel_logit", "intmethod"): INERT,
    ("periodogram", "window"): INERT,
    ("reconcile", "proportions"): INERT,
    ("stacked_did", "own_overlap"): INERT,
    ("svyglm", "subpop_df"): INERT,
    ("svymean", "subpop_df"): INERT,
    ("svytotal", "subpop_df"): INERT,
    ("tvp_var", "sigma_update"): INERT,
    ("weightit", "dist"): INERT,
}

#: Longer than a minute on the example of the card, or no example of its own.
SLOW = frozenset(
    {
        "bcf_factor_exposure",
        "bcf_longitudinal",
        "bcf_ordinal",
        "did_workflow",
        "synth_report",
        "synth_report_to_file",
    }
)


def _choices(name: str) -> List[str]:
    """Arguments whose schema lists strings only."""
    try:
        known = inspect.signature(getattr(sp, name)).parameters
        schema = sp.function_schema(name)["parameters"]["properties"]
    except (TypeError, ValueError, KeyError):
        return []
    return [
        a
        for a, v in schema.items()
        if a in known
        and all(isinstance(c, (str, type(None))) for c in v.get("enum", [0]))
    ]


@functools.lru_cache(maxsize=1)
def _examples() -> Dict[str, str]:
    return {n: e for n, e in examples().items() if _choices(n) and n not in SLOW}


@pytest.mark.parametrize("name", sorted(_examples()))
def test_an_unknown_choice_is_refused(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        bound = _first_call(name, _examples()[name])
    if bound is None:
        pytest.skip("the example cannot be repeated with other arguments")
    silent = []
    for argument in _choices(name):
        if (name, argument) in EXEMPT:
            continue
        args = copy.deepcopy(bound)
        args[argument] = UNKNOWN
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    _call(name, args)
            except Exception:  # noqa: BLE001 - any refusal will do
                continue
        if not any(UNKNOWN in str(w.message) for w in caught):
            silent.append(argument)
    assert not silent, f"sp.{name} takes any value of {silent} without a word"


def test_exemptions_name_an_option_and_a_reason():
    for (name, argument), why in EXEMPT.items():
        assert argument in _choices(name), (name, argument)
        assert len(why) > 20


def test_require_choice_names_the_values():
    require_choice(None, ("a", None), argument="kind", function="f")
    require_choice("a", ("a", "b"), argument="kind", function="f")
    with pytest.raises(MethodIncompatibility, match=r"f: kind must be one of 'a', 'b'"):
        require_choice("A", ("a", "b"), argument="kind", function="f")


def test_a_capital_letter_does_not_select_the_other_model():
    kw = dict(y="union", group="female", x=["education"])
    with pytest.raises(MethodIncompatibility, match="model must be one of 'logit'"):
        sp.bauer_sinning(sp.cps_wage(), model="Logit", **kw)


@pytest.mark.parametrize("name", ["DID", "difference-in-differences", "Event study"])
def test_a_design_name_is_read_in_any_spelling(name):
    """``sp.causal(design="DID")`` fitted OLS on a staggered panel."""
    df = sp.dgp_did(n_units=60, n_periods=6)
    kw = dict(y="y", treatment="treated", time="time", id="unit")
    want = sp.recommend(df, design="did", **kw).recommendations
    got = sp.recommend(df, design=name, **kw).recommendations
    assert [r["function"] for r in got] == [r["function"] for r in want]
    assert want[0]["function"] == "callaway_santanna"
    assert sp.causal(df, design=name, **kw).design == "did"


@pytest.mark.parametrize("entry", ["recommend", "causal", "check_identification"])
def test_an_unknown_design_is_refused(entry):
    df = sp.dgp_did(n_units=60, n_periods=6)
    with pytest.raises(MethodIncompatibility, match="design must be one of 'rct'"):
        getattr(sp, entry)(df, y="y", treatment="treated", design="nonsense")
