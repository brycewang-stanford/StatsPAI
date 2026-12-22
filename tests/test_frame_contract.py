"""Results do not depend on how the data frame is laid out.

The example on the card of every function is run again with the same data in
another frame (see ``tests/_frame_scan.py``): other index labels, labels that
repeat, a few missing values under labels that repeat, two columns the call
does not name, the columns in another order, the rows in another order. No
number may change and the frame that was passed must not be changed.

A function that fails here selects rows by label, reads a column it was not
given, or depends on the order of the rows. ``docs/dev/handbook/
cross_cutting.md`` says how to write it. ``EXEMPT`` is for functions whose
answer must move, with the reason; it names what moves, so the other changes
are still checked.
"""

from __future__ import annotations

import functools
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from tests._frame_scan import CHANGES, examples, scan

KINDS = (*CHANGES, "dropped", "input")

# (what moves, why it must, who)
GROUPS: Tuple[Tuple[Tuple[str, ...], str, str], ...] = (
    (
        ("extra", "columns"),
        "every column of the frame is a variable of the model",
        "bayes_dfm bayes_mvn_mixture bayes_scale_usage bvar causal_discovery "
        "dynotears entropy_pooling factor factor_importance golem "
        "johansen_lrtest lingam notears_mlp pca pca_impute resit sktest "
        "split_data stvar support_points topic_model ts_features tvar tvecm "
        "tvp_var tvp_var_sv varma",
    ),
    (
        ("extra",),
        "every column of the frame is a variable, or a default covariate",
        "bootstrap_edges clone_censor_weight design_aberration fci ges hclust "
        "hill_climb kmeans mmhc mmpc recommend reshape tvecm_test varsoc",
    ),
    (
        ("columns",),
        "the order of the columns numbers the exposures or the factors",
        "factorial_effects mr_bma mr_multivariable",
    ),
    (
        ("rows",),
        "the rows are read in the order of time",
        "ardl bayes_dfm bayes_recurrent bayes_vecm bvar chow_test cointreg "
        "corrgram cusum_test dlm dynotears engle_granger glarma johansen "
        "johansen_lrtest local_projections lpcmci marginal_policy_effect "
        "mdp_policy_value mgarch midas msprt pcmci phillips_ouliaris prais "
        "reg_var_errors rolling structural_break stvar switchback ts_features "
        "tvar tvecm tvecm_test tvp_var tvp_var_sv unitroot var varma varsoc vec",
    ),
    (
        ("rows",),
        "folds, resamples or chains are drawn by row number",
        "auto_cate balance_vs_randomization bayes_method_comparison "
        "bayes_principal_strat cohort_anchored_event_study compare_metalearners "
        "conformal conformal_ite "
        "did_misclassified dml dml_model_averaging metalearner "
        "partial_identification policy_tree rd_boost refute romano_wolf "
        "shrinkage split_data xlearner",
    ),
    (
        ("rows",),
        "the result lists rows or units in the order of the data",
        "ebalance match_distance nppanel synth_donor_sensitivity synth_loo "
        "synth_sensitivity tighten_blocks trimming two_criteria_match",
    ),
    (
        ("rows",),
        "the example passes a fit, weights or a matrix in the old row order",
        "bal_tab conley conley_sensitivity cr2_se iv_wild_bootstrap "
        "jackknife_se lm_tests moulton score_test spautolm twoway_cluster "
        "wild_cluster_boot",
    ),
    (
        ("rows",),
        "several solutions are equally good, or the maximum is flat",
        "biprobit cardinality_match factorial_effects full_match lcsf local_gp "
        "metafrontier notears psmatch2",
    ),
    (
        ("labels",),
        "ties are broken by the index label, documented in MIGRATION.md",
        "psmatch2",
    ),
    (
        ("labels", "repeated"),
        "the labels name the units of the result, or find the rows of a fit",
        "match_distance score_test",
    ),
    (
        ("repeated",),
        "the index is the time of the series, so a repeat is refused",
        "ardl",
    ),
    (
        ("repeated", "dropped"),
        "residuals come back under the index of the data; a repeat is refused",
        "panel_lm_test pcdtest pggls xtmg xtrc",
    ),
)

EXEMPT: Dict[str, Tuple[str, ...]] = {}
for _kinds, _why, _names in GROUPS:
    for _name in _names.split():
        EXEMPT[_name] = EXEMPT.get(_name, ()) + _kinds

#: a minute or more for one run; checked by hand after a change
SLOW = frozenset(
    {
        "bcf_factor_exposure",
        "bcf_longitudinal",
        "bcf_ordinal",
        "cohort_anchored_event_study",
        "compare_metalearners",
        "did_workflow",
    }
)


@functools.lru_cache(maxsize=1)
def _examples() -> Dict[str, str]:
    return examples()


@pytest.mark.parametrize("name", sorted(set(_examples()) - SLOW))
def test_an_example_in_another_frame(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # some examples write a table or a figure
    found = scan(name, _examples()[name])
    if found is None:
        pytest.skip("the example does not pass one data frame")
    left = [str(c) for c in found if c.what not in EXEMPT.get(name, ())]
    assert not left, f"sp.{name} depends on the frame:\n" + "\n".join(left[:12])


def test_exemptions_name_functions_and_changes():
    assert set(EXEMPT) | SLOW <= set(_examples())
    for kinds, why, names in GROUPS:
        assert set(kinds) <= set(KINDS)
        assert len(why) > 20
        assert names.split() == sorted(set(names.split())), why


# ------------------------------------------------------ the scanner itself
EXAMPLE = """
rng = np.random.default_rng(0)
df = pd.DataFrame(rng.normal(size=(60, 2)), columns=["y", "x"])
sp._probe(df, "y", "x")
"""


def _ols(df: pd.DataFrame, y: str, x: str) -> Dict[str, Any]:
    d = df[[y, x]].dropna()
    return {"b": float(np.cov(d[y], d[x])[0, 1] / d[x].var())}


def _by_label(df: pd.DataFrame, y: str, x: str) -> Dict[str, Any]:
    a, b = df[y].dropna(), df[x].dropna()
    both = a.index.intersection(b.index)
    return _ols(pd.DataFrame({y: a.loc[both].values, x: b.loc[both].values}), y, x)


def _drops_too_much(df: pd.DataFrame, y: str, x: str) -> Dict[str, Any]:
    return {"n": float(len(df.dropna()))}


def _adds_a_column(df: pd.DataFrame, y: str, x: str) -> Dict[str, Any]:
    df["fitted"] = 0.0
    return _ols(df, y, x)


def _row_order(df: pd.DataFrame, y: str, x: str) -> Dict[str, Any]:
    return {"rho": float(df[y].autocorr())}


@pytest.mark.parametrize(
    "function, kinds",
    [
        (_ols, set()),
        (_by_label, {"dropped"}),
        (_drops_too_much, {"extra"}),
        (_adds_a_column, {"input"}),
        (_row_order, {"rows"}),
    ],
)
def test_the_scan_finds_what_it_is_there_to_find(function, kinds, monkeypatch):
    monkeypatch.setattr(sp, "_probe", function, raising=False)
    found = scan("_probe", EXAMPLE)
    assert found is not None and {c.what for c in found} == kinds


@pytest.mark.parametrize("name", ["regress", "did", "rdrobust", "synth", "ivreg"])
def test_the_scan_reads_the_main_estimators(name):
    """An example the scan cannot rearrange would pass without being checked."""
    assert scan(name, _examples()[name]) is not None
