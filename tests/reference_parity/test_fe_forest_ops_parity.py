"""Reference parity: fixed-effects forest post-fit functions against R.

Fixture ``_fixtures/fe_forest_ops_R.json`` is written by
``_fixtures/_generate_fe_forest_ops_R.R`` (R 4.5.2, fixest 0.14.0,
didimputation 0.5.1, policytree 1.2.4, FNN 1.1.4.1; versions inside the
fixture) from
``_fixtures/fe_forest_ops.csv`` (``_generate_fe_forest_ops_data.py``), a
staggered-adoption panel of 160 units and 8 periods.

Why these can be exact although a forest is random
--------------------------------------------------
For a forest with two-way fixed effects the unbiased per-cell signal is the
imputation score ``Y - alpha_i - gamma_t`` (unit and period effects fitted
on untreated cells), which does not involve the forest. With the groups
supplied and ``variance="bjs"`` nothing below depends on the trees, so a
small forest is fitted once only to have an object to pass.

* ``sp.cate_pretrend_test(groups=)`` vs ``fixest::feols`` on the untreated
  cells with group x lead indicators, unit and period effects (common, and
  period x group), clustered by unit: coefficients, standard errors and the
  two Wald statistics (built in R from fixest's covariance matrix). The
  common-period-effects regression is also compared with Stata 18
  ``xtreg, fe vce(cluster)``.
* ``sp.forest_group_effects(by=, variance="bjs")`` vs
  ``didimputation::did_imputation(wtr=)`` with one weight column per group:
  group ATTs and their standard errors, without and with a time-varying
  covariate in the untreated-outcome model.
* ``sp.forest_policy_tree(n_splits=1)`` vs ``policytree::policy_tree`` on
  the fitting half's imputation scores, priced on the other half by
  ``did_imputation`` with the rule's cells as weights. Depth 1: the split,
  every held-out cell's action, the three values and their standard errors.
  Depth 2: the objective attained and every fitting cell's action (see the
  test for why the tree itself is not unique).
* ``sp.forest_support`` vs ``FNN::knnx.dist`` and base R on the effect
  modifiers: the k-th nearest-neighbour distance of each new row, the
  benchmark quantile (k-th nearest reference row of another unit), their
  ratio, the out-of-range count and the ``supported`` flag. The ``cate`` and
  ``se`` columns are the forest's own predictions and are not compared.

Tolerances
----------
1e-6 relative on estimates and standard errors. StatsPAI solves the two-way
within transformation to 1e-13; fixest stops its fixed-point iterations at
``fixef.tol = 1e-6`` (didimputation does not expose it), which leaves about
1e-8 in the reference's imputed scores (observed gaps: estimates up to 6e-8,
standard errors up to 4e-8). Policy values are compared before the known
cost is subtracted, because a difference of two close numbers would turn the
same absolute gap into a larger relative one.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = Path(__file__).parent / "_fixtures"
_REF = json.loads((_FIX / "fe_forest_ops_R.json").read_text(encoding="utf-8"))
_DF = pd.read_csv(_FIX / "fe_forest_ops.csv")

# fixest's fixef.tol = 1e-6 on the reference side; see the module docstring
REL = 1e-6
COST = 0.2
_LEADS = {("hi", -1): "hi_m1", ("hi", -2): "hi_m2", ("lo", -1): "lo_m1"}
_LEADS[("lo", -2)] = "lo_m2"


@pytest.fixture(scope="module")
def forest():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.causal_forest(
            data=_DF,
            y="y",
            d="d",
            x=["x1", "x2"],
            id="unit",
            time="time",
            fe="twoway",
            n_estimators=40,
            random_state=0,
        )


def test_fixture_versions():
    meta = _REF["meta"]
    assert meta["fixest"] == "0.14.0"
    assert meta["didimputation"] == "0.5.1"
    assert meta["policytree"] == "1.2.4"
    assert meta["n"] == len(_DF) == 1280


def _z():
    return _DF[["z"]].to_numpy()


@pytest.mark.parametrize(
    "key,kwargs",
    [
        ("common", {}),
        ("by_group", {"time_effects": "by_group"}),
        ("common_z", {"covariates": "z"}),
    ],
)
def test_cate_pretrend_test_matches_fixest(forest, key, kwargs):
    ref = _REF["pretrend"][key]
    if kwargs.get("covariates") == "z":
        kwargs = {"covariates": _z()}
    out = sp.cate_pretrend_test(forest, groups=_DF["grp"].to_numpy(), leads=2, **kwargs)
    coef = out["coefficients"]
    assert len(coef) == 4
    for idx, name in _LEADS.items():
        assert coef.loc[idx, "coef"] == pytest.approx(ref["coef"][name], rel=REL)
        # CR1 with fixest's count of parameters: leads (and covariates) plus
        # every period effect, unit effects nested in the clusters left out
        assert coef.loc[idx, "se"] == pytest.approx(ref["se"][name], rel=REL)
    assert out["joint_zero"]["stat"] == pytest.approx(ref["joint_zero"], rel=REL)
    assert out["joint_zero"]["df"] == 4
    assert out["equal_across_groups"]["stat"] == pytest.approx(
        ref["equal_across_groups"], rel=REL
    )
    assert out["equal_across_groups"]["df"] == 2
    assert out["n_obs"] == ref["n_obs"]
    assert out["n_clusters"] == ref["n_clusters"]


def test_cate_pretrend_test_matches_stata_xtreg(forest):
    """Second reference for the common-period-effects regression: Stata 18
    ``xtreg, fe vce(cluster unit)`` with period dummies
    (``_fixtures/_generate_fe_forest_ops_Stata.do``). Its small-sample factor
    counts the same parameters as fixest's: leads, period dummies and the
    constant, unit effects left out."""
    stata = pd.read_csv(_FIX / "fe_forest_ops_Stata.txt", skipinitialspace=True)
    stata = stata.set_index("name")
    assert stata.loc["stata_version", "coef"] == 18
    out = sp.cate_pretrend_test(forest, groups=_DF["grp"].to_numpy(), leads=2)
    coef = out["coefficients"]
    for idx, name in _LEADS.items():
        assert coef.loc[idx, "coef"] == pytest.approx(stata.loc[name, "coef"], rel=REL)
        assert coef.loc[idx, "se"] == pytest.approx(stata.loc[name, "se"], rel=REL)
    assert out["n_obs"] == stata.loc["N", "coef"]
    assert out["n_clusters"] == stata.loc["N", "se"]


@pytest.mark.parametrize("key", ["none", "z"])
def test_forest_group_effects_matches_did_imputation(forest, key):
    ref = _REF["group_att"][key]
    kwargs = {"covariates": _z()} if key == "z" else {}
    out = sp.forest_group_effects(
        forest, by=_DF["grp"].to_numpy(), variance="bjs", **kwargs
    )
    for label in ("hi", "lo"):
        assert int(out.loc[label, "n_rows"]) == _REF["group_att"]["n_rows"][label]
        assert out.loc[label, "estimate"] == pytest.approx(
            ref[f"w_{label}"]["estimate"], rel=REL
        )
        assert out.loc[label, "se"] == pytest.approx(ref[f"w_{label}"]["se"], rel=REL)
    pooled = sp.forest_group_effects(forest, variance="bjs", **kwargs)
    assert pooled["estimate"].iloc[0] == pytest.approx(
        ref["w_all"]["estimate"], rel=REL
    )
    assert pooled["se"].iloc[0] == pytest.approx(ref["w_all"]["se"], rel=REL)


def _policy_tree(forest, depth):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # n_splits=1 reports one draw
        return sp.forest_policy_tree(
            forest, depth=depth, n_splits=1, random_state=3, cost=COST
        )


def test_forest_policy_tree_depth_one_matches_policytree_and_did_imputation(forest):
    ref = _REF["policy"]["depth1"]
    out = _policy_tree(forest, 1)
    # the split travels in the CSV (`train`); these counts fail if the
    # function's unit split stops being that one
    assert out["n_cells_fitted"] == ref["n_cells_fitted"]
    assert out["n_cells_priced"] == ref["n_cells_priced"]
    assert out["diagnostics"]["min_leaf_size"] == ref["min_leaf_size"]
    root = ref["nodes"][0]
    assert out["policy_covariates"][out["tree"]["feature"]] == root["variable"]
    assert out["tree"]["threshold"] == root["value"]
    np.testing.assert_array_equal(out["policy"], ref["policy"])
    share = ref["share_treated"]
    assert out["share_treated"] == pytest.approx(share, rel=1e-12)

    # did_imputation reports the mean effect over the weighted cells; the
    # value per treated cell is that mean times the share of cells, less the
    # cost of the cells the rule treats.
    def uncosted(block, cost_share):
        return out[block]["estimate"] + COST * cost_share

    policy, everyone, withheld = (
        ref["att_policy_cells"],
        ref["att_all_cells"],
        ref["att_withheld_cells"],
    )
    assert uncosted("value", share) == pytest.approx(
        share * policy["estimate"], rel=REL
    )
    assert out["value"]["se"] == pytest.approx(share * policy["se"], rel=REL)
    assert uncosted("value_treat_all", 1.0) == pytest.approx(
        everyone["estimate"], rel=REL
    )
    assert out["value_treat_all"]["se"] == pytest.approx(everyone["se"], rel=REL)
    # gain over treating every cell = minus the effect on the withheld cells
    assert uncosted("gain_over_treat_all", share - 1.0) == pytest.approx(
        -(1.0 - share) * withheld["estimate"], rel=REL
    )
    assert out["gain_over_treat_all"]["se"] == pytest.approx(
        (1.0 - share) * withheld["se"], rel=REL
    )


def _apply(tree, x):
    if tree["type"] == "leaf":
        return np.full(len(x), tree["action"], dtype=int)
    left = x[:, tree["feature"]] <= tree["threshold"]
    out = np.empty(len(x), dtype=int)
    out[left] = _apply(tree["left"], x[left])
    out[~left] = _apply(tree["right"], x[~left])
    return out


def _treat_leaves(tree):
    if tree["type"] == "leaf":
        return [tree] if tree["action"] == 1 else []
    return _treat_leaves(tree["left"]) + _treat_leaves(tree["right"])


def test_forest_policy_tree_depth_two_attains_policytree_optimum(forest):
    """The optimum is shared; the tree that represents it is not unique.

    On the fitting half policytree roots the tree at ``x2 <= 0.328757`` and
    StatsPAI at ``x2 <= 0.173255``, with the same two child splits. Every
    fitting cell gets the same action under both and the objective is the
    same, so both are exact maximisers; cells between the two thresholds
    are only told apart out of sample. What is unique is asserted: the
    objective and the fitted actions.
    """
    ref = _REF["policy"]["depth2"]
    out = _policy_tree(forest, 2)
    assert out["n_cells_fitted"] == ref["n_cells_fitted"]
    reward = sum(leaf["n"] * leaf["value"] for leaf in _treat_leaves(out["tree"]))
    assert reward == pytest.approx(ref["reward_fit"], rel=REL)
    fit_cells = _DF[(_DF["train"] == 1) & (_DF["d"] == 1)]
    actions = _apply(out["tree"], fit_cells[["x1", "x2"]].to_numpy())
    np.testing.assert_array_equal(actions, ref["policy_fit"])
    # treating every cell is priced on the same cells whatever the rule
    assert out["value_treat_all"]["estimate"] + COST == pytest.approx(
        ref["att_all_cells"]["estimate"], rel=REL
    )
    assert out["value_treat_all"]["se"] == pytest.approx(
        ref["att_all_cells"]["se"], rel=REL
    )


def test_forest_support_matches_fnn_distances(forest):
    ref = _REF["support"]
    new = _DF[(_DF["cohort"] == 0) & (_DF["time"] == 2001)][["x1", "x2"]]
    out = sp.forest_support(forest, new, k=ref["k"], quantile=ref["quantile"])
    summary = out.attrs["summary"]
    assert len(out) == ref["n_new"]
    assert summary["n_reference_rows"] == ref["n_reference_rows"]
    # Euclidean distances on standardised columns: square roots of sums of
    # a few products, 1e-12 relative (observed 1e-15)
    assert summary["knn_cutoff"] == pytest.approx(ref["knn_cutoff"], rel=1e-12)
    np.testing.assert_allclose(out["knn_distance"], ref["knn_distance"], rtol=1e-12)
    np.testing.assert_allclose(out["knn_ratio"], ref["knn_ratio"], rtol=1e-12)
    np.testing.assert_array_equal(out["n_outside_range"], ref["n_outside_range"])
    # no ratio sits on the threshold, so the flag is unambiguous
    assert np.min(np.abs(np.asarray(ref["knn_ratio"]) - 1.0)) > 1e-6
    np.testing.assert_array_equal(out["supported"], ref["supported"])
    assert summary["share_supported"] == pytest.approx(
        np.mean(ref["supported"]), rel=1e-12
    )
