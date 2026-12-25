"""Option values of the decompositions.

* ``sp.ffl_decompose(stat=...)`` for the standard deviation, the variance of
  logs, both Theil indices and Atkinson's index: SSC ``oaxaca_rif, rwlogit()``.
* ``sp.kitagawa_decompose(normalize=)``: SSC ``oaxaca`` on cell indicators with
  the weight on either group, or half on each.
* ``sp.rif_decomposition(quantile_convention=)``: RIF regressions by group from
  R ``rifreg`` and ``dineq``.
* ``sp.gelbach(var_of_interest=)``: ``lm()`` coefficients in R.  Its standard
  errors and ``sp.bauer_sinning(reference=1)`` are tied to the calls compared
  with ``b1x2`` and ``mvdcmp`` elsewhere by swapping roles.

Generators: ``_fixtures/_generate_option_values_decomp_{Stata.do,R.R}``.
"""

from __future__ import annotations

import json
import pathlib
from functools import lru_cache
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest

import statspai as sp

_FIX = pathlib.Path(__file__).parent / "_fixtures"
RTOL = 1e-6
X = ["education", "experience", "tenure"]


@lru_cache(maxsize=None)
def _stata() -> pd.Series:
    table = pd.read_csv(
        _FIX / "option_values_decomp_Stata.csv", encoding="utf-8", skipinitialspace=True
    )
    return table.set_index(["key", "name"])["b"]


@lru_cache(maxsize=None)
def _r() -> Dict[str, Any]:
    path = _FIX / "option_values_decomp_R.json"
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def _cps() -> pd.DataFrame:
    d = pd.read_csv(_FIX / "decomp_cps.csv", encoding="utf-8")
    d["wage"] = np.exp(d["log_wage"] / 2)
    d["cell"] = 1 + (d["education"] > 12).astype(int) + (d["education"] > 15)
    d["high"] = (d["log_wage"] > 2.5).astype(float)
    d["male"] = 1 - d["female"]
    return d


@pytest.mark.parametrize("reference", [0, 1])
@pytest.mark.parametrize(
    "stat", ["std", "log_var", "theil_l", "theil_t", "atkinson", "gini", "mean"]
)
def test_reweighted_decomposition_of_every_statistic(stat: str, reference: int) -> None:
    ref = _stata()[f"{stat}_wgt{reference}"]
    fit = sp.ffl_decompose(
        _cps(),
        "wage",
        "female",
        X,
        stat=stat,
        reference=reference,
        trim=0.0,
        inference="none",
    )
    for ours, theirs in (
        (fit.gap, "Overall:tdifference"),
        (fit.composition, "explained:p_explained"),
        (fit.spec_error, "explained:specif_err"),
        (fit.reweight_error, "unexplained:rwg_error"),
        (fit.structure, "unexplained:p_unexplained"),
    ):
        np.testing.assert_allclose(ours, ref[theirs], rtol=RTOL)


@pytest.mark.parametrize(
    "normalize,key", [("b", "cells_w1"), ("a", "cells_w0"), ("symmetric", "cells_half")]
)
def test_kitagawa_normalisations(normalize: str, key: str) -> None:
    """``'a'`` takes the rates of B for the composition effect, and so on."""
    ref = _stata()[key]
    fit = sp.kitagawa_decompose(
        _cps(), rate="high", group="female", by="cell", normalize=normalize
    )
    np.testing.assert_allclose(fit.gap, ref["overall:difference"], rtol=1e-11)
    np.testing.assert_allclose(
        fit.composition_effect, ref["overall:explained"], rtol=1e-10
    )
    np.testing.assert_allclose(fit.rate_effect, ref["overall:unexplained"], rtol=1e-10)


@pytest.mark.parametrize("reference", [0, 1])
@pytest.mark.parametrize("q", [10, 25, 50, 90])
@pytest.mark.parametrize("convention", ["rifreg", "dineq"])
def test_rif_decomposition_quantile_rules(
    convention: str, q: int, reference: int
) -> None:
    d = _cps()
    beta = [np.array(_r()[f"{convention}_q{q}_g{g}"]) for g in (0, 1)]
    mean = [np.r_[1.0, d.loc[d["female"] == g, X].mean()] for g in (0, 1)]
    fit = sp.rif_decomposition(
        "log_wage ~ " + " + ".join(X),
        d,
        "female",
        tau=q / 100,
        reference=reference,
        quantile_convention=convention,
    )
    np.testing.assert_allclose(
        [fit.explained, fit.unexplained, fit.total_diff],
        [
            (mean[1] - mean[0]) @ beta[reference],
            mean[1 - reference] @ (beta[1] - beta[0]),
            mean[1] @ beta[1] - mean[0] @ beta[0],
        ],
        rtol=RTOL,
    )


@pytest.mark.parametrize("variable", ["education", "female"])
def test_gelbach_variable_of_interest(variable: str) -> None:
    base = ["education", "female"]
    args = {"y": "log_wage", "added_x": ["experience", "tenure"]}
    fit = sp.gelbach(_cps(), base_x=base, var_of_interest=variable, **args)
    table = fit.decomposition.set_index("variable")
    for added, want in _r()["gelbach"][variable].items():
        np.testing.assert_allclose(table.loc[added, "delta"], want, rtol=1e-9)
    # default: the first base variable, whose standard errors are b1x2's
    first = [variable] + [b for b in base if b != variable]
    same = sp.gelbach(_cps(), base_x=first, **args).decomposition.set_index("variable")
    np.testing.assert_allclose(table["se"], same["se"], rtol=1e-10)


@pytest.mark.parametrize("model", ["logit", "probit"])
def test_bauer_sinning_reference_is_the_other_group(model: str) -> None:
    """Swapping the two groups turns ``reference=1`` into the compared case."""
    d = _cps()
    d = d.assign(union=(d["log_wage"] > 2.9).astype(int))
    args = {"y": "union", "x": ["education", "experience"], "model": model}
    one = sp.bauer_sinning(d, group="female", reference=1, **args)
    two = sp.bauer_sinning(d, group="male", reference=0, **args)
    for name in ("gap", "explained", "unexplained"):
        np.testing.assert_allclose(getattr(one, name), -getattr(two, name), rtol=1e-9)
        np.testing.assert_allclose(one.se[name], two.se[name], rtol=1e-9)
    for name in ("detailed", "detailed_unexplained"):
        a, b = getattr(one, name), getattr(two, name)
        np.testing.assert_allclose(a["contribution"], -b["contribution"], rtol=1e-8)
        np.testing.assert_allclose(a["se"], b["se"], rtol=1e-8)
    zero = sp.bauer_sinning(d, group="female", reference=0, **args)
    assert abs(one.explained / zero.explained - 1) > 0.01


def test_cfm_threshold_count_is_the_documented_grid() -> None:
    d = _cps()
    args = {"y": "log_wage", "group": "female", "x": X, "tau_grid": [0.25, 0.5, 0.75]}
    grid = np.quantile(d["log_wage"], np.linspace(0.02, 0.98, 17))
    by_count = sp.cfm_decompose(d, n_thresh=17, **args)
    by_hand = sp.cfm_decompose(d, thresholds=grid, **args)
    pd.testing.assert_frame_equal(by_count.quantile_grid, by_hand.quantile_grid)
    plain = sp.cfm_decompose(d, n_thresh=17, ks_test=False, **args)
    assert plain.ks_stat is None and plain.ks_pvalue is None
    pd.testing.assert_frame_equal(by_count.quantile_grid, plain.quantile_grid)


def test_diversity_by_group_is_the_index_of_each_group() -> None:
    d = pd.read_csv(_FIX / "nonpar1_species.csv", encoding="utf-8")
    d = d.loc[d.index.repeat(d["count"])].reset_index(drop=True)
    values = sp.diversity_index(d, species="species", by="site", index="shannon")
    assert len(values) > 3
    for site, rows in d.groupby("site"):
        p = rows["species"].value_counts(normalize=True)
        assert values[site] == pytest.approx(-(p * np.log(p)).sum(), rel=1e-12)


def test_mediation_and_gap_without_inference_are_the_same_numbers() -> None:
    d = _cps()
    args = {"y": "log_wage", "treatment": "female", "mediator": "tenure"}
    full = sp.mediation_decompose(d, covariates=["education"], **args)
    bare = sp.mediation_decompose(d, covariates=["education"], inference="none", **args)
    assert (full.nde, full.nie, full.cde) == (bare.nde, bare.nie, bare.cde)
