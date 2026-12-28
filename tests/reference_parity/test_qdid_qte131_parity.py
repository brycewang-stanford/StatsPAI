"""Reference parity: ``sp.qdid(quantile_type=7)`` vs R qte 1.3.1 itself.

``quantile_type=7`` is documented as the qte 1.3.1 convention. For
``method='qdid'`` that is pinned by ``test_qte21_parity.py`` against the old
``qte_panel_R.json``. This file pins the other two methods against qte 1.3.1:

* ``method='mdid'``: ``MDiD``. MDiD without covariates fails in qte 1.3.1
  (``xformla=NULL`` stops with "object 'x' not found"), which is why
  ``qte_panel_R.json`` has only ``mdid_cov``. The generator therefore passes
  one covariate ``x0`` whose OLS coefficient is zero by construction (it is
  orthogonal to every group-time dummy and to the outcome; see
  ``_generate_qte131_R.R``). MDiD with covariates residualises the outcome
  on that linear model, so the result is MDiD without covariates up to
  ``x0_coef * x0``, which the fixture records and this file bounds.
  ``sp.qdid`` takes no covariates, so ``mdid_cov`` has no counterpart.
* ``method='ddid2'``: ``ddid2``, no covariates. qte 1.3.1 takes ``Q11`` as
  a type-7 quantile, keeps the type-1 counterfactual of 2.1.0, and reports
  the mean DiD as its ATE.

All matched black-box (qte is GPL; its source was not read). Fixture:
``_fixtures/qte131_R.json`` from ``_generate_qte131_R.R`` (qte 1.3.1 in a
private library). Observed max relative gaps: mdid 3.8e-13 lalonde (the
``x0`` residue) and 8.6e-16 synth; ddid2 6.9e-15 lalonde and 1.7e-15 synth.
"""

from __future__ import annotations

import json
import pathlib
import warnings

import numpy as np
import pytest

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import statspai as sp

from tests.reference_parity.test_qdid_ddid2_parity import CASES, two_period

_FIX = pathlib.Path(__file__).parent / "_fixtures"
REL = 1e-10


@pytest.fixture(scope="module")
def rjson():
    return json.loads((_FIX / "qte131_R.json").read_text(encoding="utf-8"))


def _assert_close(ours: np.ndarray, ref: np.ndarray) -> None:
    scale = max(1.0, float(np.max(np.abs(ref))))
    dev = float(np.max(np.abs(ours - ref)))
    assert dev <= REL * scale, f"max |diff| {dev:.3g} on scale {scale:.3g}"


def test_fixture_records_qte_131(rjson):
    assert rjson["_meta"]["qte_version"] == "1.3.1"


@pytest.mark.parametrize("case", sorted(CASES))
def test_zero_coefficient_covariate_is_negligible(rjson, case):
    """x0 moves no outcome by more than 1e-12 of the outcome scale."""
    m = rjson[case]["mdid"]
    y = two_period(case)["y"].to_numpy(float)
    shift = abs(m["x0_coef"]) * max(abs(v) for v in m["x0_values"])
    assert shift <= 1e-12 * np.max(np.abs(y))
    assert abs(sum(m["x0_values"])) <= 1e-12  # sums to zero in each control cell


@pytest.mark.parametrize("case", sorted(CASES))
def test_mdid_type7_matches_qte_131(rjson, case):
    res = sp.qdid(
        two_period(case),
        y="y",
        group="treat",
        time="post",
        quantiles=list(rjson["probs"]),
        n_boot=2,
        method="mdid",
        quantile_type=7,
    )
    _assert_close(res.effects, np.asarray(rjson[case]["mdid"]["qte"], dtype=float))
    assert res.ate == pytest.approx(rjson[case]["mdid"]["ate"], rel=REL)


@pytest.mark.parametrize("case", sorted(CASES))
def test_ddid2_type7_matches_qte_131(rjson, case):
    res = sp.qdid(
        two_period(case),
        y="y",
        group="treat",
        time="post",
        id="id",
        quantiles=list(rjson["probs"]),
        n_boot=2,
        method="ddid2",
        quantile_type=7,
    )
    _assert_close(res.effects, np.asarray(rjson[case]["ddid2"]["qte"], dtype=float))
    assert res.ate == pytest.approx(rjson[case]["ddid2"]["ate"], rel=REL)
    assert res.model_info["quantile_type"] == 7
