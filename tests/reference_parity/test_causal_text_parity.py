"""Text-adjusted effect and annotation-error correction against R.

The reference numbers are in ``_fixtures/causal_text_R.json``, written by
``_fixtures/_generate_causal_text_R.R`` from the two tables of
``_fixtures/_generate_causal_text_data.py``. Nothing is random.

* ``sp.text_treatment_effect`` is least squares of the outcome on the
  treatment, the covariates and a text embedding, with an HC1 standard
  error and normal inference. Reference: ``stats::lm`` +
  ``sandwich::vcovHC(type = "HC1")`` on the same embedding columns (the md5
  hashing embedding StatsPAI builds from the documents, stored in the data
  file). One case adds redundant embedding columns: R drops them and HC1
  counts the rank of the design.
* ``sp.llm_annotator_correct`` is regression calibration with an internal
  validation sample. Reference for the corrected coefficient: R ``mecor``
  ``method = "standard"`` (binary label and continuous score, with and
  without a covariate). ``mecor`` reports classical-variance standard
  errors; StatsPAI uses HC1 in both regressions. The HC1 numbers are
  reproduced with ``sandwich`` on the same regressions, and StatsPAI's
  first-order standard error rescaled by classical / HC1 equals ``mecor``'s
  zero-variance standard error. ``mecor`` has no categorical exposure: the
  three-class rows are compared with regression calibration done by hand
  with ``lm``.

Not compared: the delta-method inflation of the three-class path (a
documented heuristic with no reference) and the bootstrap interval.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.causal_text._common import hash_embed_texts

FX = Path(__file__).parent / "_fixtures"
REF = json.loads((FX / "causal_text_R.json").read_text(encoding="utf-8"))
TTE = pd.read_csv(FX / "causal_text_tte.csv", float_precision="round_trip")
ANNOT = pd.read_csv(FX / "causal_text_annot.csv", float_precision="round_trip")

# Least squares on a few hundred rows with a condition number below 1e3:
# R solves by QR, StatsPAI by the pseudo-inverse of X'X.
RTOL = 1e-9


def _f(value) -> float:
    return float(value)


def _num(values) -> np.ndarray:
    return np.array(values, dtype=float)


def _redundant(texts):
    z = hash_embed_texts(texts, n_components=6, seed=0)
    zero = np.zeros((len(texts), 2))
    return np.hstack([z, zero, z[:, :2]])


def test_fixture_embedding_is_the_hash_embedding():
    z = hash_embed_texts(list(TTE["doc"]), n_components=6, seed=0)
    stored = TTE[[f"z{j}" for j in range(1, 7)]].to_numpy()
    np.testing.assert_allclose(z, stored, rtol=1e-15, atol=0)


@pytest.mark.parametrize(
    "key, covariates, alpha, embedder",
    [
        ("with_x", ["x"], 0.05, "hash"),
        ("no_x_a10", None, 0.10, "hash"),
        ("redundant", ["x"], 0.05, _redundant),
    ],
)
def test_text_treatment_effect_equals_lm_hc1(key, covariates, alpha, embedder):
    ref = REF["tte"][key]
    res = sp.text_treatment_effect(
        TTE,
        text_col="doc",
        outcome="y",
        treatment="t",
        covariates=covariates,
        embedder=embedder,
        n_components=6,
        seed=0,
        alpha=alpha,
    )
    assert res.n_obs == ref["n"]
    assert res.model_info["design_rank"] == ref["rank"]
    np.testing.assert_allclose(res.estimate, _f(ref["estimate"]), rtol=RTOL)
    np.testing.assert_allclose(res.se, _f(ref["se"]), rtol=RTOL)
    # p-values near 1e-9: the relative error of the statistic is magnified
    # by about z**2 = 37 in the tail probability
    np.testing.assert_allclose(res.pvalue, _f(ref["pvalue"]), rtol=1e-7)
    np.testing.assert_allclose(res.ci, _num(ref["ci"]), rtol=RTOL)


def test_text_treatment_effect_rejects_a_treatment_spanned_by_the_text():
    # embedding column = the treatment itself: no coefficient to estimate
    def leaks(texts):
        return TTE["t"].to_numpy(dtype=float).reshape(-1, 1)

    with pytest.raises(sp.IdentificationFailure, match="not identified"):
        sp.text_treatment_effect(
            TTE, text_col="doc", outcome="y", treatment="t", embedder=leaks
        )


def _correct(y, llm, human, cov, **kw):
    return sp.llm_annotator_correct(
        annotations_llm=ANNOT[llm],
        outcome=ANNOT[y],
        annotations_human=ANNOT[human],
        covariates=ANNOT[["x1"]] if cov else None,
        **kw,
    )


@pytest.mark.parametrize(
    "key, cols, cov",
    [
        ("binary", ("y_b", "tl_b", "th_b"), False),
        ("binary_cov", ("y_b", "tl_b", "th_b"), True),
        ("continuous", ("y_c", "sl", "sh"), False),
        ("continuous_cov", ("y_c", "sl", "sh"), True),
    ],
)
def test_llm_annotator_correct_equals_mecor(key, cols, cov):
    ref = REF["annot"][key]
    res = _correct(*cols, cov)
    d = res.annotator_diagnostics
    assert res.n_obs == ref["n"] and d["n_validation"] == ref["n_validation"]
    assert d["method"] == ("hausman" if key.startswith("binary") else "reliability")
    # corrected coefficient: mecor's regression calibration
    np.testing.assert_allclose(res.estimate, _f(ref["mecor_estimate"]), rtol=RTOL)
    np.testing.assert_allclose(res.naive_estimate, _f(ref["naive_estimate"]), rtol=RTOL)
    np.testing.assert_allclose(res.naive_se, _f(ref["naive_se_hc1"]), rtol=RTOL)
    slope = (
        d["correction_factor"] if key.startswith("binary") else d["calibration_slope"]
    )
    np.testing.assert_allclose(slope, _f(ref["calibration_slope"]), rtol=RTOL)
    # standard errors under StatsPAI's convention (HC1 in both regressions)
    np.testing.assert_allclose(
        d["first_order_se"], _f(ref["first_order_se"]), rtol=RTOL
    )
    np.testing.assert_allclose(res.se, _f(ref["delta_se"]), rtol=RTOL)
    assert d["se_correction"] == "delta_method"
    # ... and under mecor's (classical variance of the outcome regression):
    # the zero-variance standard error is naive_se / slope on both sides
    rescaled = (
        d["first_order_se"] * _f(ref["naive_se_classical"]) / _f(ref["naive_se_hc1"])
    )
    np.testing.assert_allclose(rescaled, _f(ref["mecor_se_zerovar"]), rtol=RTOL)
    z = 1.959963984540054
    np.testing.assert_allclose(
        res.ci, [res.estimate - z * res.se, res.estimate + z * res.se], rtol=1e-12
    )


@pytest.mark.parametrize("key, cov", [("multiclass", False), ("multiclass_cov", True)])
def test_llm_annotator_correct_three_classes_equal_regression_calibration(key, cov):
    ref = REF["annot"][key]
    res = _correct("y_m", "ml", "mh", cov)
    detail = res.detail
    assert list(detail["class"]) == [1, 2]
    np.testing.assert_allclose(
        detail["naive_estimate"], _num(ref["naive_estimate"]), rtol=RTOL
    )
    np.testing.assert_allclose(detail["naive_se"], _num(ref["naive_se_hc1"]), rtol=RTOL)
    np.testing.assert_allclose(
        detail["corrected_estimate"], _num(ref["corrected_estimate"]), rtol=RTOL
    )
    np.testing.assert_allclose(
        detail["corrected_se"], _num(ref["corrected_se_hc1"]), rtol=RTOL
    )
    np.testing.assert_allclose(
        res.estimate, _f(ref["corrected_estimate"][0]), rtol=RTOL
    )


def test_llm_annotator_correct_recovers_the_effect_with_a_confounding_covariate():
    # Known truth 1.0. The covariate drives the treatment, so the
    # attenuation of the adjusted coefficient is the partial calibration
    # slope; the unconditional gap in predictive values (used through
    # 1.60.0) left the estimate near 0.71. Sampling SE about 0.045.
    rng = np.random.default_rng(0)
    n = 20000
    z = rng.normal(size=n)
    t = (rng.uniform(size=n) < 1 / (1 + np.exp(-2 * z))).astype(int)
    t_llm = np.where(rng.uniform(size=n) < 0.2, 1 - t, t)
    y = 1.0 * t + 1.0 * z + rng.normal(size=n)
    res = sp.llm_annotator_correct(
        annotations_llm=pd.Series(t_llm),
        outcome=pd.Series(y),
        annotations_human=pd.Series(np.where(np.arange(n) < 5000, t, np.nan)),
        covariates=pd.DataFrame({"z": z}),
    )
    assert abs(res.estimate - 1.0) < 4 * res.se
    assert abs(res.estimate - 1.0) < 0.15


def _redundant_covariates():
    """``x1`` with three columns that add nothing to it and a constant."""
    x = ANNOT["x1"]
    return pd.DataFrame({"x1": x, "twice": 2.0 * x, "shifted": x + 3.0, "one": 1.0})


@pytest.mark.parametrize(
    "key, cols",
    [("binary_cov", ("y_b", "tl_b", "th_b")), ("continuous_cov", ("y_c", "sl", "sh"))],
)
def test_llm_annotator_redundant_covariates_keep_the_r_numbers(key, cols):
    # lm drops aliased columns and vcovHC(HC1) divides by n - rank, so the R
    # reference with x1 alone is the reference here too. Counting columns
    # (through 1.60.0) inflated every standard error below.
    ref = REF["annot"][key]
    y, llm, human = cols
    with pytest.warns(UserWarning, match="twice omitted because of collinearity"):
        res = sp.llm_annotator_correct(
            annotations_llm=ANNOT[llm],
            outcome=ANNOT[y],
            annotations_human=ANNOT[human],
            covariates=_redundant_covariates(),
        )
    d = res.annotator_diagnostics
    np.testing.assert_allclose(res.estimate, _f(ref["mecor_estimate"]), rtol=RTOL)
    np.testing.assert_allclose(res.naive_se, _f(ref["naive_se_hc1"]), rtol=RTOL)
    np.testing.assert_allclose(
        d["first_order_se"], _f(ref["first_order_se"]), rtol=RTOL
    )
    np.testing.assert_allclose(res.se, _f(ref["delta_se"]), rtol=RTOL)


def test_llm_annotator_redundant_covariates_three_classes():
    ref = REF["annot"]["multiclass_cov"]
    with pytest.warns(UserWarning, match="collinearity"):
        res = sp.llm_annotator_correct(
            annotations_llm=ANNOT["ml"],
            outcome=ANNOT["y_m"],
            annotations_human=ANNOT["mh"],
            covariates=_redundant_covariates(),
        )
    for col, name in [
        ("naive_estimate", "naive_estimate"),
        ("naive_se", "naive_se_hc1"),
        ("corrected_estimate", "corrected_estimate"),
        ("corrected_se", "corrected_se_hc1"),
    ]:
        np.testing.assert_allclose(res.detail[col], _num(ref[name]), rtol=RTOL)


def test_llm_annotator_does_not_depend_on_the_units_of_a_covariate():
    # OLS identity: rescaling a covariate leaves the other coefficients and
    # their sandwich variances alone. The pseudo-inverse of X'X lost the
    # label's direction once the covariate was about 1e8 times larger.
    ref = REF["annot"]["binary_cov"]
    res = sp.llm_annotator_correct(
        annotations_llm=ANNOT["tl_b"],
        outcome=ANNOT["y_b"],
        annotations_human=ANNOT["th_b"],
        covariates=ANNOT[["x1"]] * 1e10,
    )
    np.testing.assert_allclose(res.estimate, _f(ref["mecor_estimate"]), rtol=RTOL)
    np.testing.assert_allclose(res.se, _f(ref["delta_se"]), rtol=RTOL)


def test_llm_annotator_rejects_a_label_spanned_by_the_covariates():
    with pytest.raises(sp.IdentificationFailure, match="not identified"):
        sp.llm_annotator_correct(
            annotations_llm=ANNOT["tl_b"],
            outcome=ANNOT["y_b"],
            annotations_human=ANNOT["th_b"],
            covariates=pd.DataFrame({"copy": 1.0 - ANNOT["tl_b"]}),
        )


def test_text_treatment_effect_does_not_depend_on_the_units_of_a_covariate():
    ref = REF["tte"]["with_x"]
    res = sp.text_treatment_effect(
        TTE.assign(x=TTE["x"] * 1e10),
        text_col="doc",
        outcome="y",
        treatment="t",
        covariates=["x"],
        n_components=6,
    )
    np.testing.assert_allclose(res.estimate, _f(ref["estimate"]), rtol=RTOL)
    np.testing.assert_allclose(res.se, _f(ref["se"]), rtol=RTOL)
