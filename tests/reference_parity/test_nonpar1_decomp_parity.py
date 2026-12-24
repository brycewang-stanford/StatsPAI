"""``sp.yun_nonlinear`` against Stata ``mvdcmp`` and R ``GeneralOaxaca``, and
a seed study of ``sp.machado_mata`` against Stata ``cdeco``.

``sp.yun_nonlinear``
--------------------
The same function object as ``sp.bauer_sinning``. References on
``_fixtures/decomp_stata.csv``:

* Stata ``mvdcmp`` (Powers, Yoshioka and Yun), ``decomp_Stata.json`` from
  ``_generate_decomp_stata.do``: aggregate and Yun-weighted detailed
  terms with their delta-method covariance.
* R ``GeneralOaxaca`` 1.0, ``nonpar1_decomp_R.json`` from
  ``_generate_nonpar1_decomp_R.R``: the aggregate two-fold terms with
  either group's coefficients as the reference. Its standard errors are
  bootstrap ones (not compared).

Both references fit the probit short of its maximum: ``mvdcmp`` at
Stata's default tolerance (2e-6 on the terms) and ``GeneralOaxaca`` with
``glm()``'s deviance stopping rule (coefficients 4e-7 short, 1e-5 on the
characteristics term). The R gap is located exactly: the two-fold formula
evaluated at R's own recorded coefficients gives R's numbers to 1e-12.
``test_decomp_R_parity.py`` shows the probit here equals Stata's tightly
converged one to 1e-12.

``sp.machado_mata``: seed-replication study (plan written before the run)
-------------------------------------------------------------------------
Machado-Mata simulates: each call draws ``n_sim`` (quantile, covariate
row) pairs. Its limit in ``n_sim`` integrates the quantile-regression
process exactly, which is what Stata ``cdeco, method(qr) nreg(100)``
computes (``decomp_qte_Stata.json``; ``sp.melly_decompose`` equals it to
1e-10). The reference side therefore has no seed variance, and the study
replicates seeds on the StatsPAI side only.

* Data: ``dq_wage.csv`` (500 + 500 rows), fixed.
* Runs: 100 seeds ``1000 + 100003 k``, ``n_sim = 50000``
  (``_generate_nonpar1_mm_seeds.py`` -> ``nonpar1_mm_seeds.json``).
* Quantities: the fitted quantiles of both groups and the counterfactual
  quantile at 0.10003, 0.25003, 0.50003, 0.75003, 0.90003 (15 numbers).
* Margin: 0.1 of the data-sampling standard error of each quantity (100
  stratified bootstrap resamples of the deterministic limit).
* Test: two one-sided tests at 5% with the t(99) critical value,
  ``|mean over seeds - cdeco| + t * sd / sqrt(100) < margin``, for each of
  the 15 numbers.

This is graded T3 (equivalence), not parity.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
MVDCMP = json.loads((FIX / "decomp_Stata.json").read_text(encoding="utf-8"))
GO = json.loads((FIX / "nonpar1_decomp_R.json").read_text(encoding="utf-8"))
X = ["education", "experience"]


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    return pd.read_csv(FIX / "decomp_stata.csv", float_precision="round_trip")


def _fit(data: pd.DataFrame, model: str, reference: int = 0):
    return sp.yun_nonlinear(
        data, y="union", group="female", x=X, model=model, reference=reference
    )


# ---- Stata mvdcmp ----------------------------------------------------------
_NAMES = ["education", "experience", "_cons"]


@pytest.mark.parametrize(
    "model,rtol",
    [
        # canonical link: Stata's default tolerance reaches the maximum
        ("logit", 1e-9),
        # mvdcmp's probit stops two iterations short (see the docstring)
        ("probit", 1e-6),
    ],
)
def test_yun_nonlinear_matches_mvdcmp(data, model, rtol):
    res = _fit(data, model)
    ref = MVDCMP[f"mvdcmp_{model}"]
    b, V = np.array(ref["b"]), np.array(ref["V"])
    atol = 1e-12
    assert res.explained == pytest.approx(b[6], rel=rtol, abs=atol)
    assert res.unexplained == pytest.approx(b[7], rel=rtol, abs=atol)
    assert res.gap == pytest.approx(b[8], rel=rtol, abs=atol)
    explained = res.detailed.set_index("variable")["contribution"]
    unexplained = res.detailed_unexplained.set_index("variable")["contribution"]
    for i, name in enumerate(_NAMES):
        if name != "_cons":
            assert explained[name] == pytest.approx(b[i], rel=rtol, abs=atol)
        assert unexplained[name] == pytest.approx(b[3 + i], rel=rtol, abs=atol)
    labels = [f"explained:{n}" for n in _NAMES] + [f"unexplained:{n}" for n in _NAMES]
    np.testing.assert_allclose(
        res.vcov.loc[labels, labels].to_numpy(), V[:6, :6], rtol=rtol, atol=atol
    )
    for key, j in (("explained", 6), ("unexplained", 7), ("gap", 8)):
        assert res.se[key] ** 2 == pytest.approx(V[j, j], rel=rtol)


def test_yun_nonlinear_is_bauer_sinning():
    assert sp.yun_nonlinear is sp.bauer_sinning


# ---- R GeneralOaxaca -------------------------------------------------------
@pytest.mark.parametrize("ref_group,reference", [("A", 0), ("B", 1)])
def test_yun_nonlinear_logit_matches_generaloaxaca(data, ref_group, reference):
    """Two-fold terms, either group's coefficients as the reference. R's
    IRLS is Newton's method under the canonical link and reaches the
    maximum; 1e-9 relative allows for the two optimisers' last steps
    (observed 6e-11)."""
    ref = GO[f"logit_ref{ref_group}"]
    res = _fit(data, "logit", reference)
    assert (res.n_a, res.n_b) == (ref["n"]["nA"], ref["n"]["nB"])
    assert res.gap == pytest.approx(ref["diff"], rel=1e-9)
    assert res.explained == pytest.approx(ref["char"], rel=1e-9, abs=1e-13)
    assert res.unexplained == pytest.approx(ref["coeff"], rel=1e-9)


def _two_fold_at(data: pd.DataFrame, coef_a, coef_b, reference: int):
    """The two-fold Bauer-Sinning terms at given probit coefficients
    (intercept first): the formula, evaluated at R's fits."""
    parts = []
    for g in (0, 1):
        d = data[data["female"] == g]
        parts.append(np.column_stack([np.ones(len(d)), d[X].to_numpy(dtype=float)]))
    xa, xb = parts
    ba, bb = np.asarray(coef_a), np.asarray(coef_b)

    def mean_p(x, b):
        return float(np.mean(stats.norm.cdf(x @ b)))

    gap = mean_p(xa, ba) - mean_p(xb, bb)
    b_ref = ba if reference == 0 else bb
    char = mean_p(xa, b_ref) - mean_p(xb, b_ref)
    return gap, char, gap - char


@pytest.mark.parametrize("ref_group,reference", [("A", 0), ("B", 1)])
def test_yun_nonlinear_probit_gap_to_generaloaxaca_is_its_glm_tolerance(
    data, ref_group, reference
):
    ref = GO[f"probit_ref{ref_group}"]
    res = _fit(data, "probit", reference)
    # (1) aligned: glm()'s stopping rule leaves R's coefficients 4e-7
    # short, which moves the small characteristics term by 1e-5 relative
    # and the others by 1e-7.
    assert res.gap == pytest.approx(ref["diff"], rel=1e-7)
    assert res.unexplained == pytest.approx(ref["coeff"], rel=1e-6)
    assert res.explained == pytest.approx(ref["char"], rel=5e-5)
    # (2) the same formula at R's own coefficients is R's answer.
    gap, char, coeff = _two_fold_at(data, ref["coef_A"], ref["coef_B"], reference)
    assert gap == pytest.approx(ref["diff"], rel=1e-12)
    assert char == pytest.approx(ref["char"], rel=1e-10)
    assert coeff == pytest.approx(ref["coeff"], rel=1e-12)
    # (3) ... and at the coefficients fitted here it is this function's.
    own = res.gap, res.explained, res.unexplained
    assert own[0] == pytest.approx(own[1] + own[2], rel=1e-13)


# ---- Machado-Mata seed study ----------------------------------------------
QTE = json.loads((FIX / "decomp_qte_Stata.json").read_text(encoding="utf-8"))
SEEDS = json.loads((FIX / "nonpar1_mm_seeds.json").read_text(encoding="utf-8"))
MARGIN_IN_SAMPLING_SE = 0.1
_CDECO = {"q_a": "fitted_0", "q_b": "fitted_1", "q_cf": "counterfactual"}


def _seed_matrix(column: str) -> np.ndarray:
    return np.array([run[column] for run in SEEDS["runs"]], dtype=float)


def test_machado_mata_study_is_the_planned_one():
    assert SEEDS["taus"] == QTE["cdeco_qr_fwd"]["quantiles"]
    assert SEEDS["n_sim"] == 50_000
    assert SEEDS["seeds"] == [1000 + 100_003 * k for k in range(100)]


@pytest.mark.parametrize("column", sorted(_CDECO))
def test_machado_mata_equivalent_to_cdeco_within_a_tenth_of_sampling_se(column):
    draws = _seed_matrix(column)  # seeds x quantiles
    k = draws.shape[0]
    ref = np.asarray(QTE["cdeco_qr_fwd"][_CDECO[column]], dtype=float)
    diff = draws.mean(axis=0) - ref
    se_mean = draws.std(axis=0, ddof=1) / np.sqrt(k)
    crit = float(stats.t.ppf(0.95, k - 1))
    margin = MARGIN_IN_SAMPLING_SE * np.asarray(SEEDS["sampling_se"][column])
    assert np.all(np.abs(diff) + crit * se_mean < margin), (
        column,
        (np.abs(diff) + crit * se_mean) / margin,
    )


def test_machado_mata_seed_noise_has_the_binomial_order():
    """The seed-to-seed SD of a simulated quantile is sqrt(tau (1 - tau) /
    n_sim) / f; relative to the sampling SE of a quantile of 500
    observations, sqrt(tau (1 - tau) / 500) / f, it should be about
    sqrt(500 / n_sim) = 0.1 (the density f cancels)."""
    for column in ("q_a", "q_b"):
        ratio = _seed_matrix(column).std(axis=0, ddof=1) / np.asarray(
            SEEDS["sampling_se"][column]
        )
        assert np.all((ratio > 0.05) & (ratio < 0.2)), (column, ratio)


def test_machado_mata_reproduces_a_frozen_seed():
    """The frozen draws are those of the public function: one seed is
    rerun (smaller n_sim than the study would be a different stream, so
    the study's own n_sim is used; the cost is the quantile process)."""
    data = pd.read_csv(FIX / "dq_wage.csv")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        grid = sp.machado_mata(
            data,
            y="log_wage",
            group="female",
            x=["educ", "exper", "tenure"],
            tau_grid=SEEDS["taus"],
            n_sim=SEEDS["n_sim"],
            seed=SEEDS["seeds"][0],
        ).quantile_grid
    for column in _CDECO:
        # same generator, same stream; the quantile process is an exact
        # LP vertex, so only its last bits can differ across platforms
        np.testing.assert_allclose(
            grid[column].to_numpy(), SEEDS["runs"][0][column], rtol=0, atol=1e-9
        )
    np.testing.assert_allclose(
        grid["gap"], grid["composition"] + grid["structure"], atol=1e-13
    )
