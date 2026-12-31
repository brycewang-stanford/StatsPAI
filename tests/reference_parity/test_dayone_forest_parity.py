"""Stata side of the forests and of the inference for synthetic controls.

**Forests.** ``grf_stata`` compiles the C++ sources of grf into a Stata
plugin. With grf's settings, the same seed and the same nuisance estimates it
grows the forest of the R package: the out-of-bag predictions of the ten
forests agree to 1e-14 (``test_grf_stata_grows_the_forest_of_grf``). A forest
of ours is a different draw, so it is compared with grf over seeds in
``test_grf_family_seed_mc_equivalence.py``, ``test_grf_seed_mc_equivalence.py``
and ``test_causal_survival_forest_seed_mc_equivalence.py``; by the identity
shown here those studies hold for Stata too. What is computed *from* a forest
is deterministic and is compared directly, on Stata's predictions.

The port departs from grf in two places, both reproduced below: its scores
divide by the variance of ``W - W.hat`` in the sample, also for a binary
treatment, where grf divides by ``W.hat (1 - W.hat)``; and its importance
weights the raw numbers of splits by depth, where grf weights the shares
within each depth.

**Synthetic controls.** ``scinference`` against ``sp.conformal_synth`` and
``sp.synth_ttest``.

Fixtures: ``_generate_dayone_grf_R.R``, ``_generate_dayone_grf.do`` and
``_generate_dayone_scinf.do``. Tolerance 1e-9 relative, 1e-12 absolute.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.forest._grf_family import score_blp
from statspai.forest.forest_inference import aipw_scores, rate_from_scores
from statspai.forest.forest_tools import importance_from_split_frequencies

FIX = Path(__file__).parent / "_fixtures"
FORESTS = [
    "causal",
    "instrumental",
    "regression",
    "multi_regression1",
    "multi_regression2",
    "quantile1",
    "quantile2",
    "quantile3",
    "multi_arm1",
    "multi_arm2",
    "probability1",
    "probability2",
    "probability3",
    "lm1",
    "lm2",
    "survival1",
    "survival2",
    "survival3",
    "survival4",
    "survival5",
    "causal_survival",
]


def close(ours, theirs, rtol=1e-9):
    np.testing.assert_allclose(ours, theirs, rtol=rtol, atol=1e-12)


def _read(name):
    d = pd.read_csv(FIX / name)
    return {k: g.sort_values("i")["value"].to_numpy() for k, g in d.groupby("stat")}


@pytest.fixture(scope="module")
def R():
    return _read("dayone_grf_R.csv")


@pytest.fixture(scope="module")
def ST():
    return _read("dayone_grf_Stata.csv")


@pytest.fixture(scope="module")
def d():
    data = pd.read_csv(FIX / "dayone_grf_data.csv")
    return data[data["design"] == "iv"].reset_index(drop=True)


@pytest.fixture(scope="module")
def stata_scores(d, ST):
    """The score of the command, from its own predictions."""
    w = d["W"] - d["wh"]
    y = d["Y"] - d["yh"] - ST["causal"] * w
    return (ST["causal"] + w / np.var(w, ddof=1) * y).to_numpy()


class _StataForest:
    """A fitted forest that carries Stata's predictions: only the growing of
    the trees is replaced, the functions under test run their own code."""

    fitted_ = True
    honest = True
    _engine = object()

    def __init__(self, d, tau):
        self._X_original = d[[f"x{j}" for j in range(1, 6)]].to_numpy(float)
        self._Y_original = d["Y"].to_numpy(float)
        self._T_original = d["W"].to_numpy(float)
        self._m_insample = d["yh"].to_numpy(float)
        self._e_insample = d["wh"].to_numpy(float)
        self._oob_tau = tau

    def effect(self, X):
        return self._oob_tau.copy()


@pytest.mark.parametrize("forest", FORESTS)
def test_grf_stata_grows_the_forest_of_grf(R, ST, forest):
    assert R[forest].size >= 60
    np.testing.assert_allclose(ST[forest], R[forest], rtol=0, atol=1e-13)


def test_calibration_matches_grf_test_calibration_of_stata(d, ST):
    """The command regresses on W - W.hat, grf and StatsPAI on
    (W - W.hat) * mean(tau): the first coefficient and its standard error
    are in units of the mean prediction."""
    tau = ST["causal"]
    unit = np.array([tau.mean(), 1.0])
    ours = sp.grf_calibration(
        Y=d["Y"], W=d["W"], Y_hat=d["yh"], W_hat=d["wh"], tau_hat=tau
    )
    close(ours["coef"] * unit, ST["calib_b"])
    close(ours["se"] * unit, ST["calib_se"])
    forest = _StataForest(d, tau)
    table = sp.calibration_test(forest)
    close(table["coef"] * unit, ST["calib_b"])
    out = sp.calibrate_cate(forest)
    close([out["beta_mean"] * unit[0], out["beta_differential"]], ST["calib_b"])
    close([out["beta_mean_se"] * unit[0], out["beta_differential_se"]], ST["calib_se"])


def test_forest_diagnostics_match_summarize(d, ST):
    out = sp.forest_diagnostics(_StataForest(d, ST["causal"]))
    keys = ["cate_mean", "cate_sd", "cate_min", "cate_max"]
    close([out[k] for k in keys], ST["describe"])


def test_scores_and_averages_differ_by_the_variance_of_the_treatment(
    d, R, ST, stata_scores
):
    close(stata_scores, ST["scores"])
    n = len(stata_scores)
    dev = stata_scores - stata_scores.mean()
    close([stata_scores.mean(), np.sqrt(dev @ dev) / n], ST["ate"])
    # with W.hat (1 - W.hat) in its place the scores are those of grf
    tau, e = ST["causal"], d["wh"].to_numpy()
    w = d["W"].to_numpy() - e
    grf = tau + w / (e * (1 - e)) * (d["Y"] - d["yh"] - tau * w).to_numpy()
    close(grf, R["scores"])
    forest = _StataForest(d, tau)
    ours = sp.average_treatment_effect(forest)
    close([ours["estimate"], ours["se"]], R["ate"])
    ours = sp.honest_variance(forest)
    close([ours["ate"], ours["se"]], R["ate"])
    inputs = dict(Y=d["Y"], T=d["W"], m_hat=d["yh"], e_hat=d["wh"], tau=tau)
    inputs = {k: np.asarray(v, float) for k, v in inputs.items()}
    close(aipw_scores(target="all", **inputs), R["scores"])


def test_best_linear_projection_of_the_scores_of_stata(d, R, ST, stata_scores):
    """HC3 without a factor, as grf: the least squares step is the same and
    only the scores differ."""
    fit = sp.regress("s ~ x1 + x2", d.assign(s=stata_scores), vce="hc3")
    close(fit.params.to_numpy(), ST["blp_b"])
    close(fit.std_errors.to_numpy(), ST["blp_se"])
    ours = score_blp(
        R["scores"],
        d[["x1", "x2"]].to_numpy(),
        ["Intercept", "x1", "x2"],
        np.full(len(d), 1 / len(d)),
        None,
        "HC3",
        0.05,
        "",
    )
    close(ours["coef"], R["blp_b"])
    close(ours["se"], R["blp_se"])


@pytest.mark.parametrize("target", ["AUTOC", "QINI"])
def test_rate_matches_grf_rate_on_the_same_scores(d, ST, target):
    """With every rank as a grid point the trapezoids of the command add up
    to the sum over units, because the curve ends at zero."""
    ours = rate_from_scores(ST["scores"], d["x1"].to_numpy(), target)
    close(ours["estimate"], ST[f"rate_{target}"][0])


def test_importance_differs_by_the_normalisation_within_a_depth(R, ST):
    splits = np.array([R[f"split_frequencies{j}"] for j in range(1, 5)])
    close(importance_from_split_frequencies(splits, 2.0), R["importance"])
    raw = np.arange(1, 5.0) ** -2 @ splits
    close(raw / raw.sum(), ST["importance"])


# --------------------------------------------------------------------------- #
#  scinference
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def SC():
    s = pd.read_csv(FIX / "dayone_scinf_Stata.csv").set_index("key")["value"]

    def mat(key):
        rows = s[s.index.str.startswith(key + ".")]
        return rows.to_numpy().reshape(int(rows.index[-1].split(".")[1]), -1)

    return mat


@pytest.fixture(scope="module")
def panel():
    wide = pd.read_csv(FIX / "dayone_scinf.csv")
    return wide.melt("t", var_name="unit", value_name="v")


DESIGN = dict(
    outcome="v", unit="unit", time="t", treated_unit="y", treatment_time=30, alpha=0.1
)


def test_conformal_synth_matches_scinference(panel, SC):
    fit = sp.conformal_synth(panel, **DESIGN, grid_range=(-3, 6), grid_size=91)
    close(fit.detail[["ci_lower", "ci_upper"]], SC("pointwise"))
    joint = SC("joint")
    grid = fit.model_info["joint_pvalue_grid"]
    for effect, p in joint:
        row = (grid["tau0"] - effect).abs().idxmin()
        assert grid["tau0"][row] == pytest.approx(effect, abs=1e-12)
        assert grid["pvalue"][row] == pytest.approx(p, rel=1e-12)
    assert fit.pvalue == pytest.approx(joint[0, 1], rel=1e-12)


def test_synth_ttest_matches_scinference(panel, SC):
    for folds, att, se, low, high in SC("ttest"):
        fit = sp.synth_ttest(panel, **DESIGN, n_folds=int(folds))
        close([fit.estimate, fit.se, *fit.ci], [att, se, low, high])
