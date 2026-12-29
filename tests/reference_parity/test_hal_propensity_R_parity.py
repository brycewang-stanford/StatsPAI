"""The propensity model of ``sp.hal_tmle`` with a searched penalty vs R, Stata.

``_fixtures/_generate_hal_propensity_R.R`` (hal9001 0.4.6 on glmnet 4.1.10):
main terms, zero-order splines, the folds of the data file. Ties, five-level
and two-level covariates, a quarter treated, incomplete rows, folds of unequal
size. Compared: the number of basis functions, the penalty path, the held-out
deviance at each penalty, the penalty chosen, the fitted probabilities, and
the treatment-specific means of R ``tmle`` given the two hal9001 fits.

``_fixtures/_generate_hal_fold_paths_R.R``: two samples where the default call
of ``hal9001`` chooses the penalty next to ours, and why.

``_fixtures/_generate_hal_propensity_Stata.do``: the same search on the step
columns with ``cvlassologit`` / ``lassologit`` (lassopack), at the capped knots.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility

FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "hal_propensity_R.json").read_text(encoding="utf-8"))
STATA = pd.read_csv(FX / "hal_propensity_Stata.csv")
STATA = STATA.set_index(["folds", "name"])["value"].sort_index(kind="stable")
PATHS = json.loads((FX / "hal_fold_paths_R.json").read_text(encoding="utf-8"))
PATH_ROWS = pd.read_csv(FX / "hal_fold_paths_data.csv")
ROWS = pd.read_csv(FX / "hal_propensity_data.csv")
DATA = ROWS.dropna().reset_index(drop=True)
COV = ["x1", "x2", "x3", "x4"]
W, A = DATA[COV].to_numpy(float), DATA["d"].to_numpy()


def _fit(knots, folds):
    cap = 12 if knots == "capped" else len(DATA)
    return sp.HALClassifier(C=None, max_anchors_per_col=cap, cv=folds).fit(W, A)


@pytest.mark.parametrize("folds", ["given", "drawn"])
@pytest.mark.parametrize("knots", ["every", "capped"])
def test_the_search_is_that_of_hal9001(knots, folds):
    ref = R[f"{knots}_{folds}"]
    fit = _fit(knots, DATA[folds].to_numpy())
    if knots == "every":
        assert ref["basis"] == sum(DATA[c].nunique() for c in COV)
    assert len(fit.lambda_path_) == len(ref["lambda"])
    np.testing.assert_allclose(fit.lambda_path_, ref["lambda"], rtol=1e-12)
    if knots == "capped":  # else see test_a_knot_at_every_value_...
        m = len(ref["deviance"])
        np.testing.assert_allclose(fit.cv_deviance_[:m], ref["deviance"], rtol=1e-6)
    assert 1 / (fit.C_ * len(A)) == pytest.approx(ref["lambda_star"], rel=1e-12)
    # 1e-6: glmnet stops short of the optimum (test_hal_tmle_R_parity.py)
    np.testing.assert_allclose(fit.predict_proba(W)[:, 1], ref["g"], rtol=1e-6)


@pytest.mark.parametrize("folds", ["given", "drawn"])
def test_a_knot_at_every_value_leaves_the_held_out_curve_open(folds):
    """A step at a held-out value equals the step next to it on the training
    rows. How the coefficient is divided among the two is not determined, and
    the held-out prediction depends on it: glmnet disagrees with itself when
    the same columns come in the opposite order. ``sp.HALClassifier`` gives it
    all to the first. The penalty chosen is the same in all three."""
    ref = R[f"every_{folds}"]
    ours = _fit("every", DATA[folds].to_numpy())
    one, two = np.array(ref["deviance"]), np.array(ref["reversed"])
    assert np.max(np.abs(two / one - 1)) > 1e-3
    np.testing.assert_allclose(ours.cv_deviance_[:5], one[:5], rtol=1e-3)
    star = ref["lambda"][int(np.argmin(one))]
    assert ref["lambda"][int(np.argmin(two))] == star
    assert 1 / (ours.C_ * len(A)) == pytest.approx(star, rel=1e-12)


@pytest.mark.parametrize("folds", ["given", "drawn"])
def test_the_search_is_that_of_cvlassologit(folds):
    ref = STATA.loc[folds]
    fit = _fit("capped", DATA[folds].to_numpy())
    np.testing.assert_allclose(fit.lambda_path_[:45], ref.loc["lambda"], rtol=1e-12)
    np.testing.assert_allclose(fit.cv_deviance_[:45], ref.loc["deviance"], rtol=1e-6)
    star = ref.loc["lambda_star"].item()
    # 1e-10: lassopack passes its penalties through a printed list
    assert 1 / (fit.C_ * len(A)) == pytest.approx(star, rel=1e-10)
    np.testing.assert_allclose(fit.predict_proba(W)[:, 1], ref.loc["g"], rtol=1e-6)


def _path_sample(seed):
    d = PATH_ROWS[PATH_ROWS["set"] == seed]
    return d[COV].to_numpy(float), d["d"].to_numpy(), d["fold"].to_numpy()


@pytest.mark.parametrize("seed", [513, 550])
def test_every_fold_is_solved_at_the_penalties_of_the_full_path(seed):
    """Given that path (``fit_hal(lambda = path)``), hal9001 chooses ours."""
    x, a, fold = _path_sample(seed)
    ref = PATHS[str(seed)]
    fit = sp.HALClassifier(C=None, max_anchors_per_col=12, cv=fold).fit(x, a)
    np.testing.assert_allclose(fit.lambda_path_, ref["lambda"], rtol=1e-12)
    np.testing.assert_allclose(
        fit.cv_deviance_[:45], ref["given"]["deviance"], rtol=1e-6
    )
    lam = 1 / (fit.C_ * len(a))
    assert lam == pytest.approx(ref["given"]["star"], rel=1e-12)
    np.testing.assert_allclose(fit.predict_proba(x)[:, 1], ref["given"]["g"], rtol=1e-6)


@pytest.mark.parametrize("seed", [513, 550])
def test_the_default_of_hal9001_interpolates_between_fold_paths(seed):
    """Left to itself ``cv.glmnet`` gives every fold a path of its own and
    interpolates the coefficients at the penalties of the full path, "a good
    approximation" that is "sometimes a bit coarse" (``help(predict.glmnet)``).
    Our fold solutions, interpolated the same way, give its curve and its
    choice, one penalty away from the exact one. Its penalty can be handed
    over through ``C``."""
    from scipy.special import expit

    from statspai.tmle._l1_fits import L1LogitPath, l1_logit_cv
    from statspai.tmle.hal_tmle import _hal_basis

    x, a, fold = _path_sample(seed)
    ref = PATHS[str(seed)]
    lam, own = np.array(ref["lambda"]), ref["own"]
    B, _ = _hal_basis(x, max_anchors_per_col=12)
    loss = np.zeros(len(lam))
    for k in range(5):
        out = fold == k
        _, path, _ = l1_logit_cv(B[~out], a[~out], np.zeros(0))
        part = L1LogitPath(B[~out], a[~out])
        theta = np.array([part.solve(float(v)) for v in path])
        theta = np.array([np.interp(lam, path[::-1], c[::-1]) for c in theta.T])
        p = expit(np.column_stack([B[out], np.ones(out.sum())]) @ theta)
        p = np.clip(p, 1e-5, 1 - 1e-5)
        loss -= 2 * np.log(np.where(a[out][:, None] == 1, p, 1 - p)).sum(axis=0)
    np.testing.assert_allclose(loss / len(a), own["deviance"], rtol=1e-6)
    assert lam[np.argmin(loss)] == own["star"] == ref["star_default"]
    chosen = list(lam).index(own["star"]) - list(lam).index(ref["given"]["star"])
    assert abs(chosen) == 1
    at = sp.HALClassifier(C=1 / (own["star"] * len(a)), max_anchors_per_col=12)
    np.testing.assert_allclose(at.fit(x, a).predict_proba(x)[:, 1], own["g"], rtol=1e-6)


def test_a_searched_penalty_is_a_fit_at_that_penalty():
    fit = _fit("every", DATA["given"].to_numpy())
    at = sp.HALClassifier(C=fit.C_, max_anchors_per_col=len(A)).fit(W, A)
    np.testing.assert_allclose(
        fit.predict_proba(W)[:, 1], at.predict_proba(W)[:, 1], rtol=1e-9
    )


@pytest.mark.parametrize("estimand", ["EY1", "EY0"])
def test_hal_tmle_with_both_penalties_searched(estimand):
    """On all rows of the file, shuffled index: the ten incomplete ones go."""
    data = ROWS.set_index("r" + ROWS.index.astype(str))
    fit = sp.hal_tmle(
        data,
        "y",
        "d",
        COV,
        C_propensity=None,
        max_anchors_per_col=len(DATA),
        estimand=estimand,
    )
    info, ref = fit.model_info, R[estimand]
    star = R["every_drawn"]["lambda_star"]
    assert info["lambda_propensity"] == pytest.approx(star, rel=1e-12)
    np.testing.assert_allclose(
        [fit.estimate, fit.se, *fit.ci], [ref["psi"], ref["se"], *ref["ci"]], rtol=1e-6
    )
    k = int(np.argmin(info["propensity_cv"]["deviance"]))
    assert info["propensity_cv"]["lambda"][k] == pytest.approx(star, rel=1e-12)


def test_the_outcome_penalty_is_that_of_hal9001():
    y, n = DATA["y"].to_numpy(), len(DATA)
    z = (y - y.min()) / np.ptp(y)
    fit = sp.HALRegressor(max_anchors_per_col=n, random_state=42)
    fit.fit(np.column_stack([A, W]), z)
    for arm in (0, 1):
        ours = fit.predict(np.column_stack([np.full(n, arm), W]))
        np.testing.assert_allclose(ours, R["outcome"][f"Q{arm}"], rtol=0, atol=1e-6)


def test_the_knots_of_num_knots_are_other_ones():
    """Not compared: hal9001's own ``num_knots``. It takes order statistics,
    ``max_anchors_per_col`` interpolated quantiles, so a step can fall one row
    away. With the same knots the fits agree ("capped" above)."""
    from statspai.tmle.hal_tmle import _hal_basis

    assert R["knots_23"] == [1, 6, 12, 17, 23]
    x = np.arange(1.0, 24.0)[:, None]
    _, anchors = _hal_basis(x, max_anchors_per_col=4)
    np.testing.assert_allclose(anchors[:, 1], [6.5, 12.0, 17.5], rtol=1e-14)


def test_the_fold_labels_are_checked():
    bad = np.zeros(len(A), int)
    with pytest.raises(MethodIncompatibility):
        sp.HALClassifier(C=None, cv=bad[:-1]).fit(W, A)
    with pytest.raises(MethodIncompatibility):
        sp.HALClassifier(C=None, cv=1).fit(W, A)
    with pytest.raises(DataInsufficient):  # fold 0 holds every treated row
        sp.HALClassifier(C=None, cv=1 - A).fit(W, A)
    with pytest.raises(DataInsufficient, match="two rows of each class"):
        sp.HALClassifier(C=None).fit(W, np.arange(len(A)) == 0)
