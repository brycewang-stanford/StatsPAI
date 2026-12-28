"""Options of ``sp.tmle_shift`` and ``sp.conditional_density`` against R.

``_fixtures/_generate_opt27_tmle_shift.R`` on ``opt27_tmle.csv`` (ties in the
treatment, incomplete rows, unbalanced clusters, sampling weights).

* ``txshift_*``: R txshift 0.4.0 with the same nuisances (glm for the outcome,
  a location-scale density with an exact normal kernel). The shift may be
  additive or, with the densities of the treatment, multiplicative.
* The other cases use options txshift does not have. The targeting step is
  composed from ``glm(quasibinomial, offset)`` and the standard error is
  ``survey::svymean`` of the influence function; the generator checks that the
  same composition equals txshift where both apply.
* ``msm_vimshift`` for the line through several shifts.
* Densities: ``glm`` on the long table, ``lm`` and the weighted normal kernel.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.tmle._targeting import cluster_se
from statspai.tmle.shift import _line

pytestmark = pytest.mark.filterwarnings("ignore:tmle_shift. density ratios")
FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "opt27_tmle_shift_R.json").read_text(encoding="utf-8"))
DATA = pd.read_csv(FX / "opt27_tmle.csv")
COMPLETE = DATA.dropna().reset_index(drop=True)
FREE = (None, None)
UP = dict(shift=0.3)
DOWN = dict(shift=0.8, shift_type="multiplicative")
ALL = dict(weights="wt", cluster="cl", fold_indices=DATA["cfold"], trim=0.95)
CASES = {
    "bounds_upper": dict(UP, bounds=(None, 2.2)),
    "bounds_both_down": dict(DOWN, bounds=(0.8, 2.2)),
    "trim": dict(UP, trim=0.9),
    "folds": dict(UP, fold_indices=DATA["fold"]),
    "weights": dict(UP, weights="wt"),
    "cluster": dict(UP, cluster="cl"),
    "everything": dict(DOWN, bounds=(0.8, 2.2), **ALL),
    "onestep_everything": dict(DOWN, bounds=(0.8, 2.2), estimator="onestep", **ALL),
    "scale": dict(shift=-0.2, treat="la", scale_learner="linear"),
}


def _fit(y, **options):
    kw = dict(
        treat="a",
        outcome_learner="linear",
        density_learner="linear",
        density_method="location_scale",
        bounds=FREE,
        trim=1.0,
        n_folds=1,
    )
    kw.update(options)
    data = kw.pop("data", DATA)
    return sp.tmle_shift(data, y, covariates=["w1", "w2"], **kw)


def _check(fit, ref, rtol):
    table = fit.detail.set_index("quantity")
    for name in ("mean", "effect"):
        np.testing.assert_allclose(table.loc[name, "estimate"], ref[name], rtol=rtol)
        np.testing.assert_allclose(table.loc[name, "se"], ref[f"{name}_se"], rtol=rtol)


@pytest.mark.parametrize("fluctuation", ["weighted", "standard"])
@pytest.mark.parametrize("estimator", ["tmle", "onestep"])
@pytest.mark.parametrize("y", ["yc", "yb"])
@pytest.mark.parametrize("kind, by", [("additive", 0.3), ("multiplicative", 1.2)])
def test_against_txshift(kind, by, y, estimator, fluctuation):
    fit = _fit(
        y, shift=by, shift_type=kind, estimator=estimator, fluctuation=fluctuation
    )
    # 1e-8: txshift leaves its glm at R's default deviance tolerance
    _check(fit, R[f"txshift_{kind}_{y}_{estimator}_{fluctuation}"], 1e-8)


@pytest.mark.parametrize("fluctuation", ["weighted", "standard"])
@pytest.mark.parametrize("y", ["yc", "yb"])
@pytest.mark.parametrize("case", list(CASES))
def test_options_txshift_lacks(case, y, fluctuation):
    name = f"{case}_{y}_{fluctuation}"
    if case == "scale":
        if y == "yb":
            return
        name = f"scale_{fluctuation}"
    _check(_fit(y, fluctuation=fluctuation, **CASES[case]), R[name], 1e-8)


@pytest.mark.parametrize("fluctuation", ["weighted", "standard"])
@pytest.mark.parametrize("y", ["yc", "yb"])
def test_default_bounds_are_the_observed_range(y, fluctuation):
    """Of the complete rows; and with ``trim`` the ratios at the bound count."""
    for case, trim in (("bounds_default", 1.0), ("trim_bounds", 0.95)):
        fit = _fit(y, bounds=None, trim=trim, fluctuation=fluctuation, **UP)
        _check(fit, R[f"{case}_{y}_{fluctuation}"], 1e-8)


@pytest.mark.parametrize("fluctuation", ["weighted", "standard"])
@pytest.mark.parametrize("y", ["yc", "yb"])
def test_hazard_density(y, fluctuation):
    """``density_method='hazard'`` with ``n_bins``: the same densities as
    ``sp.conditional_density`` (columns ``hz_*``), then R's targeting step."""
    fit = _fit(
        y, density_method="hazard", n_bins=6, bounds=None, fluctuation=fluctuation, **UP
    )
    _check(fit, R[f"hazard_{y}_{fluctuation}"], 1e-8)


@pytest.mark.parametrize("n_folds", [1, 3])
def test_n_folds_only_draws_the_folds(n_folds):
    from statspai.tmle._fluctuation import draw_folds

    a = _fit("yc", n_folds=n_folds, **UP)
    if n_folds == 1:
        b = _fit("yc", fold_indices=None, **UP)
    else:
        folds = np.zeros(len(DATA), int)
        folds[DATA.notna().all(axis=1)] = draw_folds(len(COMPLETE), n_folds, 42)
        b = _fit("yc", fold_indices=folds, **UP)
    np.testing.assert_allclose([a.estimate, a.se], [b.estimate, b.se], rtol=1e-14)


@pytest.mark.parametrize("kind", ["identity", "variance"])
def test_line_through_the_shifts(kind):
    """msm_vimshift, given its own means and influence functions."""
    grid = [-0.2, 0.1, 0.25]
    psi = np.array(R["msm_input"]["psi"])
    ic = np.column_stack(R["msm_input"]["eif"])
    line = _line(grid, psi, ic, cluster_se(None, len(ic)), kind, 0.05)
    ref = R[f"msm_{kind}"]
    np.testing.assert_allclose(line["estimate"], ref["param_est"], rtol=1e-9)
    np.testing.assert_allclose(line["se"], ref["param_se"], rtol=1e-9)
    np.testing.assert_allclose(line["pvalue"], ref["p_value"], rtol=1e-7)
    np.testing.assert_allclose(line["ci_lower"], ref["ci_lwr"], rtol=1e-9)
    # and tmle_shift draws that line through its own means
    fit = _fit("yc", shift=grid, msm_weights=kind)
    means = fit.detail[fit.detail["quantity"] == "mean"]["estimate"].to_numpy()
    phi = fit.model_info["influence_functions"].to_numpy()
    own = _line(grid, means, phi, cluster_se(None, len(phi)), kind, 0.05)
    np.testing.assert_allclose(fit.model_info["msm"], own, rtol=1e-12)


# ---------------------------------------------------------------- densities


@pytest.mark.parametrize(
    "column, options",
    [
        ("ls_weights", dict(method="location_scale", weights="wt")),
        ("ls_scale", dict(method="location_scale", scale_learner="linear")),
        (
            "ls_scale_weights",
            dict(method="location_scale", scale_learner="linear", weights="wt"),
        ),
        ("hz_equal_range", dict(n_bins=6, bins="equal_range")),
        ("hz_weights", dict(n_bins=6, weights="wt")),
        ("hz_equal_range_weights", dict(n_bins=6, bins="equal_range", weights="wt")),
    ],
)
def test_densities(column, options):
    fit = sp.conditional_density(
        COMPLETE, "la", ["w1", "w2"], learner="linear", smooth=False, **options
    )
    np.testing.assert_allclose(fit.predict(COMPLETE), R["density"][column], rtol=1e-8)


@pytest.mark.parametrize(
    "bins, key", [("equal_mass", "FALSE"), ("equal_range", "TRUE")]
)
def test_cross_validated_number_of_bins(bins, key):
    fit = sp.conditional_density(
        COMPLETE,
        "la",
        ["w1", "w2"],
        learner="linear",
        smooth=False,
        n_bins=[4, 6, 9],
        bins=bins,
        weights="wt",
        n_folds=4,
        random_state=1,
    )
    ref = R[f"cv_{key}"]
    np.testing.assert_allclose(fit.cv_table["neg_log_lik"], ref, rtol=1e-8)
    assert fit.n_bins == [4, 6, 9][int(np.argmin(ref))]


@pytest.mark.parametrize("extreme", [1e3, 1e6, 4e8, 1e12])
def test_targeting_step_with_an_extreme_ratio(extreme):
    """One density ratio of 4e8 made every Newton step tiny: the search ended
    far from the solution, and R's ``glm`` finds it. The score decides."""
    from scipy.special import expit, logit

    from statspai.tmle._fluctuation import solve_epsilon

    rng = np.random.default_rng(0)
    q = rng.uniform(0.05, 0.95, 300)
    y = (rng.random(300) < q) * 1.0
    H = rng.exponential(size=300)
    H[0] = extreme
    eps = solve_epsilon(y, q, H, np.ones(300), "test")
    score = H * (y - expit(logit(q) + eps * H))
    assert abs(score.sum()) <= 1e-9 * np.abs(score).sum()
    H[0] = np.inf
    with pytest.raises(sp.exceptions.DataInsufficient, match="infinite"):
        solve_epsilon(y, q, H, np.ones(300), "test")
