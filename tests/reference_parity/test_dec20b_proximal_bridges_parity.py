"""Proximal estimators with two bridges, and ``sp.bridge``: R and known truth.

``sp.proximal_regression`` (Cui et al. 2024), ``sp.fortified_pci`` (Yu et al.
2025) and ``sp.bidirectional_pci`` (Min et al. 2025) each carry the name of a
published estimator. Two kinds of evidence here.

1. The same bytes in R (``_fixtures/_generate_dec20b_proximal_R.R`` ->
   ``dec20b_proximal_R.json``, R 4.5.2):

   * bidirectional estimates: ``BiTSLS::Bi_TSLS`` 0.1.0 (CRAN, by the authors),
     run as it is. It has no standard errors; those come from ``geex`` /
     ``ivreg`` + ``sandwich`` on the same equations.
   * doubly robust and fortified estimates: **composed references**. No
     package fits the treatment bridge (CRAN ``PCL`` answers "not supported
     yet"), so the papers' estimating equations are written out in R, solved
     with ``nleqslv`` and given sandwich errors by ``geex``. A composed
     reference shows that two independent solutions of the same equations
     agree. That the equations are the right ones is shown by part 2.
   * the kink path of ``sp.bridge``: weighted ``lm`` + ``vcovHC(HC1)``.

2. A frozen Monte Carlo with planted effects
   (``_fixtures/_generate_dec20b_proximal_mc.py`` ->
   ``dec20b_proximal_mc.json``), with each bridge wrong in turn.
"""

from __future__ import annotations

import importlib.util
import json
import warnings
from pathlib import Path

import pandas as pd
import pytest

import statspai as sp

_FIX = Path(__file__).parent / "_fixtures"
R = json.loads((_FIX / "dec20b_proximal_R.json").read_text(encoding="utf-8"))
MC = json.loads((_FIX / "dec20b_proximal_mc.json").read_text(encoding="utf-8"))

_FILES = {
    "pdr": "dec20b_proximal_pdr.csv",
    "fortified": "dec20b_proximal_fortified.csv",
    "bidirectional": "dec20b_proximal_bidirectional.csv",
}


def _read(key: str) -> pd.DataFrame:
    """Python's correctly rounded ``float``: the same doubles everywhere."""
    raw = pd.read_csv(_FIX / _FILES[key], dtype=str)
    return raw.apply(lambda c: c.map(float))


DATA = {k: _read(k) for k in _FILES}


def _quiet(f, *args, **kwargs):
    # The frozen draws include samples that trigger the weak-instrument and
    # poor-overlap warnings; those have their own tests.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f(*args, **kwargs)


# Two solvers of one system of equations. Estimates and coefficients agree to
# 4e-14 and standard errors to 7e-10 (geex differentiates numerically).
EST = dict(rel=1e-9, abs=0)
SE = dict(rel=1e-6, abs=0)
# Coefficients of q come from a root finder stopped at a 1e-10 moment.
COEF = dict(rel=1e-7, abs=1e-9)


# ---- 1. R ------------------------------------------------------------------


@pytest.mark.parametrize("case", ["none", "outcome", "treatment", "both", "single"])
def test_proximal_regression_matches_the_stacked_equations(case):
    """Estimate, standard error and both bridges for every ``by_arm``."""
    ref = R["pdr"][case]
    one = case == "single"
    r = sp.proximal_regression(
        DATA["pdr"],
        y="y",
        treat="d",
        z_proxy="z1" if one else ["z1", "z2"],
        w_proxy="w1" if one else ["w1", "w2"],
        covariates=None if one else ["x1", "x2"],
        by_arm="none" if one else case,
    )
    assert r.ate == pytest.approx(ref["pdr"], **EST)
    assert r.se == pytest.approx(ref["pdr_se"], **SE)
    for path in ("por", "pipw"):
        assert r.detail[path] == pytest.approx(ref[path], **EST)
        assert r.detail[f"{path}_se"] == pytest.approx(ref[f"{path}_se"], **SE)
    assert list(r.bridge_coefs.values()) == pytest.approx(ref["b"], **COEF)
    assert list(r.treatment_bridge_coefs.values()) == pytest.approx(ref["t"], **COEF)


@pytest.mark.parametrize(
    "case, n_z, gamma, by_arm",
    [
        ("k2_g1_treatment", 2, 1, "treatment"),
        ("k2_g1", 2, 1, "none"),
        ("k2_g1_outcome", 2, 1, "outcome"),
        ("k2_g2", 2, 2, "none"),
        ("k3_g1", 3, 1, "none"),
        ("k3_g2", 3, 2, "none"),
    ],
)
def test_fortified_pci_matches_the_stacked_equations(case, n_z, gamma, by_arm):
    """Two and three candidate proxies, every ``gamma`` below the maximum.

    The over-identified cases also pin the two-step GMM and its J statistic.
    """
    ref = R["fortified"][case]
    r = _quiet(
        sp.fortified_pci,
        DATA["fortified"],
        y="y",
        treat="d",
        proxy_z=["z1", "z2", "z3"][:n_z],
        proxy_w=["w"],
        covariates=["x"],
        gamma=gamma,
        by_arm=by_arm,
    )
    rows = r.detail.set_index("estimator")
    for ours, theirs in (("fPMR", "pdr"), ("fPOR", "por"), ("fPIPW", "pipw")):
        assert rows.loc[ours, "estimate"] == pytest.approx(ref[theirs], **EST)
        assert rows.loc[ours, "se"] == pytest.approx(ref[f"{theirs}_se"], **SE)
    assert r.estimate == rows.loc["fPMR", "estimate"]
    if r.model_info["overid_df"]:
        assert r.model_info["overid_stat"] == pytest.approx(ref["J"], **SE)


@pytest.mark.parametrize(
    "case, covariates, r_w, r_z",
    [
        ("one", ["v1"], 0.0, 0.0),
        ("two", ["v1", "v2"], 0.0, 0.0),
        ("sensitivity", ["v1"], 0.1, -0.2),
    ],
)
def test_bidirectional_pci_matches_bitsls(case, covariates, r_w, r_z):
    """Both directions, with and without direct effects of the proxies."""
    ref = R["bidirectional"][case]
    r = sp.bidirectional_pci(
        DATA["bidirectional"],
        y="y",
        treat="d",
        proxy_z=["z"],
        proxy_w=["w"],
        covariates=covariates,
        r_w=r_w,
        r_z=r_z,
    )
    assert list(r.detail["estimate"]) == pytest.approx(ref["est"], **EST)
    assert list(r.detail["se"]) == pytest.approx(ref["se"], **SE)
    assert r.estimate == r.detail["estimate"].iloc[0]


def test_kink_path_matches_lm_and_hc1():
    """Slope change at zero of y on x1, triangular weights, bandwidth 1.

    Closed forms on both sides, hence 1e-10."""
    r = _quiet(
        sp.bridge,
        kind="kink_rdd",
        data=DATA["pdr"],
        y="y",
        running="x1",
        cutoff=0.0,
        bandwidth=1.0,
    )
    assert r.estimate_a == pytest.approx(R["kink"]["est"], rel=1e-10)
    assert r.se_a == pytest.approx(R["kink"]["se"], rel=1e-10)


# ---- identities between the estimators --------------------------------------


def test_fortified_with_all_proxies_valid_is_the_doubly_robust_estimator():
    """``gamma`` equal to the number of proxies assumes all of them valid.

    With as many W as Z the equations are those of ``proximal_regression``,
    and the outcome-bridge estimate is the two-stage least squares of
    ``sp.proximal``. Two code paths, so 1e-8."""
    df = DATA["pdr"]
    z, w, x = ["z1", "z2"], ["w1", "w2"], ["x1", "x2"]
    f = sp.fortified_pci(df, "y", "d", z, w, covariates=x, gamma=2)
    p = sp.proximal_regression(df, "y", "d", z, w, covariates=x)
    assert f.estimate == pytest.approx(p.ate, rel=1e-8)
    assert f.se == pytest.approx(p.se, rel=1e-8)
    ols = sp.proximal(df, "y", "d", z, w, covariates=x)
    assert p.detail["por"] == pytest.approx(ols.estimate, rel=1e-8)


# ---- 2. Known truth ----------------------------------------------------------

_spec = importlib.util.spec_from_file_location(
    "dec20b_proximal_mc", _FIX / "_generate_dec20b_proximal_mc.py"
)
_mc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mc)

# scenario, estimator
CONSISTENT = [
    ("regression_both_right", "pdr"),
    ("regression_h_wrong", "pdr"),
    ("regression_q_wrong", "pdr"),
    ("fortified_both_right", "fpmr"),
    ("fortified_h_wrong", "fpmr"),
    ("fortified_q_wrong", "fpmr"),
    ("bidirectional", "d_to_y"),
    ("bidirectional", "y_to_d"),
    ("did_sc", "did"),
]


@pytest.mark.parametrize("scenario, estimator", CONSISTENT)
def test_bias_is_small_and_intervals_cover(scenario, estimator):
    """Bias below a fifth of a standard error, coverage within 92 to 98%.

    With 1,000 draws the simulation error of the coverage is 0.7 points. The
    band allows for the usual finite-sample shortfall of a sandwich interval.

    ``fortified_h_wrong`` is not quite the design of the paper. With a wrong
    outcome bridge only the weights are left, and in that design they have
    such long tails that no normal interval is accurate (next test). The
    scenario therefore halves the slope of the treatment index.
    """
    row = MC["scenarios"][scenario]["estimators"][estimator]
    assert abs(row["bias"]) < 0.2 * row["sd"]
    assert 0.92 <= row["coverage"] <= 0.98
    assert MC["scenarios"][scenario]["failed"] <= 0.02 * MC["reps"]


def test_wrong_outcome_bridge_in_the_design_of_the_paper():
    """With the slope of the paper the estimate is still centred on the
    effect, so the double robustness holds. The interval is too short: the
    stored coverage is near 90 percent. The docstring and the guide say so,
    and this pins the statement they make."""
    rows = MC["scenarios"]["fortified_h_wrong_paper"]["estimators"]
    pmr = rows["fpmr"]
    assert abs(pmr["bias"]) < 0.25 * pmr["sd"]
    assert abs(rows["fpor"]["bias"]) > 10 * abs(pmr["bias"])
    assert pmr["mean_se"] < pmr["sd"]
    assert 0.87 < pmr["coverage"] < 0.93


@pytest.mark.parametrize(
    "scenario, wrong",
    [
        ("regression_h_wrong", "por"),
        ("regression_q_wrong", "pipw"),
        ("fortified_h_wrong", "fpor"),
        ("fortified_q_wrong", "fpipw"),
    ],
)
def test_the_wrong_bridge_alone_is_biased(scenario, wrong):
    """The scenarios do break one bridge: used alone it misses the effect by
    more than a standard deviation and its interval does not cover. The doubly
    robust estimate of the same draws passes the test above."""
    row = MC["scenarios"][scenario]["estimators"][wrong]
    assert abs(row["bias"]) > row["sd"]
    assert row["coverage"] < 0.80


@pytest.mark.parametrize("scenario", ["regression_both_right", "fortified_both_right"])
@pytest.mark.parametrize("naive", ["ols", "ipw"])
def test_adjusting_for_the_proxies_does_not_remove_the_confounding(scenario, naive):
    row = MC["scenarios"][scenario]["estimators"][naive]
    assert row["bias"] > 4 * row["sd"]


def test_ols_gets_the_sign_wrong_under_feedback():
    """Effect 0.5. OLS is centred below zero, over ten deviations away."""
    row = MC["scenarios"]["bidirectional"]["estimators"]["ols"]
    assert 0.5 + row["bias"] < 0
    assert abs(row["bias"]) > 10 * row["sd"]


@pytest.mark.parametrize("scenario", sorted(_mc.SCENARIOS))
def test_frozen_simulation_is_reproduced(scenario):
    """The code of today gives the numbers the simulation stored.

    The draws go through BLAS and a root finder stopped at a 1e-10 moment,
    hence 1e-6."""
    assert MC["seed"] == _mc.SEED
    for b, frozen in enumerate(MC["scenarios"][scenario]["first_draws"]):
        now = _mc.run(scenario, b)
        for k, pair in frozen.items():
            assert now[k] == pytest.approx(pair, rel=1e-6), (scenario, b, k)
