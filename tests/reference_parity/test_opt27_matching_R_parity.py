"""Options of the matching and weighting functions against R (and ``psmatch2``).

``WeightIt`` 1.7.0, ``cobalt`` 4.6.2, ``sbw`` 1.2, ``rcbalance``, ``DOS2``,
``glmnet`` and ``quadprog``, all as black boxes. Fixture:
``_fixtures/_generate_opt27_matching.R`` on committed CSV files. Three
references are put together from standard commands, as said at the test: the
clipped score, the plain variance of balancing weights and the elastic net
inside residual balancing.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import linear_sum_assignment

import statspai as sp
from statspai.exceptions import MethodIncompatibility

pytestmark = pytest.mark.filterwarnings("ignore")
FX = Path(__file__).parent / "_fixtures"
R = json.loads((FX / "opt27_matching_R.json").read_text(encoding="utf-8"))
PSM2 = json.loads((FX / "opt27_psmatch2_stata.json").read_text(encoding="utf-8"))
X4, X3 = ["x1", "x2", "x3", "b"], ["x1", "x2", "x3"]


def _csv(name):
    return pd.read_csv(FX / name)


@pytest.fixture(scope="module")
def d():
    return _csv("matching_balance_data.csv")


@pytest.fixture(scope="module")
def o():
    return _csv("option_values_matching.csv")


def _close(ours, theirs, rtol=1e-9, atol=1e-12):
    np.testing.assert_allclose(
        np.asarray(ours, dtype=float), theirs, rtol=rtol, atol=atol
    )


# --- probit scores and thresholds -----------------------------------------------


def test_balance_tables_with_a_probit_score(d):
    """Weights from the fitted probit, then cobalt's statistics."""
    ref = R["probit"]
    tab = sp.ps_balance(d, "t", X4, method="probit").table
    # R stops its iterations with a score near 1e-7: 1e-8 on the weights
    _close(tab["smd_raw"], ref["smd_raw"])
    _close(tab["smd_weighted"], ref["smd"], 1e-6, 1e-9)
    _close(tab["variance_ratio"], ref["vr"], 1e-6)
    _close(tab["ks_stat"], ref["ks"], 1e-6)
    fit = sp.balance_diagnostics(d, "t", X4, method="probit", threshold=0.05)
    _close(fit.table["smd_weighted"], ref["smd"], 1e-6, 1e-9)
    _close(fit.table["variance_ratio_weighted"], ref["vr"], 1e-6)
    _close(fit.table["ks_stat_weighted"], ref["ks"], 1e-6)


@pytest.mark.parametrize("threshold", [0.02, 0.05, 0.1, 0.5])
def test_threshold_of_balance_diagnostics(d, threshold):
    ref = R["probit"]
    fit = sp.balance_diagnostics(d, "t", X4, method="probit", threshold=threshold)
    over = np.abs(ref["smd"]) > threshold
    assert fit.table["balanced"].tolist() == (~over).tolist()
    assert fit.summary_stats["n_imbalanced_weighted"] == over.sum()
    raw = np.abs(ref["smd_raw"]) > threshold
    assert fit.summary_stats["n_imbalanced_raw"] == raw.sum()


def test_bal_tab_threshold_marks_what_cobalt_marks(d):
    ref = R["bal_tab"]["binary"]
    tab = sp.bal_tab(
        d, "t", X4, weights=np.array(ref["weights"]), estimand="ATE", threshold=0.05
    ).table
    _close(tab["diff_adj"], ref["diff"])
    _close(tab["diff_un"], ref["diff_un"])
    assert tab["balanced"].tolist() == ref["ok"]


@pytest.mark.parametrize("kind", ["multinomial", "continuous"])
def test_bal_tab_of_a_treatment_coded_123(kind):
    """The same three numbers read as groups or as a dose."""
    g = _csv("weightit_cobalt_data.csv")
    g["code"] = g["treat"].map({"a": 1, "b": 2, "c": 3})
    ref = R["bal_tab"][kind]
    tab = sp.bal_tab(
        g,
        "code",
        X3,
        weights=np.array(R["bal_tab"]["weights"]),
        treat_type=kind,
        estimand="ATE" if kind == "multinomial" else None,
        threshold=R["bal_tab"]["threshold"],
    ).table.loc[ref["terms"]]
    if kind == "multinomial":
        _close(tab["diff_adj"].abs(), ref["diff"])
        _close(tab["diff_un"].abs(), ref["diff_un"])
        _close(tab["ks_adj"], ref["ks"])
    else:
        _close(tab["corr_adj"], ref["corr"])
        _close(tab["corr_un"], ref["corr_un"])
        _close(tab["scorr_adj"], ref["scorr"])
    assert tab["balanced"].tolist() == ref["ok"]


# --- scores ----------------------------------------------------------------------


@pytest.mark.parametrize("estimand", ["ATE", "ATT", "ATC", "ATO", "entropy"])
def test_overlap_weights_on_a_clipped_score(o, estimand):
    """Composed: ``glm``, ``pmin(pmax())`` and ``weighted.mean``."""
    assert R["clip"]["n"] > 20
    fit = sp.overlap_weights(
        o, "y", "t", X3, estimand=estimand, trim=0.3, n_bootstrap=2, seed=0
    )
    _close(fit.estimate, R["clip"][estimand])


@pytest.mark.parametrize("trim", [-0.1, 0.5, 0.7])
def test_overlap_weights_refuses_a_clip_that_is_no_interval(o, trim):
    with pytest.raises(MethodIncompatibility, match="trim"):
        sp.overlap_weights(o, "y", "t", X3, trim=trim, n_bootstrap=2)


def test_crump_trimming_inside_propensity_score(d):
    """The scores kept are the rows ``sp.trimming`` keeps, which are compared
    with R ``propensity`` in ``test_matching_balance_r_parity.py``."""
    for method in ("logit", "probit"):
        plain = sp.propensity_score(d, "t", X4, method=method)
        kept = sp.propensity_score(d, "t", X4, method=method, trimming="crump")
        rows = sp.trimming(d, "t", X4, ps_method=method).index
        pd.testing.assert_series_equal(kept.dropna(), plain.loc[rows])
        assert kept.isna().sum() == len(d) - len(rows) > 0


def test_an_unknown_trimming_rule_is_refused(d):
    """It used to return the untrimmed scores."""
    with pytest.raises(MethodIncompatibility, match="trimming"):
        sp.propensity_score(d, "t", X4, trimming="sturmer")


@pytest.mark.parametrize("focal", [0, 1])
def test_weightit_focal_group_of_a_binary_treatment(o, focal):
    ref = np.array(R["focal"][f"f{focal}"])
    fit = sp.weightit(o, "t", X3, method="ebal", estimand="ATT", focal=focal)
    _close(fit.weights, ref, 1e-7)
    assert (ref[o.t == focal] == 1).all()


def test_match_distance_with_a_fitted_score():
    h = _csv("match_distance_data.csv")
    got = sp.match_distance(
        h,
        "z",
        [
            {"type": "mahalanobis", "on": ["x1", "x2"], "rank": False},
            {"type": "caliper", "on": "pscore", "sd": 0.5, "linear": True},
        ],
        ps=["x1", "x2"],
    )
    _close(got.to_numpy().ravel(), R["distance"], 1e-8)
    given = h.assign(e=sp.propensity_score(h, "z", ["x1", "x2"]))
    terms = {"type": "caliper", "on": "pscore", "sd": 0.5, "linear": True}
    _close(
        sp.match_distance(given, "z", terms, ps="e"),
        sp.match_distance(given, "z", terms, ps=["x1", "x2"]),
        1e-8,
    )


# --- balancing and matching --------------------------------------------------------


@pytest.mark.parametrize("estimand", ["att", "atc"])
def test_sbw_plain_variance(o, estimand):
    """Composed: ``var(y) / n`` of the target group plus the HC0 variance of the
    weighted mean of the other one (``sandwich``), at the weights of ``sbw``."""
    fit = sp.sbw(
        o,
        "t",
        X3,
        y="y",
        estimand=estimand,
        delta=0.05,
        vce="naive",
        tolerance_scale="target",
    )
    ref = R["sbw"][estimand]
    _close(fit.estimate, ref["est"], 1e-6)
    _close(fit.se, ref["se"], 1e-6)


def test_sbw_solver_options_only_stop_the_solver(o):
    base = sp.sbw(o, "t", X3, y="y", delta=0.05)
    more = sp.sbw(o, "t", X3, y="y", delta=0.05, solver_options={"maxiter": 2000})
    _close(more.estimate, base.estimate, 1e-8)


def test_near_fine_balance_is_rcbalance():
    """Level ``a`` has 7 treated units and 4 controls: the closest possible
    balance first, then the smallest total distance."""
    q = _csv("opt27_matching_nearfine.csv")
    x = q.x.to_numpy()
    dist = np.abs(x[q.z == 1][:, None] - x[q.z == 0][None, :])
    with pytest.raises(MethodIncompatibility, match="infeasible"):
        sp.fine_balance_distance(dist, q, "z", "g")
    wide = sp.fine_balance_distance(dist, q, "z", "g", near=True).to_numpy()
    big = np.where(np.isinf(wide), 1e9, wide)
    rows, cols = linear_sum_assignment(big)
    real = rows < len(dist)
    assert big[rows, cols].max() < 1e9 and cols[real].max() < dist.shape[1]
    _close(dist[rows[real], cols[real]].sum(), R["nearfine"]["total"], 1e-12)
    levels = q.g[q.z == 0].to_numpy()[cols[real]]
    assert [int((levels == k).sum()) for k in "abc"] == R["nearfine"]["controls"]


def test_cardinality_match_time_limit_only_stops_the_search(o):
    args = (o, "t", "y", X3)
    a = sp.cardinality_match(*args, smd_tolerance=0.05)
    b = sp.cardinality_match(*args, smd_tolerance=0.05, time_limit=300)
    assert a.ate == b.ate
    with pytest.raises(RuntimeError, match="time_limit"):
        sp.cardinality_match(*args, smd_tolerance=0.05, time_limit=0)


@pytest.mark.parametrize("scale", [3.0, 100.0])
def test_tighten_blocks_design_does_not_depend_on_the_penalty_scale(scale):
    """The factor only separates the priorities. The default one is compared
    with ``tightenBlock`` in ``test_rosenbaum_itos_parity.py``."""
    b = _csv("rosenbaum_itos_blocks.csv")
    kw = dict(covariates=["age", "education"], fine_balance=["ibmi"], ratio=2)
    base = sp.tighten_blocks(b, "z", "block", **kw)
    fit = sp.tighten_blocks(b, "z", "block", penalty_scale=scale, **kw)
    _close(fit.pairs["pair_cost"].sum(), base.pairs["pair_cost"].sum())
    count = [
        r.matched.groupby(["z", "ibmi"]).size().to_numpy().tolist() for r in (base, fit)
    ]
    assert count[0] == count[1]


@pytest.mark.parametrize("key", sorted(R["elnet"]))
def test_residual_balance_elastic_net_mixing(key):
    """Composed: ``glmnet`` on the same folds and penalties, then the balancing
    weights by ``quadprog``."""
    ref = R["elnet"][key]
    b = _csv("residual_balance_data.csv")
    cols = [c for c in b if c.startswith("x")]
    fit = sp.residual_balance(b, "Y", "W", cols, l1_ratio=ref["l1_ratio"])
    _close(fit.estimate, ref["ate"], 1e-8)
    _close(fit.se, ref["se"], 1e-8)
    if key == "l1_1":
        lasso = sp.residual_balance(b, "Y", "W", cols, outcome_model="lasso")
        _close(lasso.estimate, ref["ate"], 1e-8)


# --- psmatch2 -------------------------------------------------------------------------


@pytest.mark.parametrize("poly", [1, 2, 3])
@pytest.mark.parametrize("kernel", ["biweight", "uniform", "epan", "neighbor"])
def test_psmatch2_kernels_on_a_polynomial_score(o, kernel, poly):
    """Stata ``psmatch2`` on ``logit`` with squares, products and cubes."""
    how = {"method": "kernel", "kernel": kernel, "bwidth": 0.1}
    if kernel == "neighbor":
        how = {}
    fit = sp.psmatch2(o, treat="t", covariates=X3, outcome="y", ps_poly=poly, **how)
    att, se = PSM2[f"{kernel}_{poly}"]
    _close(fit.att, att, 1e-7)
    _close(fit.se, se, 1e-7)


# --- sp.psm --------------------------------------------------------------------------


def test_psm_mahalanobis_is_mahalanobis_matching(o):
    """The word used to be ignored: the propensity-score match came back."""
    want = sp.match(o, y="y", treat="t", covariates=X3, method="mahalanobis")
    got = sp.psm(o, y="y", d="t", X=X3, method="mahalanobis")
    assert got.estimate == want.estimate and got.se == want.se
    score = sp.psm(o, y="y", d="t", X=X3)
    assert score.estimate != got.estimate


def test_a_method_and_a_distance_that_disagree_warn(o):
    """The distance wins (sp.psmatch2 documents it), and the call says so."""
    for method, distance in (("mahalanobis", "propensity"), ("psm", "mahalanobis")):
        spec = dict(y="y", treat="t", covariates=X3, distance=distance)
        with pytest.warns(UserWarning, match="was given too and is used"):
            got = sp.match(o, method=method, **spec)
        want = sp.match(o, method="nearest", **spec)
        assert got.estimate == want.estimate and got.se == want.se


@pytest.mark.parametrize(
    "method",
    "ATC ATE ATT cardinality cbps ebalance full genmatch nnmatch optimal overlap "
    "population sample sbw".split(),
)
def test_psm_refuses_what_is_not_score_matching(o, method):
    with pytest.raises(MethodIncompatibility, match="recovery"):
        sp.psm(o, y="y", d="t", X=X3, method=method)
