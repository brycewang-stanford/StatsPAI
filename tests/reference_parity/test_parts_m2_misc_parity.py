"""Options of causal functions that the earlier R comparisons left out (m2).

References: ``_fixtures/parts_m2_misc_R.json`` and the simulated data
``_fixtures/parts_m2_misc_*.csv`` (``_generate_parts_m2_misc.R``; package
versions inside the fixture; each block of the generator says which package or
which base R composition is the reference), and
``_fixtures/parts_m2_misc_Stata.csv`` (``_generate_parts_m2_misc.do``).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"


def _json(name):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


def _csv(name):
    return pd.read_csv(FIX / name, float_precision="round_trip")


R = _json("parts_m2_misc_R.json")


def _close(got, want, rtol=1e-9, atol=1e-12):
    np.testing.assert_allclose(
        np.asarray(got, float), np.asarray(want, float), rtol=rtol, atol=atol
    )


# ------------------------------------------------------------------ lingam
@pytest.mark.parametrize("standardize", [True, False])
def test_lingam_coefficients_are_ols_on_the_predecessors(standardize):
    ref = R["lingam"]
    df = _csv("parts_m2_misc_lingam.csv")
    fit = sp.lingam(df, standardize=standardize)
    assert [ref["names"][i] for i in fit.order] == ref["order"]
    _close(fit.adjacency, ref["B"])


# ---------------------------------------------------------- match_distance
def test_match_distance_with_a_propensity_fitted_inside():
    ref = R["match_distance"]
    df = _csv("ml_causal_cate.csv").iloc[:120]
    D = sp.match_distance(
        df,
        "w",
        {
            "type": "caliper",
            "on": "pscore",
            "linear": True,
            "penalty": 50,
            "width": ref["half_width"],
        },
        ps=["x1", "x2", "x3"],
    )
    _close(D, ref["D"], 1e-8, 1e-9)


# --------------------------------------------------------------- ps_select
def test_ps_select_likelihood_ratio_statistics_of_every_step():
    # the last row of each stage is the candidate that was refused
    steps = R["ps_select"]["steps"]
    sel = sp.ps_select(
        _csv("ml_causal_cate.csv"),
        "w",
        basic=["x3"],
        candidates=["x1", "x2", "x4", "x5"],
    )
    path = sel.path
    assert len(path) == len(steps)
    assert not steps[-1]["entered"]
    for row, ref in zip(path.itertuples(), steps):
        term = ref["term"].replace("^2)", "_sq").replace("I(", "").replace(":", "_x_")
        assert set(row.term.split("_x_")) == set(term.split("_x_"))
        assert (row.stage, row.entered) == (ref["stage"], ref["entered"])
        _close(row.lr, ref["lr"], 1e-8, 1e-9)


# ------------------------------------------------------------------- snaft
@pytest.mark.parametrize("case", ["common", "individual"])
def test_snaft_with_covariates_and_individual_horizons(case):
    ref = R["snaft"][case]
    df = _csv("parts_m2_misc_snaft.csv")
    if case == "common":
        df["d"] = ((df["d"] == 1) & (df["t"] <= 60)).astype(int)
        df["t"] = df["t"].clip(upper=60)
    fit = sp.snaft(
        df,
        "t",
        "d",
        "a",
        horizon=60 if case == "common" else "k",
        covariates=["l1", "l2"],
    )
    _close([fit.statistic(v) for v in ref["psi"]], ref["statistic"], 1e-8, 1e-10)
    _close(fit.objective, ref["min"], 1e-7, 1e-9)
    # R searches a grid of step 5e-4, ours returns the exact jump points
    step = ref["step"]
    lo, hi = fit.psi_set
    assert lo <= ref["argmin"][0] < lo + step and hi - step < ref["argmin"][1] <= hi
    lo, hi = fit.ci
    assert lo <= ref["ci"][0] < lo + step and hi - step < ref["ci"][1] <= hi


# ------------------------------------------- synth_ttest, synthdid_placebo
@pytest.fixture(scope="module")
def synth_panel():
    return _csv("dec20_synth_panel.csv")


@pytest.mark.parametrize("case", R["synth_ttest"], ids=lambda c: f"{c['penalization']}")
def test_synth_ttest_with_a_ridge_penalty(synth_panel, case):
    res = sp.synth_ttest(
        synth_panel,
        outcome="y",
        unit="unit",
        time="time",
        treated_unit="T",
        treatment_time=25,
        n_folds=case["K"],
        penalization=case["penalization"],
    )
    _close([res.estimate, res.se], [case["att"], case["se"]], 1e-8)


def test_synthdid_unit_placebo_for_sc(synth_panel):
    out = sp.synthdid_placebo(
        synth_panel,
        "y",
        "unit",
        "time",
        treat_unit="T",
        treat_time=25,
        method="sc",
        kind="unit",
    )
    ref = R["sc_unit_placebo"]
    got = dict(zip(out["unit"], out["estimate"]))
    _close([got[k] for k in ref], list(ref.values()), 1e-6)


# --------------------------------------------------- two_stage_interference
def test_two_stage_interference_every_effect_and_standard_error():
    # three saturations, the lowest a pure control
    df = _csv("parts_m2_misc_twostage.csv")
    det = sp.two_stage_interference(df, "Y", "Z", "id", "A").detail
    det = det.set_index(["effect", "saturation"])[["estimate", "se"]]
    ref = R["two_stage"]
    for effect in ("direct", "indirect", "total", "overall"):
        for a in (0.25, 0.75):
            _close(det.loc[(effect, a)], ref[f"{effect}_{a}"])
    other = sp.two_stage_interference(df, "Y", "Z", "id", "A", reference=0.25).detail
    row = other[(other["effect"] == "overall") & (other["saturation"] == 0.75)]
    _close(row[["estimate", "se"]].iloc[0], ref["overall_ref25"])


# --------------------------------------------------------------- choo_siow
def test_choo_siow_saturated_surplus_standard_errors():
    ref = R["choo_siow"]
    fit = sp.choo_siow(
        mu=np.array(ref["mu"], float),
        singles_men=np.array(ref["x0"], float),
        singles_women=np.array(ref["y0"], float),
    )
    want = np.array(ref["phi"], float)
    _close(fit.phi, want[..., 0], 1e-9)
    _close(fit.phi_se, want[..., 1], 1e-9)


# --------------------------------------------------- llm_annotator_correct
_ANNOT = {
    "binary": ("y_b", "tl_b", "th_b", None),
    "binary_cov": ("y_b", "tl_b", "th_b", ["x1"]),
    "continuous": ("y_c", "sl", "sh", None),
    "continuous_cov": ("y_c", "sl", "sh", ["x1"]),
}


@pytest.mark.parametrize("key", list(_ANNOT))
def test_llm_annotator_classical_variance_is_mecor_delta(key):
    ref = _json("causal_text_R.json")["annot"][key]
    y, llm, human, cov = _ANNOT[key]
    d = pd.read_csv(FIX / "causal_text_annot.csv")
    kw = dict(
        annotations_llm=d[llm],
        annotations_human=d[human],
        outcome=d[y],
        covariates=None if cov is None else d[cov],
    )
    r = sp.llm_annotator_correct(vce="classical", **kw)
    _close(r.estimate, float(ref["mecor_estimate"]))
    first = r.annotator_diagnostics["first_order_se"]
    _close(first, float(ref["mecor_se_zerovar"]))
    # mecor differentiates 1 / lambda numerically, one-sided with step 1e-4 on
    # the scale of lambda, so its extra term is too small by the factor
    # (lambda / (lambda + 1e-4))^2; multiplying the reference score by 1,000
    # takes that gap from 3e-4 to 3e-7 of the term. With the step put back the
    # two agree; without it they differ by less than 1e-4.
    lam = float(ref["calibration_slope"])
    extra = (r.se**2 - first**2) * (lam / (lam + 1e-4)) ** 2
    _close(np.sqrt(first**2 + extra), float(ref["mecor_se_delta"]), 1e-9)
    assert r.se == pytest.approx(float(ref["mecor_se_delta"]), rel=1e-4)
    # the default stays HC1
    assert abs(sp.llm_annotator_correct(**kw).se / r.se - 1) > 1e-3
    with pytest.raises(ValueError, match="vce"):
        sp.llm_annotator_correct(vce="hc9", **kw)


# ------------------------------------------------------------------ ripley
def test_ripley_f_converges_to_the_exact_empty_space_function():
    """F is a Monte Carlo integral here and a pixel sum in spatstat; the
    exact area within r of the pattern lies between them."""
    ref = R["ripley_F"]
    pts = _csv("parts_m2_misc_points.csv").to_numpy()
    m = 400_000
    out = sp.ripley(
        pts,
        "F",
        support=ref["r"],
        n_simulations=0,
        seed=5,
        bbox=(0, 0, 1, 1),
        n_empty=m,
    )
    exact = np.array(ref["exact"])
    se = np.sqrt(exact * (1 - exact) / m)
    assert np.all(np.abs(out.statistic - exact) <= 4 * se)
    # spatstat's 1,000 x 1,000 pixels, distances binned: 2e-3
    _close(ref["spatstat_raw"], exact, 0, 2e-3)


# ------------------------------------------------------- bidirectional_pci
@pytest.mark.parametrize(
    "key, cov, form",
    [
        ("square_none", None, "square"),
        ("square_two", ["v1", "v2"], "square"),
        ("both_two", ["v1", "v2"], "both"),
        ("both_one", ["v1"], "both"),
    ],
)
@pytest.mark.filterwarnings("ignore::statspai.exceptions.AssumptionWarning")
def test_bidirectional_pci_squared_instruments(key, cov, form):
    df = _csv("dec20b_proximal_bidirectional.csv")
    res = sp.bidirectional_pci(
        df, "y", "d", ["z"], ["w"], covariates=cov, nonlinear=form
    )
    # R: ivreg and its estimating functions; 1e-8 because two of the systems
    # are weakly identified and their normal equations badly conditioned
    _close(res.detail[["estimate", "se"]], R["bidirectional"][key], 1e-7)


# --------------------------------------------------------- dml_diagnostics
def test_dml_overlap_table_of_a_given_propensity():
    ref = R["overlap"]
    df = _csv("ml_causal_cate.csv").iloc[:400]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.dml(df, y="y", treat="w", covariates=["x1", "x2"], model="irm")
    fit.model_info["_pscore"] = np.array(ref["p"])
    diag = sp.dml_diagnostics(fit, clip=0.05)
    _close(diag.overlap_table["value"], ref["quantiles"], 1e-12)
    assert (diag.n_clipped_low, diag.n_clipped_high) == (ref["low"], ref["high"])


# ---------------------------------------------------- forest_group_effects
class _GrfOutputs:
    """grf's stored predictions in place of the tree growing; the operators
    run their real code (as in test_forest_ops_fixed_forest_parity.py)."""

    fitted_ = True
    honest = True
    _engine = object()

    def __init__(self):
        ref, d = _json("forest_ops_R.json"), pd.read_csv(FIX / "ml_causal_cate.csv")
        self.label = np.asarray(ref["label"])
        self._X_original = d[[f"x{j}" for j in range(1, 6)]].to_numpy(float)
        self._Y_original = d["y"].to_numpy(float)
        self._T_original = d["w"].to_numpy(float)
        self._m_insample = np.asarray(ref["y_hat"], float)
        self._e_insample = np.asarray(ref["w_hat"], float)
        self._oob_tau = np.asarray(ref["tau_hat"], float)


def test_forest_group_effects_dyadic_variance_and_member_groups():
    ref = R["dyadic"]
    forest = _GrfOutputs()
    mem = np.column_stack([ref["i"], ref["j"]])
    zero = np.zeros(len(mem), int)
    one = sp.forest_group_effects(forest, zero, members=mem, cluster="dyadic")
    _close(one[["estimate", "se"]].iloc[0], ref["all"], 1e-10)
    # dyadRobust::dyadRobust of lm(score ~ 1), no small-sample factor
    _close(one["se"].iloc[0], ref["dyadRobust"], 1e-10)
    by = sp.forest_group_effects(forest, forest.label, members=mem, cluster="dyadic")
    for lab, want in ref["groups"].items():
        _close(by.loc[lab, ["estimate", "se"]], want, 1e-10)
    # members= alone: one group per member, a row counting for both its members
    m = sp.forest_group_effects(forest, members=mem)
    assert list(m["n_rows"]) == ref["member_n"]
    _close(m["estimate"], ref["member_mean"], 1e-10)
    _close(m["se"], ref["member_se"], 1e-10)
    # all rows of a member's group share that member, so its dyadic variance
    # is the square of a zero sum: not estimable, never a rounding residue
    assert ref["member_dyadic"] < 1e-8
    with pytest.warns(sp.exceptions.AssumptionWarning, match="not positive"):
        d = sp.forest_group_effects(forest, members=mem, cluster="dyadic")
    assert d["se"].isna().all()


# ------------------------------------------------------- interference_test
@pytest.mark.parametrize("key", list(R["interference_test"]))
def test_interference_test_nulls_and_statistics(key):
    ref = R["interference_test"][key]
    nodes = _csv("parts_m2_misc_net_nodes.csv")
    edges = _csv("parts_m2_misc_net_edges.csv").to_numpy() - 1
    A = np.zeros((len(nodes), len(nodes)), int)
    A[edges[:, 0], edges[:, 1]] = A[edges[:, 1], edges[:, 0]] = 1
    null = key if key in ("anonymous", "no_higher_order") else "no_spillover"
    for alt, side in (
        ("two-sided", "two-tailed"),
        ("greater", "upper"),
        ("less", "lower"),
    ):
        r = sp.interference_test(
            nodes["Y"],
            nodes["Z"],
            A,
            null=null,
            statistic=ref["statistic_name"],
            focal=np.array(ref["focal0"]),
            alternative=alt,
            n_perm=20_000,
        )
        assert r.exact and r.n_perm == ref["n_assignments"]
        _close(r.statistic, ref["statistic"], 1e-9)
        # ri2 compares >= without a rounding margin, so assignments that
        # reproduce the observed statistic can fall on either side
        assert r.pvalue == pytest.approx(ref["p"][side], abs=1e-12)


# -------------------------------------------------------- network_exposure
@pytest.mark.parametrize("case", R["network_exposure"], ids=lambda c: str(c["z"]))
@pytest.mark.filterwarnings("ignore::statspai.exceptions.AssumptionWarning")
def test_network_exposure_complete_design_and_probability_floor(case):
    nodes = _csv("network_exposure_nodes.csv")
    e = _csv("network_exposure_edges.csv").to_numpy() - 1
    A = np.zeros((len(nodes), len(nodes)), int)
    A[e[:, 0], e[:, 1]] = A[e[:, 1], e[:, 0]] = 1
    bern = case.get("p") is not None
    for est in ("ht", "hajek"):
        r = sp.network_exposure(
            nodes["y"],
            nodes[case["z"]],
            A,
            design="bernoulli" if bern else "complete",
            p_treat=case["p"] if bern else None,
            min_prob=case["min_prob"],
            estimator=est,
        )
        assert r.n_eligible == case["n_eligible"]
        t = r.estimates.set_index("exposure").loc[["c00", "c01", "c10", "c11"]]
        _close(t["min_prob"], case["prob_min"], 1e-10)
        seen = t["n_at_level"].to_numpy() > 0
        _close(t["mean_Y(d)"][seen], np.array(case[est], float)[seen], 1e-10)


# ----------------------------------------------------------- ivmte_bounds
@pytest.mark.parametrize("case", R["ivmte_prte"], ids=lambda c: str(c["shift"]))
def test_ivmte_bounds_prte_is_ivmte_with_custom_weights(case):
    df = _csv("ivmte_bounds_discrete.csv")
    p = df.groupby("zb")["d"].transform("mean").to_numpy()
    policy = p + np.array(case["shift"])[df["zb"].to_numpy()]
    out = sp.ivmte_bounds(
        "y",
        "d",
        ["zb"],
        data=df,
        target="prte",
        policy_prob=policy,
        basis_degree=case["degree"],
        bounds_outcome=(0.0, 1.0),
        criterion_tol=case["criterion_tol"],
        include_bmw_point=False,
    )
    _close([out.lower_bound, out.upper_bound], [case["lower"], case["upper"]], 1e-8)


# -------------------------------------------------- marginal_policy_effect
def test_marginal_policy_effect_over_trajectories_with_a_factor():
    ref = R["mpe"]
    df = _csv("parts_m2_misc_mpe.csv")
    r = sp.marginal_policy_effect(
        df,
        "y",
        "a",
        ["x", "g1", "g2"],
        horizon=ref["horizon"],
        trajectory="id",
        time="t",
    )
    assert (r.n_obs, r.detail["hac_lags"]) == (ref["n"], ref["lags"])
    _close(r.estimate, ref["estimate"], 1e-8)
    # R: NeweyWest on the series padded with zeros between trajectories
    assert abs(ref["pad_mean"]) < 1e-12
    _close(r.se, ref["se"], 1e-8)


# ------------------------------------------------------ identify_transport
def test_identify_transport_with_several_nodes_sets_and_latent_confounders():
    """150 random selection diagrams on five variables with two selection
    nodes: two outcomes, two treatments, a latent confounder."""
    n_yes = 0
    for t in R["transport"]:
        r = sp.identify_transport(
            sp.dag("; ".join(t["edges"])),
            treatment=t["treatment"],
            outcome=t["outcome"],
            selection_nodes=["S1", "S2"],
        )
        n_yes += r.transportable
        assert r.transportable == t["identifiable"], (t, r.formula)
    assert 20 < n_yes < len(R["transport"]) - 20


# ---------------------------------------------------------------- prod_fn
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_prod_fn_translog_solves_the_moments_prodest_stops_short_of():
    """Stata ``prodest, acf translog`` returns another number for every seed:
    its random start and its search stop at a criterion of 1e-5 to 1e-4 where
    five moments in five parameters have exact roots. Going downhill from
    where it stops ends in one of the roots StatsPAI lists."""
    from scipy.optimize import minimize

    from statspai.structural.production import op_lp_acf as mod

    stata = _csv("parts_m2_misc_Stata.csv")
    panel = _csv("prodest_panel.csv")
    kw = dict(output="y", free="l", state="k", proxy="m", polynomial_degree=2)
    fit = sp.prod_fn(panel, method="acf", functional_form="translog", **kw)
    df = mod._prepare_panel(panel, "y", ["l"], ["k"], "m", "id", "year")
    stage = mod._ACFStage2(df, "y", ["l"], ["k"], "m", 2, 3, "translog")
    names = ["l", "k", "ll", "kk", "lk"]
    ours = np.array([fit.coef[c] for c in names])
    roots = np.array(fit.diagnostics["acf_roots"])
    assert stage.crit(ours) < 1e-25
    assert all(stage.crit(r) < 1e-20 for r in roots)
    # StatsPAI's translog puts 1/2 on the squares
    stops = stata[names].to_numpy() * [1, 1, 2, 2, 1]
    assert all(stage.crit(b) > 1e-5 for b in stops)
    for _, g in stata.groupby("optimizer"):
        assert abs(g["l"].iloc[0] / g["l"].iloc[1] - 1) > 0.01
    # the default optimiser stays at its start: between two seeds the first
    # four coefficients move by one and the same random number
    nm = stata[stata["optimizer"] == "nm"][["l", "k", "ll", "lk"]].to_numpy()
    _close(nm[0] - nm[1], np.full(4, nm[0, 0] - nm[1, 0]), 1e-9)
    end = minimize(
        lambda b: 1e6 * stage.crit(b),
        stops[-1],
        method="BFGS",
        options={"gtol": 1e-9, "maxiter": 5000},
    ).x
    assert np.abs(roots - end).max(axis=1).min() < 1e-3
