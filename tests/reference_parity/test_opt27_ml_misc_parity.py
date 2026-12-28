"""Options of the meta-learner, policy, dynamic-regime and text tools.

Reference numbers from ``_fixtures/_generate_opt27_ml_misc_R.R``: least squares
and logit fits per fold with ``sandwich`` errors (``metalearner``), ``GenericML``
(``gate_test``, ``blp_test``), ``grf`` on clipped scores (``cate_eval``),
``ivreg`` (``a_learning``, ``snmm`` with binding propensity bounds),
``markovchain`` and ``NeweyWest`` (long-run values and marginal effects),
``policytree`` (``split_step``) and a bootstrap over given rows
(``llm_annotator_correct``). What has no reference is checked as an identity
with a call that has one.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

import statspai as sp
from statspai.core._sklearn_compat import logistic_regression
from statspai.exceptions import AssumptionWarning, MethodIncompatibility

FIX = Path(__file__).parent / "_fixtures"
# closed forms on the same bytes
TIGHT = 1e-9
# a logistic regression by L-BFGS or Newton stopped at a gradient of 1e-10
LOGIT = 1e-7


@pytest.fixture(scope="module")
def ref():
    return json.loads((FIX / "opt27_ml_misc_R.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "opt27_ml_misc.csv")


def _lin():
    return LinearRegression()


def _quad():
    return make_pipeline(PolynomialFeatures(2, include_bias=False), _lin())


def _logit():
    return logistic_regression(
        C=np.inf, solver="newton-cholesky", tol=1e-12, max_iter=500
    )


def _meta(data, learner, outcome, **options):
    return sp.metalearner(
        data,
        y="y",
        treat="d",
        covariates=["x1", "x2"],
        learner=learner,
        outcome_model=outcome,
        propensity_model=_logit(),
        fold_indices=data["fold"].to_numpy(),
        n_folds=3,
        **options,
    )


# ------------------------------------------------------------- metalearner
@pytest.mark.parametrize("which", ["single", "pair"])
def test_metalearner_robust_and_clustered_errors(ref, data, which):
    want = ref["metalearner"][which]
    learner, outcome = ("dr", _lin()) if which == "single" else ("t", (_lin(), _quad()))
    robust = _meta(data, learner, outcome, vce="robust")
    clustered = _meta(data, learner, outcome, vce="cluster g")
    for fit, se in ((robust, "robust"), (clustered, "cluster")):
        assert fit.estimate == pytest.approx(want["ate"], rel=LOGIT)
        assert fit.se == pytest.approx(want[se], rel=LOGIT)
    named = _meta(data, learner, outcome, cluster="g")
    assert (named.estimate, named.se) == (clustered.estimate, clustered.se)


def test_metalearner_pairs_of_models(ref, data):
    """A (control, treated) pair gives each arm its own learner."""
    t = _meta(data, "t", (_lin(), _quad()))
    np.testing.assert_allclose(
        t.model_info["cate"], ref["metalearner"]["t_cate"], rtol=TIGHT
    )
    x = _meta(data, "x", (_lin(), _quad()), cate_model=(_lin(), _quad()))
    np.testing.assert_allclose(
        x.model_info["cate"], ref["metalearner"]["x_cate"], rtol=LOGIT, atol=LOGIT
    )
    for learner in ("s", "r", "dr"):
        with pytest.raises(MethodIncompatibility, match="pair"):
            _meta(data, learner, (_lin(), _quad()))


# ------------------------------------------------- gate_test and blp_test
@pytest.mark.parametrize("groups", [3, 5])
def test_gate_test_groups_and_in_sample_proxy(ref, data, groups):
    want = np.array(ref["generic"][f"gates_{groups}"])
    fit = _meta(data, "t", (_lin(), _quad()))
    arguments = dict(
        n_groups=groups,
        y="y",
        treat="d",
        covariates=["x1", "x2"],
        propensity=np.array(ref["generic"]["propensity"]),
    )
    out = sp.gate_test(fit, data, "cate", proxy="in_sample", **arguments)
    assert out["proxy_source"] == "in_sample"
    # columns of GenericML: estimate, lower, upper, standard error, z
    np.testing.assert_allclose(out["gate_table"]["gate"], want[:-1, 0], rtol=TIGHT)
    np.testing.assert_allclose(out["gate_table"]["se"], want[:-1, 3], rtol=TIGHT)
    assert out["top_vs_bottom_diff"] == pytest.approx(want[-1, 0], rel=TIGHT)
    assert out["top_vs_bottom_se"] == pytest.approx(want[-1, 3], rel=TIGHT)


def test_blp_test_in_sample_proxy(ref, data):
    want = np.array(ref["generic"]["blp"])
    out = sp.blp_test(
        _meta(data, "t", (_lin(), _quad())),
        data,
        "y",
        "d",
        ["x1", "x2"],
        propensity=np.array(ref["generic"]["propensity"]),
        proxy="in_sample",
    )
    np.testing.assert_allclose([out["beta1"], out["beta2"]], want[:, 0], rtol=TIGHT)
    np.testing.assert_allclose(
        [out["beta1_se"], out["beta2_se"]], want[:, 3], rtol=TIGHT
    )


def test_n_folds_is_the_number_of_folds_of_the_cross_fit(data):
    """``n_folds`` of the two tests only says how many parts the proxy and the
    propensity are fitted on: as many parts as rows leave one out, which has a
    closed form for least squares."""
    small = data.head(60)
    fit = sp.metalearner(
        small, y="y", treat="d", covariates=["x1", "x2"], learner="t",
        outcome_model=_lin(), propensity_model=_logit(),
    )  # fmt: skip
    X = np.column_stack([np.ones(60), small[["x1", "x2"]]])
    y, d = small["y"].to_numpy(), small["d"].to_numpy()
    proxy = np.empty(60)
    for i in range(60):
        rest = np.arange(60) != i
        arm = [
            X[i]
            @ np.linalg.lstsq(X[rest & (d == a)], y[rest & (d == a)], rcond=None)[0]
            for a in (0, 1)
        ]
        proxy[i] = arm[1] - arm[0]
    options = dict(
        y="y", treat="d", covariates=["x1", "x2"], propensity=np.full(60, 0.5)
    )
    for test, first in ((sp.blp_test, ()), (sp.gate_test, ("cate",))):
        ours = test(fit, small, *first, n_folds=60, **options)
        want = test(fit, small, *first, proxy=proxy, **options)
        key, se = ("beta2", "beta2_se")
        if test is sp.gate_test:
            key, se = "top_vs_bottom_diff", "top_vs_bottom_se"
        assert ours[key] == pytest.approx(want[key], rel=1e-8)
        assert ours[se] == pytest.approx(want[se], rel=1e-8)


# --------------------------------------------------------------- cate_eval
@pytest.mark.parametrize("clip", ["0", "0.02", "0.2", "0.3"])
def test_cate_eval_clip(ref, data, clip):
    want = ref["cate_eval"][clip]
    p = np.array(ref["generic"]["propensity"])
    k = float(clip)
    assert int(((p < k) | (p > 1 - k)).sum()) == want["cut"]
    treated, control = (data[data["d"] == a] for a in (1, 0))
    X = ["x1", "x2"]
    out = sp.cate_eval(
        np.array(ref["metalearner"]["t_cate"]),
        data["y"].to_numpy(),
        data["d"].to_numpy(),
        e_hat=p,
        mu1_hat=_quad().fit(treated[X], treated["y"]).predict(data[X]),
        mu0_hat=_lin().fit(control[X], control["y"]).predict(data[X]),
        clip=k,
    )
    assert out.autoc == pytest.approx(want["autoc"], rel=TIGHT)
    assert out.qini == pytest.approx(want["qini"], rel=TIGHT)


# ------------------------------------------------- a_learning() and snmm()
STAGES = dict(actions=["a1", "a2"], stage_covariates=[["x1"], ["s2"]])


@pytest.mark.parametrize("name", ["a_learning", "snmm"])
def test_binding_propensity_bounds(ref, data, name):
    want = ref["regime"][name]
    assert min(want["cut"]) > 50  # the bounds matter at both stages
    fit = getattr(sp, name)(
        data, y="z", propensity_bounds=tuple(ref["regime"]["bounds"]), **STAGES
    )
    ours = fit.psi if name == "a_learning" else fit.blip_params
    for a, b in zip(ours, want["psi"]):
        np.testing.assert_allclose(a, b, rtol=TIGHT)
    if name == "a_learning":
        assert fit.value == pytest.approx(want["value"], rel=TIGHT)


@pytest.mark.parametrize("name", ["a_learning", "snmm"])
def test_the_blip_does_not_depend_on_the_origin_of_the_outcome(data, name):
    """Until 1.66 the equations had no intercept, and with propensities cut off
    at the default bounds a constant added to the outcome moved the blip."""
    far = data.assign(z=data["z"] + 1000.0)
    a, b = (getattr(sp, name)(d, y="z", **STAGES) for d in (data, far))
    key = "psi" if name == "a_learning" else "blip_params"
    for one, two in zip(getattr(a, key), getattr(b, key)):
        np.testing.assert_allclose(one, two, rtol=1e-8)


# ------------------------------------ mdp_policy_value, marginal_policy_effect
def _mdp():
    return pd.read_csv(FIX / "opt27_ml_misc_mdp.csv")


def test_mdp_policy_value_over_trajectories_in_any_order(ref):
    d = _mdp()
    for action in (0, 1):
        fit = sp.mdp_policy_value(
            d, "y", "a", ["x"], policy=action, trajectory="id", time="t"
        )
        assert fit.n_obs == len(d) - 3  # no transition across trajectories
        want = ref["mdp"][f"always{action}"]
        assert fit.value == pytest.approx(want, rel=TIGHT)


def test_marginal_policy_effect_hac_lags(ref):
    want = ref["marginal"]
    assert abs(want["pad_mean"]) < 1e-12
    for lags in (2, 5, 12):
        fit = sp.marginal_policy_effect(
            _mdp(), "y", "a", ["x"], horizon=2, trajectory="id", time="t",
            hac_lags=lags,
        )  # fmt: skip
        assert fit.n_obs == want["n"]
        assert fit.estimate == pytest.approx(want["estimate"], rel=LOGIT)
        assert fit.se == pytest.approx(want[f"lags_{lags}"], rel=LOGIT)


@pytest.mark.parametrize("function", ["mdp", "marginal"])
def test_periods_that_repeat_or_are_absent(function):
    d = _mdp()

    def run(frame, **options):
        if function == "mdp":
            return sp.mdp_policy_value(frame, "y", "a", ["x"], policy=1, **options)
        return sp.marginal_policy_effect(frame, "y", "a", ["x"], horizon=1, **options)

    # without the trajectories the rows of three systems would be chained
    with pytest.raises(MethodIncompatibility, match="repeat a value of 't'"):
        run(d.assign(t=d["t"] - 10 * d["id"]), time="t")
    both = dict(trajectory="id", time="t")
    with pytest.raises(MethodIncompatibility, match="within a trajectory"):
        run(pd.concat([d, d.head(1)]), **both)
    # a hole is read as if the periods around it were neighbours: say so
    hole = d[~((d["id"] == 1) & d["t"].isin([40, 41]))]
    with pytest.warns(AssumptionWarning, match="1 step.s. of 't' are not 1"):
        run(hole, **both)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run(d, **both)
        run(d.assign(t=5 * d["t"]), **both)  # every fifth year


# ------------------------------------------------------------- policy_tree
def test_split_step(ref):
    """The best value among trees of the same splits ``policytree`` looks at."""
    d = pd.read_csv(FIX / "policytree_multi.csv")
    d["arm"], d["y"] = np.arange(len(d)) % 3, 0.0
    d["two"] = d["arm"] % 2
    options = dict(
        covariates=["x1", "x2", "x3", "x4"], search="exact",
        value_evaluation="in_sample",
    )  # fmt: skip
    three = d[["g0", "g1", "g2"]].to_numpy()
    two = (d["g1"] - d["g0"]).to_numpy()
    values = set()
    for case in ref["split_step"]:
        size = dict(
            max_depth=case["depth"],
            min_leaf_size=case["size"],
            split_step=case["step"],
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the in-sample value, as asked
            many = sp.policy_tree(d, "y", "arm", scores=three, **options, **size)
            pair = sp.policy_tree(d, "y", "two", scores=two, **options, **size)
        assert many["value_policy"] == pytest.approx(case["three"], rel=1e-12)
        assert pair["value_policy"] == pytest.approx(case["two"], rel=1e-12)
        values.add(round(case["two"], 10))
    assert len(values) > 6  # the option binds


def test_policy_tree_names_and_policy_covariates(data):
    """``d`` and ``X`` are ``treat`` and ``covariates``; ``policy_covariates``
    are the columns the tree may split on, whatever the nuisances use."""
    a = sp.policy_tree(data, "y", "d", ["x1", "x2"], policy_covariates=["x2"])
    b = sp.policy_tree(
        data, "y", treat="d", covariates=["x1", "x2"], policy_covariates=["x2"]
    )
    assert a["rules"] == b["rules"]
    assert a["value_policy"] == b["value_policy"]
    assert "x1" not in str(a["rules"]) and "x2" in str(a["rules"])
    c = sp.policy_tree(data, "y", "d", ["x2"], scores=_scores(data))
    e = sp.policy_tree(
        data, "y", "d", ["x1", "x2"], policy_covariates=["x2"], scores=_scores(data)
    )
    assert c["rules"] == e["rules"]


def _scores(data):
    return (data["y"] * (2 * data["d"] - 1) * 2).to_numpy()


# -------------------------------------------------------- policy_targeting
def test_policy_targeting_min_effect(data):
    """A minimum effect is a cost per unit treated: the choice is that at a
    minimum of zero for the effects net of it, which ``maq`` reproduces
    (``test_cate_tools_R_parity.py``)."""
    tau = (data["x1"] - 0.3 * data["x2"]).to_numpy()
    for k in (-0.5, 0.2, 0.9):
        for budget in (30, 400):
            out = sp.policy_targeting(tau, budget=budget, min_effect=k)
            net = sp.policy_targeting(tau - k, budget=budget)
            np.testing.assert_array_equal(out["policy"], net["policy"])
            gain = net["expected_gain"] + k * net["n_treated"]
            assert out["expected_gain"] == pytest.approx(gain, rel=1e-12)


# --------------------------------------------------- llm_annotator_correct
@pytest.mark.parametrize("method", ["hausman", "reliability"])
def test_llm_annotator_bootstrap(ref, method):
    """The bootstrap over the rows numpy draws, redone in R."""
    draws = pd.read_csv(FIX / "opt27_ml_misc_resample.csv").to_numpy()
    rng = np.random.default_rng(7)
    np.testing.assert_array_equal(
        draws, [rng.integers(0, 200, size=200) for _ in range(60)]
    )
    d = pd.read_csv(FIX / "causal_text_annot.csv").iloc[120:320].reset_index(drop=True)
    y, llm, human = (
        ("y_b", "tl_b", "th_b") if method == "hausman" else ("y_c", "sl", "sh")
    )
    arguments = dict(
        annotations_llm=d[llm],
        outcome=d[y],
        annotations_human=d[human],
        covariates=d[["x1"]],
    )
    want = ref["annotator"][method]
    fit = sp.llm_annotator_correct(
        method=method, bootstrap=True, n_bootstrap=60, bootstrap_seed=7, **arguments
    )
    assert fit.annotator_diagnostics["bootstrap"]["n_valid"] == want["draws"]
    assert fit.estimate == pytest.approx(want["estimate"], rel=TIGHT)
    assert fit.se == pytest.approx(want["se"], rel=TIGHT)
    np.testing.assert_allclose(fit.ci, want["ci"], rtol=TIGHT)
    auto = sp.llm_annotator_correct(**arguments)
    assert auto.annotator_diagnostics["method"] == method
    if method == "hausman":
        # a 0/1 label read as a score gives the same regression calibration
        score = sp.llm_annotator_correct(method="reliability", **arguments)
        assert score.estimate == pytest.approx(want["estimate"], rel=TIGHT)
    else:
        with pytest.raises(ValueError, match="discrete class labels"):
            sp.llm_annotator_correct(method="hausman", **arguments)


# --------------------------------------------------------------- conformal
def test_conformal_test_rows_and_dose_grid(data):
    """Given rows get the intervals the same rows get in the sample, and a
    curve over doses is the band at rows with those doses; both are compared
    with ``cfcausal`` (``test_conformal_strata_parity.py`` and
    ``test_conformal_cfcausal_r_parity.py``)."""
    d = data.assign(grp=(data["x2"] > 0).astype(int))
    fair = dict(y="y", treat="d", covariates=["x1", "x2"], protected="grp", seed=3)
    whole = sp.conformal_fair_ite(d, **fair)
    some = d.iloc[::7]
    part = sp.conformal_fair_ite(d, test_data=some, **fair)
    np.testing.assert_allclose(part.intervals, whole.intervals[::7], rtol=1e-12)
    np.testing.assert_allclose(
        part.point_estimate, whole.point_estimate[::7], rtol=1e-12
    )

    stages = dict(
        y_per_stage=["s2", "z"],
        treat_per_stage=["a1", "a2"],
        history_per_stage=[["x1"], ["x1", "a1", "s2"]],
        seed=3,
    )
    whole = sp.conformal_ite_multidp(d, **stages)
    part = sp.conformal_ite_multidp(d, test_data=some, **stages)
    for a, b in zip(part.intervals_per_stage, whole.intervals_per_stage):
        np.testing.assert_allclose(a, b[::7], rtol=1e-12)
    np.testing.assert_allclose(
        part.cumulative_interval, whole.cumulative_interval[::7], rtol=1e-12
    )

    grid = [-1.0, 0.25, 2.0]
    base = dict(y="y", treatment="x1", covariates=["x2"], estimator=_quad())
    rows = d.head(4)
    curves = sp.conformal_continuous(d, test_data=rows, dose_grid=grid, **base)
    for dose in grid:
        at = sp.conformal_continuous(d, test_data=rows.assign(x1=dose), **base)
        ours = curves.dose_curves.query("dose == @dose")
        for column in ("prediction", "lo", "hi"):
            np.testing.assert_allclose(ours[column], at.predictions[column], rtol=1e-12)


# ---------------------------------------------------------------- fairness
def test_fairness_audit_passes_its_options_on(data):
    d = data.assign(pred=(data["x1"] > 0).astype(int), label=data["d"])
    d["grp"] = (d["x2"] > 0).astype(int)

    def predictor(f):
        return (f["x1"] + 0.4 * f["grp"]).to_numpy()

    def scm(f, value):
        return f.assign(grp=value)

    def audit(**options):
        return sp.fairness_audit(
            d, predictions="pred", protected="grp", labels="label", **options
        )

    whole = audit(
        predictor=predictor, scm_intervention=scm, alternative_values=[1], threshold=0.3
    )
    alone = sp.counterfactual_fairness(
        d, predictor, protected="grp", scm_intervention=scm, alternative_values=[1],
        threshold=0.15,
    )  # fmt: skip
    ours = whole.counterfactual_fairness
    assert (ours.value, ours.passes) == (alone.value, alone.passes)
    # known: everyone outside group 1 moves by 0.4
    assert ours.value == pytest.approx(0.4 * (d["grp"] == 0).mean(), rel=1e-12)
    both = audit(predictor=predictor, scm_intervention=scm)
    assert both.counterfactual_fairness.value == pytest.approx(0.4, rel=1e-12)
    gaps = (whole.demographic_parity, whole.equalized_odds)
    for gap in gaps:
        assert gap.threshold == 0.3 and gap.passes == (gap.value <= 0.3)
    for half in (
        dict(predictor=predictor),
        dict(scm_intervention=scm),
        dict(alternative_values=[1]),
    ):
        with pytest.raises(MethodIncompatibility, match="needs both"):
            audit(**half)


# ----------------------------------------------------------- causal_forest
def test_causal_forest_outcome_model(data):
    """``model_y`` replaces the regression forest behind ``Y.hat``: the forest
    is that with its out-of-fold predictions given as ``Y_hat=``. With as many
    folds as rows least squares has them in closed form."""
    d = data.head(120)
    X, y = d[["x1", "x2"]].to_numpy(), d["y"].to_numpy()
    options = dict(n_estimators=40, random_state=1, W_hat=np.full(120, 0.5), n_jobs=1)
    own = sp.causal_forest(
        Y=y, T=d["d"].to_numpy(), X=X, model_y=_lin(), nuisance_folds=120, **options
    )
    design = np.column_stack([np.ones(120), X])
    hat = design @ np.linalg.pinv(design)
    left_out = y - (y - hat @ y) / (1 - np.diag(hat))
    given = sp.causal_forest(Y=y, T=d["d"].to_numpy(), X=X, Y_hat=left_out, **options)
    np.testing.assert_allclose(own.effect(X), given.effect(X), rtol=1e-9)
