"""Options of the post-fit functions of a causal forest with two-way fixed
effects against R (didimputation 0.5.1, fixest 0.14.0, sandwich 3.1.1, grf
2.6.1, policytree 1.2.4) and Stata 18 ``did_imputation``.

``_fixtures/opt27_fe_forest.csv`` is an unbalanced staggered panel of 66 pairs
of 12 members. Its column ``tau`` stands in for the out-of-bag predictions
and ``prio`` (with ties) for the priorities, so nothing depends on how a forest
was grown: every number below is a linear functional of the outcome with the
weights of ``did_imputation``. How the variance rule ``'forest'`` and the dyadic
variance are read off that program is explained in the two generators.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
R = json.loads((FIX / "opt27_fe_forest_R.json").read_text(encoding="utf-8"))
STATA = pd.read_csv(FIX / "opt27_fe_forest_Stata.csv")
D = pd.read_csv(FIX / "opt27_fe_forest.csv")
MEMBERS = D[["a", "b"]].to_numpy()
CONTROLS = {"no": "none", "yes": ["x2", "z"]}
pytestmark = pytest.mark.filterwarnings("ignore")


def _fit(data, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.causal_forest(
            data=data, y="y", d="d", id="unit", time="time", fe="twoway",
            n_estimators=40, random_state=0, **options,
        )  # fmt: skip


@pytest.fixture(scope="module")
def forest():
    zeros = np.zeros(len(D))
    # w= takes the control along; zero nuisances leave y and d as they are
    cf = _fit(D, x=["x1", "x2"], w=["z"], Y_hat=zeros, W_hat=zeros)
    cf._oob_tau = D["tau"].to_numpy()
    return cf


def close(got, want, rtol=1e-8):
    np.testing.assert_allclose(np.ravel(got), np.ravel(want), rtol=rtol, atol=1e-12)


def _controls(forest, use):
    return D[CONTROLS[use]].to_numpy() if use == "yes" else "none"


@pytest.mark.parametrize("controls", ["no", "yes"])
@pytest.mark.parametrize("variance", ["bjs", "forest"])
def test_att_and_group_atts(forest, variance, controls):
    key = variance + ("_controls" if controls == "yes" else "")
    options = dict(variance=variance, covariates=_controls(forest, controls))
    att = sp.average_treatment_effect(forest, target_sample="treated", **options)
    close([att["estimate"], att["se"]], R["att"][key])
    kept = sp.forest_group_effects(forest, by=D["keep"].to_numpy(), **options)
    close(kept.loc[1, ["estimate", "se"]].astype(float), R["subset"][key])
    assert kept.loc[1, "n_rows"] == R["subset"]["n"]
    # min_rows leaves out the small years and moves no other number
    years = sp.forest_group_effects(
        forest, by=D["time"].to_numpy(), min_rows=11, **options
    )
    large = np.array(R["n_years"]) >= 11
    assert 0 < large.sum() < 6
    assert years["n_rows"].tolist() == np.array(R["n_years"])[large].tolist()
    close(years[["estimate", "se"]], np.array(R["years"][key])[large])


def test_auto_takes_the_covariates_that_vary_within_units(forest):
    """x1 does not, so 'auto' is x2 (an effect modifier) and z (a control)."""
    att = sp.average_treatment_effect(
        forest, target_sample="treated", variance="bjs", covariates="auto"
    )
    close([att["estimate"], att["se"]], R["att"]["bjs_controls"])
    years = sp.forest_group_effects(
        forest, by=D["time"].to_numpy(), variance="bjs", covariates="auto"
    )
    close(years[["estimate", "se"]], R["years"]["bjs_controls"])


def _stata(weight, variance, controls, cluster="unit"):
    hit = STATA[
        (STATA["weight"] == weight)
        & (STATA["rule"] == variance)
        & (STATA["controls"] == controls)
        & (STATA["cluster"] == cluster)
    ]
    assert len(hit) == 1
    return hit[["estimate", "se"]].iloc[0].to_numpy()


@pytest.mark.parametrize("target", ["AUTOC", "QINI"])
@pytest.mark.parametrize("controls", ["no", "yes"])
@pytest.mark.parametrize("variance", ["bjs", "forest"])
def test_rate_and_its_imputation_variance(forest, variance, controls, target):
    options = dict(
        target=target,
        priorities=D["prio"].to_numpy(),
        variance=variance,
        covariates=_controls(forest, controls),
    )
    got = sp.rate(forest, se_method="imputation", **options)
    want = _stata("u_" + target.lower(), variance, controls)
    close([got["estimate"], got["se"]], want)
    assert sp.rate(forest, **options)["se"] == got["se"]  # se_method='auto'
    if controls == "yes":
        auto = sp.rate(forest, **{**options, "covariates": "auto"})
        close([auto["estimate"], auto["se"]], want)


@pytest.mark.parametrize("target", ["AUTOC", "QINI"])
def test_rate_curve_and_influence_variance(forest, target):
    """The curve on q_grid = 4 points is grf's. grf has only the half-sample
    bootstrap for the standard error (5,000 draws of whole units here: 1
    percent of noise), which differs from the influence function by terms of
    order one over the number of treated units (49): 10 percent is allowed.
    Half of the priorities are tied; with the spread inside the ties left out,
    as before 1.67.0, the standard error was 33 percent too small."""
    ref = R["rate"][target]
    options = dict(target=target, priorities=D["prio"].to_numpy(), q_grid=4)
    got = sp.rate(forest, se_method="influence", **options)
    close(got["estimate"], ref["estimate"])
    close(got["toc_curve"][[0, 1, 3], 1], ref["toc"])
    assert got["se"] == pytest.approx(ref["bootstrap_se"], rel=0.1)
    with pytest.raises(sp.exceptions.MethodIncompatibility, match="half-sample|must"):
        sp.rate(forest, se_method="half_sample", **options)


@pytest.mark.parametrize("variance", ["bjs", "forest"])
def test_dyadic_variance(forest, variance):
    options = dict(variance=variance, members=MEMBERS, cluster="dyadic")
    one = sp.forest_group_effects(forest, by=np.ones(len(D)), **options)
    close(one["se"], R["dyadic"][f"att_{variance}"])
    got = sp.rate(forest, priorities=D["prio"].to_numpy(), **options)
    close(got["se"], _stata("u_autoc", variance, "no", "dyadic")[1])
    by_member = sp.forest_group_effects(forest, **options)
    close(by_member.loc["C", "estimate"], R["dyadic"]["member_a"])
    coarse = sp.forest_group_effects(
        forest, variance="forest", cluster=(D["unit"] % 5).to_numpy()
    )
    close(coarse[["estimate", "se"]], R["att"]["cluster5"])


@pytest.mark.parametrize("controls", ["no", "yes"])
def test_imputation_calibration(forest, controls):
    # 1e-6: Stata iterates for the weights of the first row, observed 4e-8
    options = dict(covariates=_controls(forest, controls))
    table = sp.calibration_test(forest, method="imputation", **options)
    rows = {
        "mean_forest_prediction": "w_mean",
        "differential_forest_prediction": "w_dev",
    }
    for row, weight in rows.items():
        want = _stata(weight, "forest", controls)
        close(table.loc[row, ["coef", "se"]].astype(float), want, 1e-6)
        if controls == "yes":
            auto = sp.test_calibration(forest, method="imputation", covariates="auto")
            close(auto.loc[row, ["coef", "se"]].astype(float), want, 1e-6)
    # calibrate_cate applies that line to the predictions
    cal = sp.calibrate_cate(forest, method="imputation", **options)
    b1, b2 = _stata("w_mean", "forest", controls), _stata("w_dev", "forest", controls)
    tau, centre = D["tau"], D.loc[D["d"] == 1, "tau"].mean()
    want = b1[0] * centre + b2[0] * (tau - centre)
    np.testing.assert_allclose(cal["cate"], want, rtol=1e-6, atol=1e-7)
    close(cal["beta_differential_se"], b2[1], 1e-6)


@pytest.mark.parametrize("vce", ["HC0", "HC1", "HC2", "HC3"])
def test_within_calibration(forest, vce):
    table = sp.test_calibration(forest, method="within", vce=vce)
    close(table["coef"], R["within"]["coef"])
    close(table["se"], R["within"][vce])
    if vce == "HC3":
        cal = sp.calibrate_cate(forest, method="within")
        close(cal["beta_differential"], R["within"]["coef"][1])


@pytest.mark.parametrize("n_groups", [2, 3])
def test_pretrends_by_quantile_group(forest, n_groups):
    ref = R["pretrend"][f"g{n_groups}"]
    out = sp.cate_pretrend_test(forest, n_groups=n_groups, leads=2)
    close(out["coefficients"]["coef"], ref["coef"])
    close(out["coefficients"]["se"], ref["se"])
    close(out["joint_zero"]["stat"], ref["joint"])


def test_policy_tree_leaf_covariate_and_clusters():
    """One split of ``fe_forest_ops.csv`` (its column ``train``): the leaf of
    80 rows moves the split; z enters both untreated models; the standard
    errors are clustered by 20 groups of units."""
    data, ref = pd.read_csv(FIX / "fe_forest_ops.csv"), R["policy"]
    cf = _fit(data, x=["x1", "x2"])
    out = sp.forest_policy_tree(
        cf, depth=1, cost=0.2, n_splits=1, random_state=3, min_leaf_size=80,
        covariates=data[["z"]].to_numpy(), cluster=(data["unit"] % 20).to_numpy(),
    )  # fmt: skip
    assert out["policy_covariates"][out["tree"]["feature"]] == ref["variable"]
    assert out["tree"]["threshold"] == pytest.approx(ref["value"], rel=1e-12)
    assert abs(ref["value"] - ref["free"]) > 1e-3
    np.testing.assert_array_equal(out["policy"], ref["policy"])
    share = ref["share"]
    close(out["share_treated"], share)
    close(out["value"]["estimate"] + 0.2 * share, share * ref["estimate"][0])
    close(out["value"]["se"], share * ref["se"][0])
    close(out["value_treat_all"]["estimate"] + 0.2, ref["estimate"][1])
    close(out["value_treat_all"]["se"], ref["se"][1])


SPLIT_OPTIONS = {
    "default": {},
    "qini": dict(target="QINI"),
    "share": dict(train_frac=0.4),
    "variance": dict(variance="forest"),
    "cluster": dict(cluster=(D["unit"] % 25).to_numpy()),
    "names": dict(covariates=["x2"]),
    "array": dict(covariates=D[["z"]].to_numpy()),
    "influence": dict(se_method="influence"),
    "grid": dict(q_grid=7),
    "members": dict(members=MEMBERS),
    "member clusters": dict(members=MEMBERS, cluster=(D["unit"] % 25).to_numpy()),
}


def _halves(cf, options, seed):
    from statspai.forest.forest_heterogeneity import _refit_halves

    share, members = options.get("train_frac", 0.5), options.get("members")
    halves = _refit_halves(cf, members, share, seed, "test")
    rows = halves.in_eval
    own = {
        k: v[rows] if isinstance(v, np.ndarray) else v
        for k, v in options.items()
        if k not in ("train_frac", "se_method", "q_grid", "target")
    }
    if "members" in options:
        own.setdefault("cluster", "dyadic")
    return halves, own


@pytest.mark.parametrize("name", SPLIT_OPTIONS)
def test_rate_split_is_rate_on_the_other_half(name):
    """Every option reaches sp.rate, which is compared above, on the rows of
    the evaluation half; the result is the median over the splits."""
    options, cf = SPLIT_OPTIONS[name], _fit(D, x=["x1", "x2"], w=["z"])
    parts = []
    for seed in (4, 5, 6):
        halves, own = _halves(cf, options, seed)
        prio = halves.train.effect(D.loc[halves.in_eval, ["x1", "x2"]].to_numpy())
        extra = {
            k: options[k] for k in ("se_method", "q_grid", "target") if k in options
        }
        parts.append(
            sp.rate(halves.evaluate, priorities=prio, alpha=0.025, **own, **extra)
        )
    got = sp.rate_split(cf, n_splits=3, random_state=4, **options)
    for key in ("estimate", "se", "ci_low", "ci_high"):
        close(got[key], np.nanmedian([p[key] for p in parts]), 1e-12)
    curve = np.median([p["toc_curve"][:, 1] for p in parts], axis=0)
    close(got["toc_curve"][:, 1], curve, 1e-12)
    single = sp.rate_split(cf, n_splits=1, random_state=4, **options)
    close(single["estimate"], parts[0]["estimate"], 1e-12)


@pytest.mark.parametrize(
    "name", ["share", "variance", "cluster", "names", "array", "members"]
)
def test_policy_tree_prices_with_the_options_of_group_effects(name):
    """Treating every cell is worth the group ATT of all cells, which is
    compared above, with the same options on the evaluation half."""
    options, cf = SPLIT_OPTIONS[name], _fit(D, x=["x1", "x2"], w=["z"])
    halves, own = _halves(cf, options, 4)
    if name == "members":
        own.pop("cluster")  # the pair is the cluster unless 'dyadic' is asked for
    own.setdefault("variance", "bjs")
    ref = sp.forest_group_effects(
        halves.evaluate, by=np.ones(int(halves.in_eval.sum())), **own
    )
    got = sp.forest_policy_tree(cf, depth=1, n_splits=1, random_state=4, **options)
    value = got["value_treat_all"]
    close([value["estimate"], value["se"]], ref[["estimate", "se"]], 1e-12)


def test_half_sample_errors_of_a_split_without_fixed_effects():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(300, 2))
    T = rng.integers(0, 2, 300)
    Y = X[:, 1] + T * (1 + X[:, 0]) + rng.normal(size=300)
    cf = sp.causal_forest(Y=Y, T=T, X=X, n_estimators=60, random_state=0)
    kinds = ("influence", "half_sample")
    a, b = (sp.rate_split(cf, n_splits=1, random_state=2, se_method=k) for k in kinds)
    assert a["estimate"] == b["estimate"]
    # 200 half samples: a standard error with a relative error of 5 percent
    assert b["se"] == pytest.approx(a["se"], rel=0.25)
    assert sp.rate_split(cf, n_splits=1, random_state=2)["se"] == a["se"]


def test_training_arrays_can_be_given():
    """X, Y and T are the training sample: passing it changes nothing."""
    rng = np.random.default_rng(5)
    X = rng.normal(size=(300, 2))
    T = rng.integers(0, 2, 300).astype(float)
    Y = X[:, 1] + T * (1 + X[:, 0]) + rng.normal(size=300)
    cf = sp.causal_forest(Y=Y, T=T, X=X, n_estimators=60, random_state=0)
    prio = X[:, 0]
    a, b = sp.rate(cf, priorities=prio), sp.rate(cf, X, Y, T, priorities=prio)
    assert (a["estimate"], a["se"]) == (b["estimate"], b["se"])
    pd.testing.assert_frame_equal(
        sp.test_calibration(cf), sp.test_calibration(cf, X, Y, T)
    )
    # honest_variance(X=) is documented to describe the predictions at X: the
    # spread of half-sample means of fixed numbers is sd / sqrt(n)
    tau = cf.effect(X[:80])
    spread = sp.honest_variance(cf, X=X[:80], n_splits=4000, seed=1)
    assert spread["ate"] == pytest.approx(tau.mean(), rel=1e-12)
    # 4,000 draws: 1.1 percent of noise
    assert spread["se"] == pytest.approx(tau.std(ddof=1) / 80**0.5, rel=0.05)
    with pytest.raises(sp.exceptions.StatsPAIError):
        sp.rate(cf, X[::-1], Y, T, priorities=prio)


def _leave_one_out(estimate, rows):
    values = np.array([estimate(np.delete(np.arange(rows), i)) for i in range(rows)])
    return np.sqrt((rows - 1) * np.var(values, axis=0))


def test_standard_errors_with_tied_priorities():
    """No program has these standard errors in closed form. The delete-one
    jackknife of the estimates, which grf gives as well, is a second route to
    the same first-order variance: with 400 rows on five levels of the
    priority the two differ by less than 3 percent."""
    from statspai.forest.forest_inference import (
        _weighted_rate_from_scores,
        _weighted_rate_influence_se,
    )

    rng = np.random.default_rng(8)
    n, grid = 400, np.array([0.3, 0.7, 1.0])
    prio = rng.integers(0, 5, n).astype(float)
    treat = rng.integers(0, 2, n).astype(float)
    y = 0.4 * prio * treat + rng.normal(size=n)
    flat = dict(e_hat=np.full(n, 0.5), mu1_hat=0.4 * prio, mu0_hat=np.zeros(n))

    def fit(rows):
        own = {k: v[rows] for k, v in flat.items()}
        return sp.cate_eval(prio[rows], y[rows], treat[rows], q_grid=10, **own)

    full = fit(np.arange(n))
    curve = full.toc_curve

    def numbers(rows):
        r = fit(rows)
        return [r.autoc, r.qini, *r.toc_curve["toc"].iloc[[2, 6]]]

    want = _leave_one_out(numbers, n)
    got = [full.autoc_se, full.qini_se, *curve["se"].iloc[[2, 6]]]
    np.testing.assert_allclose(got, want, rtol=0.03)

    score = 0.4 * prio + rng.normal(size=n)
    w = rng.uniform(0.5, 2, n)
    for target in ("AUTOC", "QINI"):

        def value(r):
            return _weighted_rate_from_scores(score[r], prio[r], w[r], target, grid)[
                "estimate"
            ]

        got = _weighted_rate_influence_se(score, prio, w, target)
        assert got == pytest.approx(float(_leave_one_out(value, n)), rel=0.03)
