"""Edges and refusals of the marginal-effects toolkit (``sp.datagrid``,
``sp.inferences``, hypotheses by formula, equivalence, cross-contrasts).
Numbers are compared with R in tests/reference_parity/test_me_toolkit_parity.py
and test_inferences_parity.py."""

import pickle

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp

Refused = sp.MethodIncompatibility


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(1)
    n = 240
    d = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "t": rng.integers(0, 2, n),
            "g": rng.choice(["a", "b", "c"], n),
            "firm": np.arange(n) % 20,
        }
    )
    d["y"] = 1 + d.x + d.t + 0.5 * (d.g == "b") + rng.normal(size=n)
    d["w"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-d.x - d.t))).astype(int)
    return d


@pytest.fixture(scope="module")
def ols(data):
    return sp.regress("y ~ x * t + C(g)", data=data)


@pytest.fixture(scope="module")
def logit(data):
    return sp.logit("w ~ x + t", data=data)


# -- hypotheses -------------------------------------------------------------


def test_ratio_hypothesis_is_tested_against_one(logit):
    out = sp.avg_predictions(logit, by="t", hypothesis="ratio ~ reference")
    assert out.attrs["null"] == 1
    np.testing.assert_allclose(
        out["statistic"], (out["estimate"] - 1) / out["std_error"]
    )


def test_formula_hypotheses_agree_with_their_definition(ols):
    p = sp.avg_predictions(ols, by="g")
    m = p["estimate"].to_numpy()
    cases = {
        "difference ~ sequential": [m[1] - m[0], m[2] - m[1]],
        "ratio ~ meandev": list(m / m.mean()),
        "difference ~ meanotherdev": [
            m[0] - (m[1] + m[2]) / 2,
            m[1] - (m[0] + m[2]) / 2,
            m[2] - (m[0] + m[1]) / 2,
        ],
    }
    for formula, expected in cases.items():
        out = sp.hypotheses(p, formula)
        np.testing.assert_allclose(out["estimate"], expected, err_msg=formula)


def test_bad_formulas_are_refused(ols):
    p = sp.avg_predictions(ols, by="g")
    for bad in ("difference ~ nonsense", "quotient ~ reference", "~ reference | zz"):
        with pytest.raises(Refused) as info:
            sp.hypotheses(p, bad)
        assert info.value.recovery_hint


def test_equivalence_is_two_one_sided_tests(ols):
    out = sp.hypotheses(ols, "x = 1", equivalence=(-0.5, 0.5), df="model")
    row = out.iloc[0]
    df = ols.data_info["df_resid"]
    low = stats.t.sf((row["estimate"] + 0.5) / row["std_error"], df)
    high = stats.t.cdf((row["estimate"] - 0.5) / row["std_error"], df)
    assert row["p_value_noninf"] == pytest.approx(low)
    assert row["p_value_nonsup"] == pytest.approx(high)
    assert row["p_value_equiv"] == pytest.approx(max(low, high))
    with pytest.raises(Refused, match="low"):
        sp.avg_slopes(ols, "x", equivalence=(0.5, -0.5))
    with pytest.raises(Refused, match="standard errors"):
        sp.avg_slopes(ols, "x", vcov=False, equivalence=(-0.5, 0.5))
    with pytest.raises(Refused, match="joint"):
        sp.hypotheses(ols, ["x = 0", "t = 0"], joint=True, equivalence=(-1, 1))


# -- comparisons ------------------------------------------------------------


def test_lift_is_ratio_minus_one(logit):
    ratio = sp.avg_comparisons(logit, "t", comparison="ratio")
    lift = sp.avg_comparisons(logit, "t", comparison="lift")
    np.testing.assert_allclose(lift["estimate"], ratio["estimate"] - 1)
    np.testing.assert_allclose(lift["std_error"], ratio["std_error"])


def test_function_of_averages_is_one_row_per_term(logit, data):
    """``comparisons(comparison='ratioavg')`` is one number, not n copies."""
    out = sp.comparisons(logit, "t", comparison="ratioavg")
    assert len(out) == 1
    p1 = logit.predict(data.assign(t=1)).mean()
    p0 = logit.predict(data.assign(t=0)).mean()
    assert out["estimate"].iloc[0] == pytest.approx(p1 / p0)


def test_cross_contrast_moves_both(ols):
    out = sp.avg_comparisons(ols, {"x": 1, "t": None}, cross=True)
    b = ols.params
    # (x + 1, t = 1) against (x, t = 0), averaged over x
    x = ols.data_info["X"][:, list(b.index).index("x")].mean()
    expected = b["x"] + b["t"] + b["x:t"] * (x + 1)
    assert out["estimate"].iloc[0] == pytest.approx(expected)
    assert list(out.columns[:3]) == ["term", "contrast_x", "contrast_t"]
    with pytest.raises(Refused, match="say which"):
        sp.avg_comparisons(ols, cross=True)
    with pytest.raises(Refused, match="slope"):
        sp.avg_comparisons(ols, ["x", "t"], cross=True, comparison="dydx")


def test_comparison_function_errors(logit):
    with pytest.raises(Refused):
        sp.comparisons(logit, "t", comparison=lambda hi, lo: np.zeros(3))
    with pytest.raises(Refused):
        sp.avg_comparisons(logit, "t", comparison="odds")


# -- datagrid ---------------------------------------------------------------


def test_datagrid_skips_missing_and_breaks_ties_by_order():
    d = pd.DataFrame({"a": [1.5, np.nan, 2.5], "c": ["q", None, "p"], "k": [1, 2, 2]})
    out = sp.datagrid(newdata=d, k=[1])
    assert out.loc[0, "a"] == 2.0 and out.loc[0, "c"] == "q"


def test_datagrid_of_a_model_has_its_variables(ols, data):
    grid = sp.datagrid(model=ols, x=[0, 1])
    assert list(grid.columns) == ["t", "g", "x"]
    assert "y" in sp.datagrid(model=ols, response=True).columns
    np.testing.assert_allclose(
        sp.predictions(ols, newdata=grid)["estimate"], ols.predict(grid)
    )
    many = sp.datagrid(model=ols, t=[0, 1], grid_type="counterfactual")
    assert len(many) == 2 * len(data)
    assert list(many["rowidcf"][: len(data)]) == list(range(len(data)))
    # predictions on it, averaged by t, are avg_predictions(variables=)
    np.testing.assert_allclose(
        sp.avg_predictions(ols, newdata=many, by="t")["estimate"],
        sp.avg_predictions(ols, variables={"t": [0, 1]})["estimate"],
    )


def test_datagrid_keeps_categories():
    d = pd.DataFrame({"f": pd.Categorical(["lo", "hi", "hi"], ["lo", "mid", "hi"])})
    out = sp.datagrid(newdata=d, grid_type="balanced")
    assert list(out["f"]) == ["lo", "hi"]
    assert list(out["f"].cat.categories) == ["lo", "mid", "hi"]


def test_datagrid_refusals(ols, data):
    for kwargs, match in (
        ({}, "one of the two"),
        ({"model": ols, "newdata": data}, "one of the two"),
        ({"newdata": data, "nope": 1}, "not columns"),
        ({"model": ols, "y": 1}, "variables of the model"),
        ({"newdata": data, "grid_type": "full"}, "grid_type"),
        ({"newdata": data, "x": "average"}, None),
        ({"newdata": data, "FUN_character": "mean"}, "cannot be applied"),
        ({"newdata": data, "by": "zz"}, "by="),
        (
            {"newdata": data, "x": [1, 2], "t": [0, 1, 0], "grid_type": "dataframe"},
            "one length",
        ),
    ):
        if match is None:  # a string that names no summary is a value
            assert sp.datagrid(**kwargs)["x"].iloc[0] == "average"
            continue
        with pytest.raises(Refused, match=match):
            sp.datagrid(**kwargs)


# -- inferences -------------------------------------------------------------


def test_inferences_needs_a_live_table(ols):
    table = sp.avg_slopes(ols, "x")
    back = pickle.loads(pickle.dumps(table))
    np.testing.assert_allclose(back["estimate"], table["estimate"])
    with pytest.raises(Refused, match="this session"):
        sp.inferences(back, "simulation")
    with pytest.raises(Refused, match="method"):
        sp.inferences(table, "jackknife")
    with pytest.raises(Refused, match="no use"):
        sp.inferences(table, "simulation", cluster="firm")
    with pytest.raises(Refused, match="conf_type"):
        sp.inferences(table, "simulation", conf_type="bca")
    with pytest.raises(Refused, match="R must be"):
        sp.inferences(table, "simulation", R=1)


def test_inferences_on_a_subset_of_rows(ols):
    table = sp.avg_comparisons(ols, ["x", "t"])
    whole = sp.inferences(table, "simulation", R=50, seed=1)
    part = sp.inferences(table[table["term"] == "t"], "simulation", R=50, seed=1)
    row = whole[whole["term"] == "t"]
    np.testing.assert_allclose(part["conf_low"], row["conf_low"])
    assert len(part) == 1
    assert part.attrs["draws"].shape == (50, 1)


def test_simulation_goes_through_a_hypothesis(logit):
    """The draws of a ratio hypothesis are the ratios of the draws."""
    base = sp.avg_predictions(logit, by="t")
    ratio = sp.hypotheses(base, "b2 / b1 = 1")
    a = np.asarray(sp.inferences(base, "simulation", R=30, seed=3).attrs["draws"])
    b = np.asarray(sp.inferences(ratio, "simulation", R=30, seed=3).attrs["draws"])
    np.testing.assert_allclose(b[:, 0], a[:, 1] / a[:, 0] - 1)


def test_bootstrap_defaults_to_the_clusters_of_the_fit(data):
    fit = sp.regress("y ~ x", data=data, cluster="firm")
    table = sp.avg_slopes(fit, "x")
    assert sp.inferences(table, "bootstrap", R=5, seed=1).attrs["n_resampled"] == 20
    with pytest.raises(Refused, match="cluster column"):
        sp.inferences(table, "bootstrap", R=5, cluster="zz")


def test_bootstrap_detects_changed_data(data):
    d = data.copy()
    table = sp.avg_slopes(sp.regress("y ~ x", data=d), "x")
    d["y"] = d["y"] * 2
    with pytest.raises(Refused, match="does not give the estimates"):
        sp.inferences(table, "bootstrap", R=5)
    out = sp.inferences(table, "bootstrap", R=5, seed=1, data_train=data)
    assert np.isfinite(out["std_error"].iloc[0])


def test_failed_resamples_are_counted(data):
    """A level with two rows is absent from about one resample in seven."""
    d = data.head(60).assign(r="common")
    d.loc[d.index[:2], "r"] = "rare"
    fit = sp.regress("y ~ x + C(r)", data=d)
    table = sp.avg_comparisons(fit, "r")
    with pytest.warns(UserWarning, match="left out|could not be fitted"):
        out = sp.inferences(
            sp.predictions(fit, newdata=d.head(1)), "bootstrap", R=40, seed=1
        )
    assert 0 < out.attrs["failed"] < 20
    # averaged on the resample itself, the contrast does not exist there
    quiet = sp.inferences(table, "bootstrap", R=40, seed=1)
    missing = np.isnan(np.asarray(quiet.attrs["draws"])).sum()
    assert missing == out.attrs["failed"]


def test_estimator_function(data):
    """A two-step estimator: the first step is repeated on every resample."""

    def two_step(d):
        first = sp.regress("x ~ t", data=d)
        d = d.assign(v=d["x"] - first.predict(d))
        return sp.regress("y ~ t + v", data=d)

    fit = two_step(data)
    frame = data.assign(v=fit.data_info["X"][:, 2])
    table = sp.avg_comparisons(fit, {"t": (0, 1)}, newdata=frame)
    out = sp.inferences(
        table, "bootstrap", R=10, seed=4, estimator=two_step, data_train=data
    )
    rng = np.random.default_rng(4)
    expected = [
        two_step(data.iloc[rng.integers(0, 240, 240)].reset_index(drop=True)).params[
            "t"
        ]
        for _ in range(10)
    ]
    np.testing.assert_allclose(np.asarray(out.attrs["draws"])[:, 0], expected)


def test_simulation_after_a_category_model_is_refused(data):
    table = sp.avg_predictions(sp.mlogit("g ~ x", data=data))
    with pytest.raises(Refused, match="one linear index"):
        sp.inferences(table, "simulation")
    out = sp.inferences(table, "bootstrap", R=5, seed=1)
    # the average probability of a class is its share in the resample
    rows = np.random.default_rng(1).integers(0, 240, 240)
    share = (data["g"].iloc[rows] == "a").mean()
    assert out.attrs["draws"][0, 0] == pytest.approx(share, abs=1e-6)


def test_conformal_refusals_and_warnings(data, ols):
    new = data.tail(10)
    first = data.head(120)
    fit = sp.regress("y ~ x", data=first)
    table = sp.predictions(fit, newdata=new)
    with pytest.raises(Refused, match="data_calib"):
        sp.inferences(table, "conformal_split")
    with pytest.raises(Refused, match="unit-level"):
        sp.inferences(sp.avg_slopes(ols, "x"), "conformal_split", data_calib=data)
    with pytest.raises(Refused, match="new rows"):
        sp.inferences(sp.predictions(fit), "conformal_split", data_calib=data)
    with pytest.raises(Refused, match="softmax"):
        sp.inferences(
            table, "conformal_split", data_calib=data, conformal_score="softmax"
        )
    with pytest.warns(sp.exceptions.AssumptionWarning, match="fitted on"):
        sp.inferences(table, "conformal_split", data_calib=data.head(100))
    with pytest.warns(sp.exceptions.AssumptionWarning, match="too few"):
        out = sp.inferences(table, "conformal_split", data_calib=data[120:130])
    assert np.isinf(out["pred_high"]).all()


def test_conformal_sets_after_a_logit(data):
    fit = sp.logit("w ~ x + t", data=data[:100])
    calib, new = data[100:199], data[200:]
    out = sp.inferences(
        sp.predictions(fit, newdata=new, conf_level=0.8),
        "conformal_split",
        data_calib=calib,
    )
    p = fit.predict(calib)
    score = np.sort(np.where(calib["w"] == 1, 1 - p, p))
    q = score[80 - 1]
    p_new = np.asarray(fit.predict(new))
    expected = [
        tuple(c for c, pc in ((0, 1 - p), (1, p)) if 1 - pc <= q) for p in p_new
    ]
    assert list(out["pred_set"]) == expected


def test_slopes_after_a_two_part_model_point_to_margins():
    """The refusal names the fitted model, and what it recommends works."""
    rng = np.random.default_rng(1)
    d = pd.DataFrame({"x": rng.normal(size=300)})
    d["c"] = rng.poisson(np.exp(0.3 + 0.3 * d.x)) * (rng.random(300) > 0.3)
    fit = sp.zip_model("c ~ x", data=d, inflate=["x"])
    with pytest.raises(Refused, match=r"this model \(zip\)") as caught:
        sp.avg_slopes(fit)
    assert "sp.margins(result, data=...)" in str(caught.value)
    assert list(sp.margins(fit, data=d)["variable"]) == ["x"]
