"""Known truths of ``sp.ordinal_model``, ``sp.slogit``, ``sp.ordinal_gof`` and
the Brant test object. Comparisons with Stata and R are in
``tests/reference_parity/test_{discrete_choice,ordinal_gof}_parity.py``."""

import json
import pickle

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility

TIGHT = 1e-7


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(9)
    n = 600
    d = pd.DataFrame({"x": rng.normal(size=n), "b": rng.integers(0, 2, n)})
    d["y"] = np.digitize(0.8 * d.x + 0.5 * d.b + rng.logistic(size=n), [-1, 0.5, 2])
    d["f"] = rng.choice(["p", "q", "r"], n)
    d.index = np.arange(n)[::-1] + 1000
    return d


# --- ordinal_model --------------------------------------------------------------


@pytest.mark.parametrize("link, fn", [("logit", sp.ologit), ("probit", sp.oprobit)])
def test_cumulative_model_is_ologit_and_oprobit(data, link, fn):
    fit, ref = sp.ordinal_model("y ~ x + b", data, link=link), fn("y ~ x + b", data)
    np.testing.assert_allclose(fit.params, ref.params, atol=TIGHT)
    np.testing.assert_allclose(fit.std_errors, ref.std_errors, rtol=1e-6)


def _stack(d, cut_rows, outcome):
    """One binary row per cut that an observation faces."""
    parts = []
    for j in range(3):
        keep = cut_rows(d["y"], j)
        part = d.loc[keep, ["x", "b"]].copy()
        part["t"] = outcome(d.loc[keep, "y"], j).astype(int)
        for k in range(3):
            part[f"c{k}"] = float(k == j)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def test_continuation_model_is_a_pooled_binary_logit(data):
    """Pr(y > j | y >= j), each stage a Bernoulli trial."""
    long = _stack(data, lambda y, j: y >= j, lambda y, j: y > j)
    ref = sp.logit("t ~ x + b + c0 + c1 + c2 - 1", long)
    fit = sp.ordinal_model("y ~ x + b", data, model="continuation")
    np.testing.assert_allclose(
        fit.params[["x", "b"]], ref.params[["x", "b"]], atol=TIGHT
    )
    np.testing.assert_allclose(
        fit.std_errors[["x", "b"]], ref.std_errors[["x", "b"]], rtol=1e-5
    )
    assert fit.model_info["ll"] == pytest.approx(ref.model_info["ll"], rel=1e-9)
    other = sp.ordinal_model("y ~ x + b", data, model="stopping")
    assert other.model_info["ll"] == pytest.approx(fit.model_info["ll"], rel=1e-10)


def test_stopping_model_with_cloglog_is_a_discrete_hazard(data):
    """Pr(y = j | y >= j) with a cloglog link: grouped proportional hazards."""
    long = _stack(data, lambda y, j: y >= j, lambda y, j: y == j)
    ref = sp.cloglog("t ~ x + b + c0 + c1 + c2 - 1", long)
    fit = sp.ordinal_model("y ~ x + b", data, model="stopping", link="cloglog")
    np.testing.assert_allclose(
        fit.params[["x", "b"]], -ref.params[["x", "b"]], atol=1e-6
    )


def test_adjacent_model_is_a_constrained_mlogit(data):
    """log Pr(j+1)/Pr(j) = -cut_j + x'b makes the mlogit slopes j * b."""
    fit = sp.ordinal_model("y ~ x", data, model="adjacent")
    ref = sp.mlogit(
        "y ~ x", data, base_value=0, constraints=["[2]x = 2*[1]x", "[3]x = 3*[1]x"]
    )
    assert fit.params["x"] == pytest.approx(ref.params["[1]x"], abs=TIGHT)
    assert fit.std_errors["x"] == pytest.approx(ref.std_errors["[1]x"], rel=1e-6)
    free = sp.ordinal_model("y ~ x", data, model="adjacent", parallel=False)
    assert free.model_info["ll"] == pytest.approx(
        sp.mlogit("y ~ x", data).model_info["ll"], rel=1e-9
    )


def test_scale_equation_of_a_group_is_two_ordered_models(data):
    """With everything interacted, the groups separate; here only the scale and
    the constant differ, so the likelihood lies between."""
    one = sp.ordinal_model("y ~ x + b", data)
    het = sp.ordinal_model("y ~ x + b", data, scale="b")
    split = sum(
        sp.ologit("y ~ x", part).model_info["ll"] for _, part in data.groupby("b")
    )
    assert one.model_info["ll"] <= het.model_info["ll"] <= split


def test_ordinal_model_refuses_what_it_cannot_do(data):
    with pytest.raises(MethodIncompatibility):
        sp.ordinal_model("y ~ x", data, parallel=False)
    with pytest.raises(MethodIncompatibility):
        sp.ordinal_model("y ~ x", data, model="adjacent", link="probit")
    with pytest.raises(MethodIncompatibility):
        sp.ordinal_model("y ~ x", data, link="log")


# --- slogit ------------------------------------------------------------------------


def test_slogit_at_full_dimension_is_the_multinomial_logit(data):
    full = sp.slogit("y ~ x + b", data, dimension=2)
    ref = sp.mlogit("y ~ x + b", data)
    assert full.model_info["ll"] == pytest.approx(ref.model_info["ll"], rel=1e-9)
    one = sp.slogit("y ~ x + b", data)
    assert one.model_info["ll"] <= full.model_info["ll"]
    # with one regressor a single dimension is already the full model
    assert sp.slogit("y ~ x", data).model_info["ll"] == pytest.approx(
        sp.mlogit("y ~ x", data).model_info["ll"], rel=1e-9
    )


def test_slogit_likelihood_does_not_depend_on_the_base(data):
    a = sp.slogit("y ~ x + b", data)
    b = sp.slogit("y ~ x + b", data, base_value=0)
    assert a.model_info["ll"] == pytest.approx(b.model_info["ll"], rel=1e-9)
    with pytest.raises(MethodIncompatibility):
        sp.slogit("y ~ x", data, dimension=3)


# --- ordinal_gof --------------------------------------------------------------------


def test_lipsitz_is_the_likelihood_ratio_of_group_indicators(data):
    fit = sp.ologit("y ~ x + b", data)
    out = sp.ordinal_gof(fit, "lipsitz", groups=5)["lipsitz"]
    score = fit.predicted_probs.to_numpy() @ np.arange(1, 5)
    d = data.assign(grp=pd.qcut(score, 5, labels=False))
    for k in range(1, 5):
        d[f"g{k}"] = (d["grp"] == k) * 1.0
    big = sp.ologit("y ~ x + b + g1 + g2 + g3 + g4", d)
    lr = 2 * (big.model_info["ll"] - fit.model_info["ll"])
    assert out["df"] == 4
    assert out["statistic"] == pytest.approx(lr, rel=1e-6)
    assert out["pvalue"] == pytest.approx(stats.chi2.sf(lr, 4), rel=1e-6)


def test_hosmer_table_and_degrees_of_freedom(data):
    fit = sp.ologit("y ~ x + b", data)
    out = sp.ordinal_gof(fit, "hosmer")["hosmer"]
    obs, exp = out["observed"], out["expected"]
    assert obs.to_numpy().sum() == len(data)
    assert obs.sum(axis=1).tolist() == [60] * 10
    np.testing.assert_allclose(exp.sum(axis=1), 60.0, rtol=1e-10)
    assert out["df"] == 8 * 3 + 2
    assert out["statistic"] == pytest.approx(
        ((obs - exp) ** 2 / exp).to_numpy().sum(), rel=1e-12
    )


def test_pulkstenis_robinson_degrees_of_freedom_count_variables(data):
    fit = sp.ologit("y ~ x + C(f)", data)
    out = sp.ordinal_gof(
        fit, ["pulkstenis_chi2", "pulkstenis_deviance"], categorical="f", data=data
    )
    # three patterns split in two, four categories, one variable
    assert [v["df"] for v in out.values()] == [(2 * 3 - 1) * 3 - 1 - 1] * 2
    by_level = sp.ordinal_gof(
        fit, "pulkstenis_chi2", categorical="f", data=data, n_terms=2
    )["pulkstenis_chi2"]
    assert by_level["df"] == (2 * 3 - 1) * 3 - 2 - 1
    assert by_level["statistic"] == out["pulkstenis_chi2"]["statistic"]
    obs = out["pulkstenis_chi2"]["observed"]
    sizes = data["f"].value_counts()
    assert obs.iloc[0].sum() + obs.iloc[1].sum() == sizes["p"]


def test_gof_detects_a_missing_square():
    rng = np.random.default_rng(3)
    x = rng.normal(size=1500)
    y = np.digitize(x**2 + rng.logistic(size=1500), [0, 1.5])
    d = pd.DataFrame({"x": x, "y": y, "b": rng.integers(0, 2, 1500)})
    bad = sp.ordinal_gof(sp.ologit("y ~ x + b", d)).tidy()
    good = sp.ordinal_gof(sp.ologit("y ~ x + I(x**2) + b", d)).tidy()
    assert bad["pvalue"].max() < 1e-4 < 0.01 < good["pvalue"].min()


def test_ordinal_gof_bad_requests(data):
    fit = sp.ologit("y ~ x + b", data)
    with pytest.raises(MethodIncompatibility, match="ordinal"):
        sp.ordinal_gof(sp.regress("x ~ b", data))
    with pytest.raises(MethodIncompatibility, match="categorical="):
        sp.ordinal_gof(fit, "pulkstenis_chi2")
    with pytest.raises(MethodIncompatibility, match="not available"):
        sp.ordinal_gof(fit, "brant")
    with pytest.raises(DataInsufficient):
        sp.ordinal_gof(sp.ologit("y ~ b", data))


# --- Brant test as a mapping and as a call --------------------------------------------


def test_brant_test_is_a_mapping_and_a_call(data):
    fit = sp.ologit("y ~ x + b", data)
    brant = fit.brant_test
    assert isinstance(brant, dict) and fit.brant_test() is brant
    table = brant.tidy().set_index("term")
    assert table.loc["x", "chi2"] == brant["x"]["chi2"]
    assert table.loc["all", "pvalue"] == brant["_omnibus"]["pvalue"]
    assert "x" in brant.summary()
    assert json.loads(json.dumps(brant))["x"]["df"] == 2
    assert pickle.loads(pickle.dumps(brant)) == brant


def test_brant_test_is_empty_where_it_is_not_defined(data):
    fit = sp.oprobit("y ~ x", data)
    assert fit.brant_test == {} and fit.brant_test() == {}
    assert isinstance(fit.brant_test.summary(), str)


def test_margins_do_not_mistake_a_stereotype_logit_for_an_mlogit(data):
    """The margins engine must refuse it, not return an empty table."""
    fit = sp.slogit("y ~ x + b", data)
    with pytest.raises(MethodIncompatibility):
        sp.margins(fit, data)
    h = 1e-5
    up, down = (fit.predict(data.assign(x=data.x + s)) for s in (h, -h))
    slope = (up - down).mean() / (2 * h)
    for outcome, effects in fit.marginal_effects.items():
        assert effects["x"] == pytest.approx(slope[outcome], abs=1e-8)


def test_marginal_effects_of_the_ordinal_models_are_derivatives(data):
    for model in ("cumulative", "continuation", "stopping", "adjacent"):
        fit = sp.ordinal_model("y ~ x + b", data, model=model)
        h = 1e-5
        up, down = (fit.predict(data.assign(x=data.x + s)) for s in (h, -h))
        slope = (up - down).mean() / (2 * h)
        for outcome, effects in fit.marginal_effects.items():
            assert effects["x"] == pytest.approx(slope[outcome], abs=1e-8)


def test_estat_gof_after_an_ordered_model_is_ordinal_gof():
    rng = np.random.default_rng(1)
    n = 500
    x = rng.normal(size=n)
    y = np.digitize(x + rng.logistic(size=n), [-1, 0, 1])
    fit = sp.ologit(
        "y ~ x + z", pd.DataFrame({"x": x, "z": rng.normal(size=n), "y": y})
    )
    out, want = sp.estat(fit, "gof"), sp.ordinal_gof(fit)
    assert out["lipsitz"] == want["lipsitz"]
    pd.testing.assert_frame_equal(out["table"], want.tidy())
