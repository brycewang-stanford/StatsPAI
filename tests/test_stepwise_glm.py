"""``sp.stepwise(family=...)`` and ``sp.test(mtest=)``: edges and refusals."""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import MethodIncompatibility


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(4)
    n = 200
    d = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"))
    d["y"] = (rng.random(n) < 1 / (1 + np.exp(-d.a))).astype(int)
    d["n"] = rng.poisson(np.exp(0.3 * d.b))
    d["u"] = d.a + rng.normal(size=n)
    return d


def run(data, y="y", x=("a", "b", "c", "d"), **kwargs):
    kwargs = {"family": "logit", "criterion": "pvalue", **kwargs}
    return sp.stepwise(data, y, list(x), verbose=False, **kwargs)


def test_the_fitted_model_comes_back(data):
    res = run(data, method="backward", alpha_out=0.05)
    direct = sp.logit("y ~ " + " + ".join(res.selected), data=data)
    pd.testing.assert_series_equal(
        res.fit.params, direct.params, check_names=False, rtol=1e-10
    )
    assert res.final_model["log_likelihood"] == pytest.approx(
        direct.model_info["ll"], rel=1e-12
    )


def test_lr_p_value_is_the_difference_of_two_fits(data):
    from scipy import stats

    res = run(data, x=("a",), method="forward", test="lr")
    ll1 = sp.logit("y ~ a", data=data).model_info["ll"]
    ll0 = sp.logit("y ~ 1", data=data).model_info["ll"]
    assert res.history.p_value[0] == pytest.approx(
        stats.chi2.sf(2 * (ll1 - ll0), 1), rel=1e-10
    )


def test_nothing_enters_at_a_level_nothing_reaches(data):
    res = run(data, x=("b", "c"), method="forward", alpha_in=1e-12)
    assert res.selected == [] and len(res.history) == 0
    assert list(res.coefficients) == ["Intercept"]
    assert res.final_model["pseudo_r_squared"] == 0.0


def test_one_sample_for_every_model(data):
    """Rows missing in a candidate that is dropped are out of every fit."""
    d = data.copy()
    d.loc[:49, "d"] = np.nan
    res = run(d, method="backward", alpha_out=0.05)
    assert "d" not in res.selected
    assert res.final_model["n"] == 150


def test_collinear_candidates_are_left_out_with_a_warning(data):
    d = data.assign(e=data.a + data.b)
    with pytest.warns(UserWarning, match="linear combination"):
        res = run(d, x=("a", "b", "e", "c"), method="backward", alpha_out=1.0)
    assert res.selected == ["a", "b", "c"]


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"family": "tobit"}, "family must be"),
        ({"path": True}, "path=True"),
        ({"criterion": "cp"}, "criterion='cp'"),
        ({"criterion": "adjr2"}, "criterion='adjr2'"),
        ({"method": "both", "alpha_in": 0.2, "alpha_out": 0.1}, "must be below"),
        ({"method": "forward", "start": "full"}, "cannot start from"),
        ({"fit_options": {"alpha": 0.1}}, "cannot be passed on"),
        ({"x": ["a", ["a", "b"]]}, "repeated"),
        ({"test": "score"}, "test='score'"),
        ({"family": "ols", "test": "lr"}, "test= and fit_options="),
        ({"family": "ols", "x": ["a", ["b", "c"]]}, "groups of columns"),
    ],
)
def test_refusals(data, kwargs, message):
    with pytest.raises(MethodIncompatibility, match=message):
        run(data, **kwargs)


def test_mtest_bonferroni_holm_by_hand(data):
    fit = sp.regress("u ~ a + b + c", data=data)
    out = sp.test(fit, ["a", "b", "c"], mtest="holm")["mtest"]
    p = out.p_value.to_numpy()
    # test of one coefficient: the p-value of the regression table
    np.testing.assert_allclose(p, fit.pvalues[["a", "b", "c"]], rtol=1e-10)
    order = np.argsort(p)
    stepped = np.maximum.accumulate(p[order] * np.array([3, 2, 1]))
    np.testing.assert_allclose(
        out.p_adjusted.to_numpy()[order], np.minimum(stepped, 1), rtol=1e-12
    )
    bonferroni = sp.test(fit, ["a", "b", "c"], mtest="bonferroni")["mtest"]
    np.testing.assert_allclose(bonferroni.p_adjusted, np.minimum(3 * p, 1), rtol=1e-12)


def test_mtest_leaves_the_joint_test_alone(data):
    fit = sp.logit("y ~ a + b", data=data)
    joint = sp.test(fit, ["a", "b"])
    with_rows = sp.test(fit, ["a", "b"], mtest="sidak")
    assert "mtest" not in joint
    assert with_rows["pvalue"] == joint["pvalue"]
    with pytest.raises(MethodIncompatibility, match="mtest"):
        sp.test(fit, ["a", "b"], mtest="fdr")
