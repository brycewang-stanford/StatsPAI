"""Separation in ``sp.clogit``, ``sp.mlogit``, ``sp.ologit``, ``sp.oprobit`` and
the binary panel, multilevel, GEE and bivariate models.

A regressor that perfectly predicts an outcome has no finite coefficient.
Through 1.62.0 these returned a large number with a huge standard error
and said nothing.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import ConvergenceWarning
from statspai.regression._separation import find_separation, multinomial_rows


def _quiet(fn, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kw)


@pytest.fixture(scope="module")
def panel():
    """The reproduction of the report: z = 1 only where y = 0."""
    r = np.random.default_rng(1)
    n = 600
    d = pd.DataFrame({"id": np.repeat(range(150), 4), "x": r.normal(size=n)})
    d["y"] = (d.x + r.logistic(size=n) > 0).astype(int)
    d["z"] = ((d.y == 0) & (r.uniform(size=n) < 0.05)).astype(int)
    d["y3"] = pd.cut(d.x + r.logistic(size=n), [-99, -1, 1, 99], labels=False)
    d["top"] = ((d.y3 == 2) & (r.uniform(size=n) < 0.2)).astype(int)
    d["mid"] = ((d.y3 == 1) & (r.uniform(size=n) < 0.2)).astype(int)
    return d


def test_clogit_names_the_variable_and_keeps_the_rest(panel):
    with pytest.warns(ConvergenceWarning, match=r"clogit: .*\['z'\].*no finite"):
        fit = sp.clogit("y ~ x + z", panel, group="id")
    assert fit.model_info["separation"] == "quasi-complete"
    assert fit.model_info["separated_terms"] == ["z"]
    # in the limit z = -inf a row with z = 1 is never chosen: the fit
    # without those rows
    limit = _quiet(sp.clogit, "y ~ x", panel[panel.z == 0], group="id")
    np.testing.assert_allclose(fit.params["x"], limit.params["x"], rtol=1e-6)
    np.testing.assert_allclose(fit.std_errors["x"], limit.std_errors["x"], rtol=1e-6)


def test_clogit_with_one_choice_per_group():
    r = np.random.default_rng(5)
    d = pd.DataFrame({"case": np.repeat(range(300), 3), "price": r.normal(size=900)})
    u = -d.price + r.gumbel(size=900)
    d["y"] = (u == u.groupby(d.case).transform("max")).astype(int)
    d["never"] = ((d.y == 0) & (r.uniform(size=900) < 0.1)).astype(int)
    with pytest.warns(ConvergenceWarning, match="never"):
        fit = sp.clogit("y ~ price + never", d, group="case")
    assert fit.model_info["separated_terms"] == ["never"]


@pytest.mark.parametrize("name", ["ologit", "oprobit"])
def test_ordered_models(panel, name):
    fn = getattr(sp, name)
    with pytest.warns(ConvergenceWarning, match=rf"{name}: .*\['top'\]"):
        fit = fn("y3 ~ x + top", panel)
    assert fit.model_info["separation"] == "quasi-complete"
    assert fit.model_info["separated_terms"] == ["top"]
    limit = _quiet(fn, "y3 ~ x", panel[panel.top == 0])
    for term in ("x", "/cut1", "/cut2"):
        np.testing.assert_allclose(fit.params[term], limit.params[term], rtol=1e-5)
    # a regressor that is 1 only in the middle category has a finite slope:
    # the interval of that category is bounded on both sides
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        middle = fn("y3 ~ x + mid", panel)
    assert middle.model_info["separation"] is None
    assert middle.std_errors["mid"] < 1


@pytest.mark.parametrize("dummy, level", [("top", 2), ("mid", 1)])
def test_mlogit(panel, dummy, level):
    with pytest.warns(ConvergenceWarning, match="mlogit"):
        fit = sp.mlogit("y3 ~ x + " + dummy, panel)
    # only category `level` occurs where the dummy is 1: neither of its
    # coefficients is pinned down
    assert fit.model_info["separated_terms"] == [f"[1]{dummy}", f"[2]{dummy}"]
    limit = _quiet(sp.mlogit, "y3 ~ x", panel[panel[dummy] == 0])
    for term in ("[1]x", "[1]_cons", "[2]x", "[2]_cons"):
        np.testing.assert_allclose(fit.params[term], limit.params[term], rtol=1e-5)


def test_mlogit_with_one_empty_cell(panel):
    """The dummy occurs with categories 0 and 1 only: its coefficient in the
    equation of category 2 diverges, the one of category 1 does not."""
    d = panel.assign(g=((panel.y3 < 2) & (panel.id % 5 == 0)).astype(int))
    with pytest.warns(ConvergenceWarning, match=r"\['\[2\]g'\]"):
        fit = sp.mlogit("y3 ~ x + g", d)
    assert fit.model_info["separated_terms"] == ["[2]g"]
    assert fit.std_errors["[1]g"] < 1


def test_mlogit_constraint_removes_the_separation(panel):
    d = panel.assign(g=((panel.y3 < 2) & (panel.id % 5 == 0)).astype(int))
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        fit = sp.mlogit("y3 ~ x + g", d, constraints=["[2]g = [1]g"])
    assert fit.model_info["separation"] is None


@pytest.mark.parametrize("name", ["mlogit", "ologit", "oprobit"])
def test_complete_separation(panel, name):
    d = panel.assign(c=panel.y3 + 0.5 * np.random.default_rng(0).uniform(size=600))
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        fit = getattr(sp, name)("y3 ~ c", d)
    assert fit.model_info["separation"] == "complete"
    assert any("complete separation" in str(w.message) for w in seen)


@pytest.mark.parametrize(
    "scale, shift", [(1.0, 0.0), (1e6, 0.0), (1e-6, 0.0), (1.0, 2000)]
)
def test_verdict_is_free_of_units(panel, scale, shift):
    d = panel.assign(x=panel.x * scale + shift)
    for name, dummy in (("ologit", "top"), ("mlogit", "top"), ("oprobit", "top")):
        fit = _quiet(getattr(sp, name), f"y3 ~ x + {dummy}", d)
        assert fit.model_info["separation"] == "quasi-complete", name
        assert all(dummy in t for t in fit.model_info["separated_terms"]), name
        clean = _quiet(getattr(sp, name), "y3 ~ x", d)
        assert clean.model_info["separation"] is None, name


def test_binary_rows_reproduce_the_known_cases():
    """Complete separation, quasi-complete separation, overlap: two categories."""
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    X = np.column_stack([np.ones(6), x])
    cases = {
        "overlap": ([0, 1, 0, 1, 0, 1], False, [False, False]),
        "complete": ([0, 0, 0, 1, 1, 1], True, [True, True]),
    }
    for y, separated, unbounded in cases.values():
        found = find_separation(multinomial_rows(X, np.array(y), 2, 0), 2)
        assert found["separated"] is separated
        assert found["unbounded"].tolist() == unbounded
    # quasi-complete: the outcomes overlap at x = 3 only
    X = np.column_stack([np.ones(6), [1.0, 2.0, 3.0, 3.0, 4.0, 5.0]])
    found = find_separation(multinomial_rows(X, np.array([0, 0, 0, 1, 1, 1]), 2, 0), 2)
    assert found["separated"] and not found["strict"].all()
    assert found["strict"].sum() == 4


def test_large_problem_is_cut_down_to_the_binding_rows():
    r = np.random.default_rng(2)
    n = 20_000
    X = r.normal(size=(n, 4))
    y = np.digitize(X[:, 0] + r.logistic(size=n), [-1, 1])
    d = pd.DataFrame(X, columns=list("abcd")).assign(y=y)
    d["rare"] = 0
    d.loc[d.index[d.y == 2][:3], "rare"] = 1
    fit = _quiet(sp.ologit, "y ~ a + b + c + d + rare", d)
    assert fit.model_info["separated_terms"] == ["rare"]


@pytest.fixture(scope="module")
def binary():
    """x = 1 only where y = 1; ``clean`` has a few exceptions."""
    r = np.random.default_rng(0)
    n = 600
    d = pd.DataFrame({"z": r.normal(size=n), "g": np.repeat(np.arange(120), 5)})
    d["t"] = np.tile(np.arange(5), 120)
    u = np.repeat(r.normal(size=120), 5)
    d["y"] = ((0.5 * d.z + u + r.logistic(size=n)) > 0).astype(int)
    d["y2"] = ((0.3 * d.z + r.normal(size=n)) > 0).astype(int)
    d["x"] = 0
    d.loc[r.choice(d.index[d.y == 1], 40, replace=False), "x"] = 1
    d["clean"] = d.x
    d.loc[r.choice(d.index[d.y == 0], 25, replace=False), "clean"] = 1
    return d


def _panel_call(fn, **kw):
    return lambda d, v: getattr(sp, fn)(d, y="y", x=[v, "z"], id="g", time="t", **kw)


BINARY = {
    "panel_logit_fe": _panel_call("panel_logit", method="fe"),
    "panel_logit_re": _panel_call("panel_logit", method="re"),
    "panel_logit_cre": _panel_call("panel_logit", method="cre"),
    "panel_probit_re": _panel_call("panel_probit", method="re"),
    "melogit": lambda d, v: sp.melogit(d, y="y", x_fixed=[v, "z"], group="g"),
    "melogit_formula": lambda d, v: sp.melogit(f"y ~ {v} + z + (1 | g)", data=d),
    "meprobit": lambda d, v: sp.meprobit(d, y="y", x_fixed=[v, "z"], group="g"),
    "gee_logit": lambda d, v: sp.gee(f"y ~ {v} + z", d, id="g", family="binomial"),
    "gee_cloglog": lambda d, v: sp.gee(
        f"y ~ {v} + z", d, id="g", family="binomial", link="cloglog"
    ),
    "biprobit": lambda d, v: sp.biprobit(d, y1="y", y2="y2", x1=[v, "z"], x2=["z"]),
}


@pytest.mark.parametrize("name", sorted(BINARY))
def test_binary_models_name_the_variable(binary, name):
    try:
        with pytest.warns(ConvergenceWarning, match="separation"):
            fit = BINARY[name](binary, "x")
    except sp.exceptions.ConvergenceFailure:
        pytest.skip("the fit is refused, which is loud enough")
    assert fit.model_info["separation"] == "quasi-complete"
    assert [t for t in fit.model_info["separated_terms"] if "x" in t]
    assert not [t for t in fit.model_info["separated_terms"] if "z" in t]
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        clean = BINARY[name](binary, "clean")
    assert clean.model_info["separation"] is None
    assert not [w for w in seen if "separation" in str(w.message)]


def test_melogit_counts_a_share_strictly_inside_as_both_outcomes():
    """With trials, only cells with no success or no failure can separate."""
    r = np.random.default_rng(3)
    d = pd.DataFrame({"g": np.repeat(np.arange(40), 5), "z": r.normal(size=200)})
    d["m"] = 6
    d["x"] = (r.random(200) < 0.15).astype(int)
    d["y"] = r.binomial(6, 1 / (1 + np.exp(-0.5 * d.z)))
    fit = _quiet(sp.melogit, d, y="y", x_fixed=["x", "z"], group="g", trials="m")
    assert fit.model_info["separation"] is None
    d.loc[d.x == 1, "y"] = 6
    with pytest.warns(ConvergenceWarning, match="separation"):
        fit = sp.melogit(d, y="y", x_fixed=["x", "z"], group="g", trials="m")
    assert fit.model_info["separated_terms"] == ["x"]
