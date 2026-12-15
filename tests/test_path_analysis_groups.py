"""``sp.path_analysis`` with groups, weights, clusters and constraints.

Agreement with lavaan and Stata is in ``tests/reference_parity``.
"""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import ColumnNotFound, DataInsufficient, MethodIncompatibility

CFA = "f =~ y1 + y2 + y3 + y4"


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(13)
    n = 600
    g = np.where(np.arange(n) % 2, "a", "b")
    f = rng.normal(size=n) + 0.5 * (g == "a")
    load = [1.0, 0.8, 0.6, 1.2]
    y = {f"y{j + 1}": j + load[j] * f + rng.normal(size=n) for j in range(4)}
    x = rng.normal(size=n)
    m = 0.5 * x + rng.normal(size=n)
    return pd.DataFrame(
        {
            **y,
            "g": g,
            "x": x,
            "m": m,
            "o": 0.4 * m + 0.2 * x + rng.normal(size=n),
            "w": rng.integers(1, 4, size=n),
            "c": np.arange(n) % 30,
        }
    )


def _est(fit, group=None):
    t = fit.params
    if group is not None:
        t = t[t["group"] == group]
    return t.set_index(["lhs", "op", "rhs"])["est"]


def test_free_groups_are_separate_fits(df):
    both = sp.path_analysis(CFA, df, group="g")
    assert dict(both.group_sizes) == {"b": 300, "a": 300}
    ll = chi2 = 0.0
    for level in ("a", "b"):
        one = sp.path_analysis(CFA, df[df["g"] == level], meanstructure=True)
        a, b = _est(both, level), _est(one)
        np.testing.assert_allclose(a.loc[b.index], b, atol=1e-5)
        ll += one.fit["logl"]
        chi2 += one.fit["chisq"]
    assert both.fit["logl"] == pytest.approx(ll, rel=1e-9)
    assert both.fit["chisq"] == pytest.approx(chi2, rel=1e-6)


def test_equality_constraints_nest(df):
    free = sp.path_analysis(CFA, df, group="g")
    metric = sp.path_analysis(CFA, df, group="g", group_equal="loadings")
    scalar = sp.path_analysis(
        CFA, df, group="g", group_equal=["loadings", "intercepts"]
    )
    assert metric.fit["df"] == free.fit["df"] + 3
    assert scalar.fit["df"] == metric.fit["df"] + 3
    assert free.fit["chisq"] <= metric.fit["chisq"] <= scalar.fit["chisq"]
    a, b = _est(metric, "a"), _est(metric, "b")
    for y in ("y2", "y3", "y4"):
        assert a[("f", "=~", y)] == pytest.approx(b[("f", "=~", y)], rel=1e-12)
    # with equal intercepts the difference of the latent means is identified
    diff = _est(scalar, "a")[("f", "~1", "")] - _est(scalar, "b")[("f", "~1", "")]
    assert diff == pytest.approx(0.5, abs=0.3)


def test_labels_across_groups(df):
    """``c(b, b)`` ties a path, ``c(b1, b2)`` names two that a defined
    parameter can compare."""
    tied = sp.path_analysis("o ~ c(b, b)*m + x", df, group="g")
    assert _est(tied, "a")[("o", "~", "m")] == pytest.approx(
        _est(tied, "b")[("o", "~", "m")], rel=1e-12
    )
    free = sp.path_analysis("o ~ c(p, q)*m + x\nd := p - q", df, group="g")
    t = _est(free)
    d = free.params.loc[free.params["op"] == ":=", "est"].iloc[0]
    first = free.params["group"].dropna().iloc[0]
    other = "a" if first == "b" else "b"
    gap = _est(free, first)[("o", "~", "m")] - _est(free, other)[("o", "~", "m")]
    assert d == pytest.approx(gap, rel=1e-10)
    assert len(t) == len(free.params)


def test_path_model_is_least_squares_in_each_group(df):
    fit = sp.path_analysis("m ~ x\no ~ m + x", df, group="g")
    for level in ("a", "b"):
        sub = df[df["g"] == level]
        ols = sp.regress("o ~ m + x", sub).params
        est = _est(fit, level)
        assert est[("o", "~", "m")] == pytest.approx(ols["m"], abs=1e-6)
        assert est[("o", "~", "x")] == pytest.approx(ols["x"], abs=1e-6)


def test_integer_weights_give_the_repeated_rows_estimates(df):
    long = df.loc[df.index.repeat(df["w"])].reset_index(drop=True)
    a = sp.path_analysis(CFA, df, weights="w", se="sandwich")
    b = sp.path_analysis(CFA, long)
    np.testing.assert_allclose(_est(a), _est(b), atol=1e-5)


def test_scale_of_the_weights_is_irrelevant(df):
    a = sp.path_analysis(CFA, df, weights="w")
    b = sp.path_analysis(CFA, df.assign(w=df["w"] * 7.5), weights="w")
    np.testing.assert_allclose(a.params["est"], b.params["est"], atol=1e-6)
    np.testing.assert_allclose(a.params["se"], b.params["se"], rtol=1e-5)


def test_singleton_clusters_are_the_sandwich(df):
    d = df.assign(i=np.arange(len(df)))
    a = sp.path_analysis(CFA, d, cluster="i")
    b = sp.path_analysis(CFA, d, se="sandwich", meanstructure=True)
    n = len(d)
    key = ["lhs", "op", "rhs"]
    sa = a.params.set_index(key)["se"]
    sb = b.params.set_index(key)["se"]
    sb = sb.loc[sa.index]
    free = sa > 0
    np.testing.assert_allclose(sa[free], sb[free] * np.sqrt(n / (n - 1)), rtol=1e-6)


@pytest.mark.parametrize(
    "model, kw, error, text",
    [
        (CFA, {"group": "nope"}, ColumnNotFound, "nope"),
        (CFA, {"group": "g", "group_equal": "slopes"}, MethodIncompatibility, "equal"),
        (CFA, {"group_equal": "loadings"}, MethodIncompatibility, "group"),
        ("o ~ c(a, b, d)*m", {"group": "g"}, MethodIncompatibility, "3 elements"),
        ("o ~ c(a, b)*m", {}, MethodIncompatibility, "needs group="),
        (CFA, {"se": "jackknife"}, MethodIncompatibility, "se"),
        (CFA, {"cluster": "one"}, DataInsufficient, "two clusters"),
        (CFA, {"group": "one"}, DataInsufficient, "one level"),
        (CFA, {"weights": "neg"}, MethodIncompatibility, "negative"),
    ],
)
def test_refused_calls(df, model, kw, error, text):
    d = df.assign(one=1, neg=-1.0)
    with pytest.raises(error, match=text):
        sp.path_analysis(model, d, **kw)
