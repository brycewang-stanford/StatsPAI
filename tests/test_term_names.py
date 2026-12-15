"""Coefficient labels of the regression family (1.48).

* C1: the constant of a single-equation model is ``Intercept``; the old
  ``_cons`` / ``const`` labels still answer on ``params`` with a
  ``DeprecationWarning``.
* C2: IV fits report Intercept, the endogenous regressors, then the
  exogenous ones (R fixest's order); every number is unchanged by name.
* C3: ``sp.panel`` reports patsy's labels (``C(g)[T.2]``, ``I(x ** 2)``),
  the ones ``sp.regress`` and ``sp.feols`` give the same formula.
"""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.core._term_names import (
    INTERCEPT,
    TermAliasFrame,
    TermAliasSeries,
    aliased,
    aliased_frame,
    relabel_terms,
    table_intercept_map,
)


@pytest.fixture(scope="module")
def cross() -> pd.DataFrame:
    rng = np.random.default_rng(20261129)
    n = 500
    df = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "z1": rng.normal(size=n),
            "z2": rng.normal(size=n),
            "g": rng.integers(0, 3, n),
            "cl": np.repeat(np.arange(50), 10),
        }
    )
    u = rng.normal(size=n)
    df["e"] = df.z1 + 0.5 * df.z2 + 0.4 * u + rng.normal(size=n)
    df["y"] = 1.0 + 0.5 * df.e + df.x + 0.2 * df.g + u
    df["yc"] = rng.poisson(np.exp(0.2 + 0.3 * df.x))
    df["ycens"] = df.y.clip(lower=0.5)
    df["lo"], df["hi"] = df.y - 0.5, df.y + 0.5
    df["yf"] = 1.0 / (1.0 + np.exp(-df.y / 3.0))
    return df


@pytest.fixture(scope="module")
def panel_df() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n_id, n_t = 60, 6
    df = pd.DataFrame(
        {
            "id": np.repeat(np.arange(n_id), n_t),
            "year": np.tile(np.arange(81, 81 + n_t), n_id),
        }
    )
    n = len(df)
    a = rng.normal(size=n_id)[df["id"]]
    df["married"] = rng.integers(0, 2, n)
    df["union"] = rng.integers(0, 2, n)
    df["exper"] = rng.integers(1, 20, n).astype(float)
    df["x"] = rng.normal(size=n)
    df["lwage"] = (
        1 + 0.1 * df.married + 0.01 * df.exper**2 + 0.2 * df.x + a + rng.normal(size=n)
    )
    df["yc"] = rng.poisson(np.exp(0.1 + 0.2 * df.x))
    df["ycens"] = df.lwage.clip(lower=df.lwage.quantile(0.2))
    df["z"] = df.x + rng.normal(size=n)
    df["e"] = df.z + rng.normal(size=n)
    df["ye"] = 1 + 0.5 * df.e + df.x + a + rng.normal(size=n)
    return df


def _legacy_lookup(result, old: str):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        value = result.params[old]
    deprecations = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    return value, deprecations


# ---------------------------------------------------------------------------
# The alias Series itself
# ---------------------------------------------------------------------------


def test_alias_series_resolves_old_labels_and_warns():
    s = aliased(
        pd.Series([1.0, 2.0], index=["Intercept", "x"]),
        {"_cons": "Intercept"},
        "sp.demo",
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = [
            s["_cons"],
            s.loc["_cons"],
            s.get("_cons"),
            "_cons" in s,
            list(s[["_cons", "x"]]),
        ]
    assert got == [1.0, 1.0, 1.0, True, [1.0, 2.0]]
    assert len(caught) == 5
    assert all(issubclass(w.category, DeprecationWarning) for w in caught)
    assert "'Intercept'" in str(caught[0].message) and "sp.demo" in str(
        caught[0].message
    )


def test_alias_series_new_labels_are_silent_and_unknown_labels_raise():
    s = aliased(
        pd.Series([1.0, 2.0], index=["Intercept", "x"]),
        {"_cons": "Intercept"},
        "sp.demo",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert s["Intercept"] == 1.0 and s.loc["x"] == 2.0 and s.iloc[1] == 2.0
    with pytest.raises(KeyError):
        s["nope"]


def test_alias_series_derived_objects_are_plain_and_pickle_keeps_aliases():
    s = aliased(
        pd.Series([1.0, 2.0], index=["Intercept", "x"]),
        {"_cons": "Intercept"},
        "sp.demo",
    )
    assert isinstance(s, TermAliasSeries)
    for derived in (s + 1, s.copy(), s.round(1), s.rename({"x": "z"})):
        assert type(derived) is pd.Series
    back = pickle.loads(pickle.dumps(s))
    assert back._term_aliases == {"_cons": "Intercept"}
    assert back.equals(s)


def test_alias_series_supports_the_series_methods_users_call():
    """1.48.0: ``.loc`` of the alias Series was not callable, and pandas'
    ``Series.filter(like=)`` / ``filter(regex=)`` call ``self.loc(axis=0)``
    (TypeError in Murnane-Willett ch. 10). Each method gives what it gives
    on the plain Series."""
    plain = pd.Series([1.0, 2.0, 3.0], index=["Intercept", "eq:x", "eq:z"])
    s = aliased(plain, {"_cons": "Intercept"}, "sp.demo")
    assert isinstance(s, TermAliasSeries)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for call in (
            lambda o: o.filter(like="eq:"),
            lambda o: o.filter(regex="^eq:"),
            lambda o: o.filter(items=["eq:z"]),
            lambda o: o.drop("eq:x"),
            lambda o: o.reindex(["eq:z", "Intercept"]),
            lambda o: o.sort_values(ascending=False),
            lambda o: o.loc(axis=0)[["eq:x"]],
            lambda o: o.xs("eq:z"),
        ):
            got, want = call(s), call(plain)
            if isinstance(want, pd.Series):
                pd.testing.assert_series_equal(pd.Series(got), want)
            else:
                assert got == want
    with pytest.warns(DeprecationWarning):
        assert s.loc(axis=0)["_cons"] == 1.0


def test_alias_frame_resolves_old_labels_in_rows_and_columns():
    plain = pd.DataFrame(
        [[4.0, 1.0], [1.0, 9.0]], index=["x", "Intercept"], columns=["x", "Intercept"]
    )
    V = aliased_frame(plain, {"_cons": "Intercept"}, "sp.demo")
    assert isinstance(V, TermAliasFrame)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sub = V.loc[["x", "_cons"], ["x", "_cons"]]
        got = [V.loc["_cons", "_cons"], V.loc["_cons", "x"], "_cons" in V]
        col = V["_cons"]
    assert got == [9.0, 1.0, True]
    np.testing.assert_array_equal(sub.to_numpy(), plain.to_numpy())
    pd.testing.assert_series_equal(col, plain["Intercept"])
    assert caught and all(issubclass(w.category, DeprecationWarning) for w in caught)
    # the warning names the caller's line, not the alias module
    assert all(w.filename == __file__ for w in caught)
    for derived in (V + 1, V.copy(), V.loc[["x"]], V.T):
        assert type(derived) is pd.DataFrame
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert V.loc["Intercept", "x"] == 1.0
    with pytest.raises(KeyError):
        V.loc["nope"]
    assert aliased_frame(plain, None, "sp.demo") is plain


def test_vcov_answers_to_the_retired_constant_label(cross):
    """1.48.0: ``params["_cons"]`` still answered but ``vcov()`` did not
    (Cameron-Trivedi count data ch. 3, ``vcov().loc[X + ["_cons"], ...]``)."""
    fit = sp.poisson("y ~ x", data=cross.assign(y=(cross["x"] > 0).astype(int)))
    V = fit.vcov()
    with pytest.warns(DeprecationWarning, match="'Intercept'"):
        old = V.loc[["x", "_cons"], ["x", "_cons"]].to_numpy()
    np.testing.assert_array_equal(
        old, V.loc[["x", "Intercept"], ["x", "Intercept"]].to_numpy()
    )
    np.testing.assert_allclose(np.sqrt(np.diag(V)), fit.std_errors.to_numpy())
    with pytest.warns(DeprecationWarning):
        assert fit.cov_params().loc["_cons", "_cons"] == V.loc["Intercept", "Intercept"]


def test_sureg_vcov_answers_to_the_retired_equation_constant(cross):
    """Kleiber-Zeileis ch. 3: ``Chrysler:_cons`` after ``sp.sureg``."""
    res = sp.sureg({"a": ("z1", ["x"]), "b": ("z2", ["x"])}, data=cross)
    V = res.vcov
    with pytest.warns(DeprecationWarning):
        assert V.loc["a:_cons", "b:_cons"] == V.loc["a:Intercept", "b:Intercept"]
    with pytest.warns(DeprecationWarning):
        assert res.params["a:_cons"] == res.params["a:Intercept"]


def test_aliased_skips_aliases_the_series_cannot_use():
    s = pd.Series([1.0], index=["_cons"])  # the old label is still there
    assert aliased(s, {"_cons": "Intercept"}, "sp.demo") is s


def test_relabel_terms_renames_every_labelled_store():
    r = sp.regress(
        "y ~ x",
        data=pd.DataFrame({"y": [1.0, 2.0, 2.5, 4.0], "x": [0.0, 1.0, 2.0, 3.0]}),
    )
    before = r.params.to_numpy().copy()
    r.model_info["omitted"] = ["x"]
    relabel_terms(r, {"x": "x_new"}, "sp.demo")
    assert list(r.params.index) == ["Intercept", "x_new"]
    assert list(r.std_errors.index) == list(r.tvalues.index) == ["Intercept", "x_new"]
    assert list(r.vcov().index) == ["Intercept", "x_new"]
    assert r.model_info["omitted"] == ["x_new"]
    np.testing.assert_array_equal(r.params.to_numpy(), before)


# ---------------------------------------------------------------------------
# C1: one name for the constant
# ---------------------------------------------------------------------------

_CROSS_FITS = {
    "poisson": (lambda d: sp.poisson("yc ~ x", data=d), "_cons"),
    "nbreg": (lambda d: sp.nbreg("yc ~ x", data=d), "_cons"),
    "ppmlhdfe": (lambda d: sp.ppmlhdfe("yc ~ x", data=d), "_cons"),
    "truncreg": (lambda d: sp.truncreg(d, y="y", x=["x"], ll=-1.0), "_cons"),
    "fracreg": (lambda d: sp.fracreg(d, y="yf", x=["x"]), "_cons"),
    "liml": (
        lambda d: sp.liml(data=d, y="y", x_endog=["e"], x_exog=["x"], z=["z1", "z2"]),
        "_cons",
    ),
    "jive": (
        lambda d: sp.jive(data=d, y="y", x_endog=["e"], x_exog=["x"], z=["z1", "z2"]),
        "_cons",
    ),
    "qreg": (lambda d: sp.qreg(d, "y ~ x"), "const"),
    "tobit": (lambda d: sp.tobit(d, y="ycens", x=["x"], ll=0.5), "const"),
    "intreg": (lambda d: sp.intreg(d, y_lower="lo", y_upper="hi", x=["x"]), "const"),
    "ivqreg": (
        lambda d: sp.ivqreg(
            d, y="y", endog="e", instruments=["z1", "z2"], exog=["x"], n_grid=21
        ),
        "const",
    ),
}


@pytest.mark.parametrize("name", sorted(_CROSS_FITS))
def test_constant_is_intercept_and_old_label_still_answers(cross, name):
    fit, old = _CROSS_FITS[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = fit(cross)
    labels = [str(i) for i in r.params.index]
    assert INTERCEPT in labels
    assert "_cons" not in labels and "const" not in labels
    value, deprecations = _legacy_lookup(r, old)
    assert value == r.params[INTERCEPT] or (
        np.isnan(value) and np.isnan(r.params[INTERCEPT])
    )
    assert len(deprecations) == 1
    assert f"sp.{name}" in str(deprecations[0].message)


@pytest.mark.parametrize(
    "name,fit,old",
    [
        ("xtnbreg", lambda d: sp.xtnbreg("yc ~ x", data=d, id="id"), "_cons"),
        (
            "xtregar",
            lambda d: sp.xtregar(
                d, y="lwage", x=["x", "married"], id="id", time="year"
            ),
            "_cons",
        ),
        (
            "xtivreg",
            lambda d: sp.xtivreg(
                d, y="ye", x=["x"], endog="e", instruments=["z"], id="id", time="year"
            ),
            "_cons",
        ),
        (
            "xttobit",
            lambda d: sp.xttobit(
                d, y="ycens", x=["x"], id="id", ll=float(d.ycens.min())
            ),
            "_cons",
        ),
        (
            "panel",
            lambda d: sp.panel(
                d, "lwage ~ x + married", entity="id", time="year", method="re"
            ),
            "const",
        ),
        (
            "panel",
            lambda d: sp.panel(
                d, "lwage ~ x + married", entity="id", time="year", method="pooled"
            ),
            "const",
        ),
        (
            "panel",
            lambda d: sp.panel(
                d, "lwage ~ x", entity="id", time="year", method="fd", constant=True
            ),
            "const",
        ),
    ],
)
def test_panel_family_constant_is_intercept(panel_df, name, fit, old):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = fit(panel_df)
    labels = [str(i) for i in r.params.index]
    assert INTERCEPT in labels and old not in labels
    value, deprecations = _legacy_lookup(r, old)
    assert value == r.params[INTERCEPT]
    assert len(deprecations) == 1 and f"sp.{name}" in str(deprecations[0].message)


def test_poisson_intercept_equals_glm_poisson_intercept(cross):
    """The report's case: glm / poisson SE ratio was NaN on the constant row."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = sp.glm("yc ~ x", data=cross, family="poisson")
        b = sp.poisson("yc ~ x", data=cross)
    ratio = a.params / b.params
    assert list(ratio.index) == ["Intercept", "x"]
    np.testing.assert_allclose(ratio.to_numpy(), 1.0, rtol=1e-6)


def test_regtable_puts_every_constant_on_one_row(cross):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fits = [
            sp.regress("y ~ x", data=cross),
            sp.poisson("yc ~ x", data=cross),
            sp.qreg(cross, "y ~ x"),
            sp.mixed(cross, y="y", x_fixed=["x"], group="cl"),  # still ``_cons``
        ]
    text = sp.regtable(*fits, coef_labels={"_cons": "Constant"}).to_text()
    assert text.count("Constant") == 1
    assert "_cons" not in text and "const " not in text
    dropped = sp.regtable(*fits, drop=["_cons"]).to_text()
    assert "Intercept" not in dropped and "Constant" not in dropped


def test_table_intercept_map_only_renames_a_lone_foreign_constant():
    assert table_intercept_map(["_cons", "x"]) == {"_cons": "Intercept"}
    assert table_intercept_map(["(Intercept)", "x"]) == {"(Intercept)": "Intercept"}
    assert table_intercept_map(["Intercept", "_cons"]) == {}
    assert table_intercept_map(["inflate_const", "x"]) == {}


# ---------------------------------------------------------------------------
# C2: IV order is Intercept, endogenous, exogenous; numbers unchanged
# ---------------------------------------------------------------------------


def _tsls_by_hand(df: pd.DataFrame, y: str, endog, exog, instr) -> pd.Series:
    """Closed-form 2SLS, columns [1, exog, endog]; labelled by name."""
    n = len(df)
    X = np.column_stack([np.ones(n)] + [df[c] for c in exog] + [df[c] for c in endog])
    Z = np.column_stack([np.ones(n)] + [df[c] for c in exog] + [df[c] for c in instr])
    Xh = Z @ np.linalg.lstsq(Z, X, rcond=None)[0]
    b = np.linalg.solve(Xh.T @ X, Xh.T @ df[y].to_numpy())
    return pd.Series(b, index=["Intercept", *exog, *endog])


@pytest.mark.parametrize(
    "fit",
    [
        lambda d: sp.ivreg("y ~ x + (e ~ z1 + z2)", data=d),
        lambda d: sp.ivreg("y ~ (e ~ z1 + z2) + x", data=d, robust="hc1"),
        lambda d: sp.iv("y ~ (e ~ z1 + z2) + x", data=d),
        lambda d: sp.feols("y ~ x | 0 | e ~ z1 + z2", data=d),
    ],
)
def test_iv_order_and_values(cross, fit):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = fit(cross)
    assert list(r.params.index) == ["Intercept", "e", "x"]
    truth = _tsls_by_hand(cross, "y", ["e"], ["x"], ["z1", "z2"])
    np.testing.assert_allclose(r.params[truth.index], truth, rtol=1e-9)
    V = r.vcov()
    assert list(V.index) == list(r.params.index)
    np.testing.assert_allclose(np.sqrt(np.diag(V)), r.std_errors.to_numpy(), rtol=1e-10)


@pytest.mark.parametrize("method", ["liml", "fuller", "gmm"])
def test_iv_methods_share_the_order(cross, method):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.iv("y ~ (e ~ z1 + z2) + x + C(g)", data=cross, method=method)
    assert list(r.params.index)[:2] == ["Intercept", "e"]
    assert set(r.params.index) == {"Intercept", "e", "x", "C(g)[T.1]", "C(g)[T.2]"}


def test_liml_and_jive_order(cross):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = sp.liml(data=cross, y="y", x_endog=["e"], x_exog=["x"], z=["z1", "z2"])
        b = sp.jive(data=cross, y="y", x_endog=["e"], x_exog=["x"], z=["z1", "z2"])
        c = sp.iv("y ~ (e ~ z1 + z2) + x", data=cross, method="liml")
    assert list(a.params.index) == list(b.params.index) == ["Intercept", "e", "x"]
    # sp.liml and sp.iv(method='liml') are one estimator
    np.testing.assert_allclose(a.params[c.params.index], c.params, rtol=1e-8)


def test_ivreg_replacement_variances_follow_the_labels(cross):
    """CR2 / two-way / Conley overwrite the SEs computed in the [exog |
    endog] layout; they must land on the coefficients they belong to."""
    cross = cross.assign(
        c2=np.tile(np.arange(10), 50),
        lat=np.linspace(30, 40, len(cross)),
        lon=np.linspace(-100, -90, len(cross)),
    )
    from statspai.inference.iv_wild import iv_cr_vcov

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = sp.ivreg("y ~ (e ~ z1 + z2) + x", data=cross, cluster="cl")
        cr2 = sp.ivreg("y ~ (e ~ z1 + z2) + x", data=cross, vce="cr2", cluster="cl")
        two = sp.ivreg("y ~ (e ~ z1 + z2) + x", data=cross, cluster=["cl", "c2"])
    ref = iv_cr_vcov(base, cross, "cl", kind="CR2")["std_errors"]
    assert list(cr2.std_errors.index) == ["Intercept", "e", "x"]
    np.testing.assert_allclose(cr2.std_errors[ref.index], ref, rtol=1e-12)
    for r in (cr2, two):
        t = r.params / r.std_errors
        assert list(t.index) == list(r.params.index)
        np.testing.assert_allclose(
            r.tvalues if hasattr(r, "tvalues") else t, t, rtol=1e-12
        )


# ---------------------------------------------------------------------------
# C3: sp.panel labels
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["pooled", "fe", "re", "fd"])
def test_panel_labels_match_feols(panel_df, method):
    formula = "lwage ~ married + C(year) + I(exper**2) + union"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.panel(panel_df, formula, entity="id", time="year", method=method)
        f = sp.feols(formula, data=panel_df)
    slopes = [str(i) for i in r.params.index if str(i) != INTERCEPT]
    feols_slopes = [str(i) for i in f.params.index if str(i) != INTERCEPT]
    assert set(slopes) <= set(feols_slopes)
    assert "I(exper ** 2)" in slopes and "C(year)[T.82]" in slopes
    assert list(r.vcov().index) == list(r.params.index)


def test_panel_pooled_equals_regress_by_name(panel_df):
    formula = "lwage ~ married + C(year) + I(exper**2) + union"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = sp.panel(panel_df, formula, entity="id", time="year", method="pooled")
        o = sp.regress(formula, data=panel_df)
    assert set(p.params.index) == set(o.params.index)
    np.testing.assert_allclose(p.params[o.params.index], o.params, rtol=1e-9)


def test_panel_old_labels_answer_with_a_warning(panel_df):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sp.panel(
            panel_df,
            "lwage ~ married + C(year) + I(exper**2)",
            entity="id",
            time="year",
            method="re",
        )
    for old, new in (
        ("year[82]", "C(year)[T.82]"),
        ("I[exper ** 2]", "I(exper ** 2)"),
        ("const", "Intercept"),
    ):
        value, deprecations = _legacy_lookup(r, old)
        assert value == r.params[new]
        assert len(deprecations) == 1


def test_panel_hausman_unchanged_by_the_labels(panel_df):
    formula = "lwage ~ married + C(year) + I(exper**2)"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fe = sp.panel(panel_df, formula, entity="id", time="year", method="fe")
        re_ = sp.panel(panel_df, formula, entity="id", time="year", method="re")
        refit = fe.hausman_test()["statistic"]
        given = fe.hausman_test(efficient=re_)["statistic"]
    np.testing.assert_allclose(refit, given, rtol=1e-8)


def test_alias_series_keeps_name_and_aliases_through_pickle():
    """pandas lists ``_name`` in ``Series._metadata``; a subclass that replaces
    the list without it unpickles to a Series without a name."""
    s = TermAliasSeries(pd.Series([1.0, 2.0], index=["_cons", "x"], name="b"))
    s._term_aliases = {"Intercept": "_cons"}
    s._term_renamed_in = {"Intercept": "synonym"}
    back = pickle.loads(pickle.dumps(s))
    pd.testing.assert_series_equal(back, s)
    assert back.name == "b"
    assert back["Intercept"] == 1.0
