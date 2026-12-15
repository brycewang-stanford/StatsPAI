"""lme4 formulas, predictions with random effects and their standard errors,
and the ``Intercept`` / ``_cons`` synonyms of the mixed-model functions."""

from __future__ import annotations

import pickle
from typing import Any, Callable, Dict

import numpy as np
import pandas as pd
import pytest
from scipy import special

import statspai as sp
from statspai.exceptions import MethodIncompatibility


@pytest.fixture(scope="module")
def d() -> pd.DataFrame:
    rng = np.random.default_rng(5)
    n = 300
    g, h = rng.integers(0, 25, n), rng.integers(0, 6, n)
    u = rng.normal(0, [1.0, 0.5], (25, 2))
    x, t = rng.normal(size=n).round(3), np.tile(np.arange(10), 30)
    f = rng.choice(["a", "b", "c"], n)
    eta = 0.4 + 0.5 * x + 0.6 * (f == "b") + u[g, 0] + u[g, 1] * x
    eta = eta + 0.8 * np.sin(h) + rng.normal(0, 0.7, (25, 3))[g, np.arange(n) % 3]
    return pd.DataFrame(
        dict(
            g=g,
            h=h,
            k=np.arange(n) % 3,
            x=x,
            t=t,
            f=f,
            fb=(f == "b") * 1.0,
            fc=(f == "c") * 1.0,
            y=(eta + rng.normal(size=n)).round(4),
            b=(rng.uniform(size=n) < special.expit(eta)) * 1.0,
            c=rng.poisson(np.exp(0.4 * eta)).astype(float),
            p=(np.exp(0.3 * eta) * rng.gamma(3, 1 / 3, n) + 1e-3).round(5),
            o=np.digitize(eta + rng.logistic(size=n), [-0.5, 1.0]),
        )
    )


FITS: Dict[str, Any] = {
    "mixed": (sp.mixed, "y"),
    "meglm": (sp.meglm, "y"),
    "melogit": (sp.melogit, "b"),
    "mepoisson": (sp.mepoisson, "c"),
    "menbreg": (sp.menbreg, "c"),
    "megamma": (sp.megamma, "p"),
    "meprobit": (sp.meprobit, "b"),
    "mecloglog": (sp.mecloglog, "b"),
    "meologit": (sp.meologit, "o"),
    "meoprobit": (sp.meoprobit, "o"),
}


# ---------------------------------------------------------------------------
# formulas
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(FITS))
def test_formula_is_the_column_call(d: pd.DataFrame, name: str) -> None:
    fit, y = FITS[name]
    a = fit(d, f"{y} ~ C(f) + x + (1 | g)")
    b = fit(d, y, ["fb", "fc", "x"], "g")
    assert a.log_likelihood == pytest.approx(b.log_likelihood, abs=1e-12)
    np.testing.assert_allclose(a.params, b.params, rtol=1e-12)
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-12)
    const = [] if y == "o" else ["_cons"]
    assert list(a.params.index) == const + ["C(f)[T.b]", "C(f)[T.c]", "x"]


@pytest.mark.parametrize(
    "random, kw",
    [
        ("(1 + x | g)", dict(group="g", x_random=["x"])),
        ("(x | g)", dict(group="g", x_random=["x"])),
        ("(x || g)", dict(group="g", x_random=["x"], cov_type="diagonal")),
        ("(1|g) + (0+x|g)", dict(group="g", x_random=["x"], cov_type="diagonal")),
        ("(0 + x | g)", dict(group="g", x_random=["x"], noconstant=["g"])),
        ("(1 | g/k)", dict(group=["g", "k"])),
        ("(1 | g) + (1 | g:k)", dict(group=["g", "k"])),
        ("(1 | g) + (1 | h)", dict(group=["h", "g"], crossed=True)),
        (
            "(x | g) + (1 | h)",
            dict(group=["h", "g"], x_random={"g": ["x"]}, crossed=True),
        ),
    ],
)
def test_random_part(d: pd.DataFrame, random: str, kw: Dict[str, Any]) -> None:
    a = sp.mixed(d, f"y ~ x + {random}", method="ml")
    b = sp.mixed(d, "y", ["x"], method="ml", **kw)
    assert a.log_likelihood == pytest.approx(b.log_likelihood, abs=1e-12)
    assert a.variance_components == pytest.approx(b.variance_components, nan_ok=True)


def test_labels_that_nest_are_nested(d: pd.DataFrame) -> None:
    """``(1|a) + (1|b)`` with ``b`` nested in ``a`` by its labels."""
    e = d.assign(gk=d["g"] * 10 + d["k"])
    a = sp.melogit(e, "b ~ x + (1 | g) + (1 | gk)", nAGQ=3)  # quadrature works
    b = sp.melogit(e, "b ~ x + (1 | g/k)", nAGQ=3)
    assert list(a._nested_groups) == ["g", "gk"] and not a._crossed
    assert a.log_likelihood == pytest.approx(b.log_likelihood, abs=1e-9)


def test_formula_call_forms(d: pd.DataFrame) -> None:
    f = "y ~ x * C(f) + np.log(p) + (1 | g)"
    a = sp.mixed(d, f)
    for b in (sp.mixed(f, data=d), sp.mixed(data=d, y=f), sp.mixed(f, d)):
        np.testing.assert_array_equal(a.params, b.params)
    assert "x:C(f)[T.b]" in a.params.index and "np.log(p)" in a.params.index
    X = d.assign(xb=d["x"] * d["fb"], xc=d["x"] * d["fc"], lp=np.log(d["p"]))
    c = sp.mixed(X, "y", ["fb", "fc", "x", "xb", "xc", "lp"], "g")
    assert a.log_likelihood == pytest.approx(c.log_likelihood, abs=1e-9)


def test_rows_with_missing_values_are_dropped(d: pd.DataFrame) -> None:
    e = d.copy()
    e.loc[3, "f"] = None
    e.loc[7, "g"] = np.nan
    e.loc[9, "x"] = np.nan
    a = sp.melogit(e, "b ~ x + C(f) + (1 | g)")
    b = sp.melogit(d.drop(index=[3, 7, 9]), "b ~ x + C(f) + (1 | g)")
    assert a.n_obs == len(d) - 3
    assert a.log_likelihood == pytest.approx(b.log_likelihood, abs=1e-9)


def test_ordered_categorical_outcome(d: pd.DataFrame) -> None:
    names = np.array(["low", "mid", "high"], dtype=object)[d["o"]]
    e = d.assign(o=pd.Categorical(names, ["low", "mid", "high"], ordered=True))
    r = sp.meologit(e, "o ~ x + (1 | g)")
    assert list(r.thresholds.index) == ["cut1|low/mid", "cut2|mid/high"]
    plain = sp.meologit(d, "o", ["x"], "g")
    assert r.log_likelihood == pytest.approx(plain.log_likelihood, abs=1e-12)
    assert list(r.predict(e.head(2)).columns) == ["low", "mid", "high"]


@pytest.mark.parametrize(
    "f, kw, match",
    [
        ("y ~ x", {}, "no random-effects term"),
        ("y ~ x + (1 | g)", dict(group="g"), "part of the formula"),
        ("y ~ x + offset(t) + (1 | g)", {}, "offset"),
        ("y ~ 0 + x + (1 | g)", {}, "without intercept"),
        ("y ~ x - 1 + (1 | g)", {}, "without intercept"),
        ("y ~ x + (C(f) | g)", {}, "not a column name"),
        ("y ~ x + (1 | log(g))", {}, "grouping"),
        ("y ~ x + (1 | nope)", {}, "not in the data"),
        ("y ~ x + (1 | g) + (1 + x | g)", {}, "independent single effects"),
        ("y ~ x + (0 | g)", {}, "no random effect"),
    ],
)
def test_formula_refusals(
    d: pd.DataFrame, f: str, kw: Dict[str, Any], match: str
) -> None:
    with pytest.raises(MethodIncompatibility, match=match) as err:
        sp.mixed(d, f, **kw)
    assert err.value.recovery_hint


def test_column_call_without_group(d: pd.DataFrame) -> None:
    for fit in (sp.mixed, sp.melogit, sp.meologit):
        with pytest.raises(MethodIncompatibility, match="x_fixed and group"):
            fit(d, "y", ["x"])


# ---------------------------------------------------------------------------
# predictions
# ---------------------------------------------------------------------------


def _dense_se(
    d: pd.DataFrame, X: np.ndarray, Zs: Any, Gs: Any, W: np.ndarray
) -> np.ndarray:
    """``a' C^{-1} a`` from the joint precision of (b, u), no shortcuts."""
    Z = np.hstack(Zs)
    Q = np.zeros((Z.shape[1], Z.shape[1]))
    k = 0
    for Zi, G in zip(Zs, Gs):
        q = G.shape[0]
        for _ in range(Zi.shape[1] // q):
            Q[k : k + q, k : k + q] = np.linalg.inv(G)
            k += q
    A = np.hstack([X, Z])
    C = A.T @ W @ A
    p = X.shape[1]
    C[p:, p:] += Q
    return np.sqrt(np.einsum("ni,ij,nj->n", A, np.linalg.inv(C), A))


def _dummies(d: pd.DataFrame, cols: Any, slope: Any = None) -> np.ndarray:
    key = d[cols].astype(str).agg("-".join, axis=1) if len(cols) > 1 else d[cols[0]]
    codes = pd.factorize(key)[0]
    D = np.eye(codes.max() + 1)[codes]
    if slope is None:
        return D
    out = np.empty((len(d), 2 * D.shape[1]))
    out[:, ::2], out[:, 1::2] = D, D * d[slope].to_numpy()[:, None]
    return out


def test_standard_errors_of_crossed_and_nested_predictions(d: pd.DataFrame) -> None:
    X = np.column_stack([np.ones(len(d)), d["x"]])
    for f, terms in (
        ("y ~ x + (1 | g) + (1 | h)", {"g": ["g"], "h": ["h"]}),
        ("y ~ x + (1 | g/k)", {"g": ["g"], "k": ["g", "k"]}),
    ):
        r = sp.mixed(d, f)
        v = r.variance_components
        W = np.eye(len(d)) / v["var(Residual)"]
        Gs = [np.array([[v[f"var(_cons|{lev})"]]]) for lev in terms]
        se = _dense_se(d, X, [_dummies(d, c) for c in terms.values()], Gs, W)
        for data in (None, d):
            p = r.predict(data, se=True)
            np.testing.assert_allclose(p["se"], se, rtol=1e-8)
            np.testing.assert_allclose(p["fit"], r.predict(), rtol=1e-10)


def test_standard_errors_with_a_residual_structure(d: pd.DataFrame) -> None:
    e = d.sort_values(["g"]).reset_index(drop=True)
    e["t"] = e.groupby("g").cumcount()
    r = sp.mixed(e, "y", ["x"], "g", residuals="ar1", residuals_time="t")
    v = r.variance_components
    s2 = v["var(Residual)"]
    (rho,) = [c for k, c in v.items() if k.startswith("rho")]
    same = e["g"].to_numpy()[:, None] == e["g"].to_numpy()[None, :]
    lag = np.abs(e["t"].to_numpy()[:, None] - e["t"].to_numpy()[None, :])
    W = np.linalg.inv(np.where(same, s2 * rho**lag, 0.0))
    X = np.column_stack([np.ones(len(e)), e["x"]])
    G = np.array([[v["var(_cons|g)"]]])
    se = _dense_se(e, X, [_dummies(e, ["g"])], [G], W)
    p = r.predict(e, se=True)
    np.testing.assert_allclose(p["se"], se, rtol=1e-8)
    np.testing.assert_allclose(p["fit"], r.predict(), rtol=1e-10)


def test_standard_errors_of_a_several_level_glmm(d: pd.DataFrame) -> None:
    r = sp.melogit(d, "b ~ x + (1 | g) + (1 | h)")
    p = r.predict(d, se=True, type="linear")
    mu = special.expit(p["fit"].to_numpy())
    v = r.variance_components
    X = np.column_stack([np.ones(len(d)), d["x"]])
    Gs = [np.array([[v[f"var(_cons|{c})"]]]) for c in ("g", "h")]
    Zs = [_dummies(d, [c]) for c in ("g", "h")]
    se = _dense_se(d, X, Zs, Gs, np.diag(mu * (1 - mu)))
    np.testing.assert_allclose(p["se"], se, rtol=1e-8)
    resp = r.predict(d, se=True)
    np.testing.assert_allclose(resp["fit"], mu, rtol=1e-12)
    np.testing.assert_allclose(resp["se"], mu * (1 - mu) * p["se"], rtol=1e-9)


def test_groups_outside_the_sample(d: pd.DataFrame) -> None:
    """Their effects are predicted by zero and carry the prior variance."""
    r = sp.mixed(d, "y ~ x + (1 + x | g)")
    new = pd.DataFrame({"x": [0.0, 1.5], "g": [999, 999]})
    p = r.predict(new, se=True)
    fixed = r.predict(new, include_random=False, se=True)
    np.testing.assert_allclose(p["fit"], fixed["fit"], rtol=1e-14)
    z = np.column_stack([[1.0, 1.0], new["x"]])
    prior = np.einsum("ni,ij,nj->n", z, r._G, z)
    np.testing.assert_allclose(p["se"] ** 2, fixed["se"] ** 2 + prior, rtol=1e-10)
    same = r.predict(new, se=True, se_type="fixed")
    np.testing.assert_allclose(same["se"], fixed["se"], rtol=1e-14)


def test_new_data_after_a_formula(d: pd.DataFrame) -> None:
    r = sp.melogit(d, "b ~ x * C(f) + (1 | g)")
    one = d[d["f"] == "b"].head(4)  # a single factor level
    np.testing.assert_allclose(r.predict(one), r.predict(d).loc[one.index], rtol=1e-12)
    with pytest.raises(MethodIncompatibility, match="missing column"):
        r.predict(one.drop(columns="f"))
    with pytest.raises(Exception, match="level"):
        r.predict(one.assign(f="z"))


def test_ranef_standard_errors(d: pd.DataFrame) -> None:
    """``conditional``: G - G Z'V^{-1}Z G; the three-level fit reports the
    total inner intercept, whose error is the prediction error at x = 0."""
    r = sp.mixed(d, "y ~ x + (1 + x | g)")
    b, joint = r.ranef(conditional_se=True)
    _, cond = r.ranef(conditional_se=True, se_type="conditional")
    key = b.index[4]
    row = d[d["g"] == key]
    Z = np.column_stack([np.ones(len(row)), row["x"]])
    V = Z @ r._G @ Z.T + r.variance_components["var(Residual)"] * np.eye(len(row))
    C = r._G - r._G @ Z.T @ np.linalg.solve(V, Z @ r._G)
    np.testing.assert_allclose(cond.loc[key], np.sqrt(np.diag(C)), rtol=1e-8)
    assert (joint > cond).all().all()
    np.testing.assert_allclose(
        r._random_system().ranef_se(b, joint=True), joint, rtol=1e-10
    )

    m = sp.mixed(d, "y ~ x + (1 | g/k)")
    total, se = m.ranef(conditional_se=True)
    assert se.index.equals(total.index) and (se["_cons"] > 0).all()
    with pytest.raises(MethodIncompatibility, match="se_type"):
        m.ranef(conditional_se=True, se_type="stata")


def test_results_survive_pickling(d: pd.DataFrame) -> None:
    for fit, y in ((sp.mixed, "y"), (sp.mepoisson, "c")):
        r = fit(d, f"{y} ~ x + C(f) + (1 | g) + (1 | h)")
        before = r.predict(d, se=True)
        again = pickle.loads(pickle.dumps(r)).predict(d, se=True)
        pd.testing.assert_frame_equal(before, again)


# ---------------------------------------------------------------------------
# names of the constant
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fit, y", [(sp.mixed, "y"), (sp.melogit, "b")])
def test_intercept_is_a_synonym_of_cons(
    d: pd.DataFrame, fit: Callable, y: str, recwarn: Any
) -> None:
    r = fit(d, y, ["x"], "g")
    assert list(r.params.index) == ["_cons", "x"]
    for name in ("Intercept", "const", "(Intercept)"):
        assert r.params[name] == r.fixed_effects["_cons"]
        assert name in r.params
        assert r.bse[name] == r.std_errors["_cons"]
        assert r.tvalues[name] == r.tvalues["_cons"]
        assert r.pvalues[name] == r.pvalues["_cons"] == r.pvalues[0]
        assert r.vcov().loc[name, "x"] == r.vcov().loc["_cons", "x"]
        assert r.conf_int().loc[name, "lower"] == r.conf_int().loc["_cons", "lower"]
    assert list(r.params[["Intercept", "x"]]) == list(r.params)
    with pytest.raises(KeyError):
        r.params["nope"]
    a, b = sp.lincom(r, "Intercept + x"), sp.lincom(r, "_cons + x")
    assert a["estimate"] == b["estimate"] and a["se"] == b["se"]
    if fit is sp.mixed:
        assert r.wald_test(["Intercept"]) == r.wald_test(["_cons"])
    assert not [w for w in recwarn if issubclass(w.category, DeprecationWarning)]


def test_a_regressor_called_const_keeps_its_name(d: pd.DataFrame) -> None:
    r = sp.mixed(d.assign(const=d["t"]), "y", ["x", "const"], "g")
    assert r.params["const"] == r.params.iloc[2] != r.params["_cons"]
