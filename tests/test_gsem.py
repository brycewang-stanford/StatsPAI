"""``sp.gsem``: closed-form likelihoods, invariances and refused calls.

Agreement with Stata is in ``tests/reference_parity``.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import multivariate_normal

import statspai as sp
from statspai.exceptions import ColumnNotFound, DataInsufficient, MethodIncompatibility


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(11)
    n = 400
    x, z = rng.normal(size=(2, n))
    g = np.repeat(np.arange(80), 5)
    f = 0.4 * x + rng.normal(size=n)
    a = rng.normal(size=80)[g]
    return pd.DataFrame(
        {
            "x": x,
            "z": z,
            "g": g,
            "y1": f + rng.normal(size=n),
            "y2": 1 + 0.8 * f + rng.normal(size=n),
            "y3": -1 + 0.6 * f + rng.normal(size=n),
            "b": (0.2 + 0.5 * x + 0.8 * a + rng.logistic(size=n) > 0).astype(int),
            "c": rng.poisson(np.exp(0.2 + 0.3 * x + 0.5 * a)),
            "r": 1 + 0.5 * x + 0.7 * a + rng.normal(size=n),
            "w": rng.integers(1, 4, size=n),
            "s": np.where(np.arange(n) % 2, "u", "v"),
        }
    )


def test_gaussian_factor_model_reaches_the_normal_likelihood(df):
    """With Gaussian items the integral is known: the quadrature likelihood
    equals the multivariate normal one at the implied moments."""
    fit = sp.gsem(["L =~ y1 + y2 + y3", "L ~ x"], df)
    p = fit.params
    items = ["y1", "y2", "y3"]
    lam = p[[f"{y}:L" for y in items]].to_numpy()
    mean = (
        p[[f"{y}:_cons" for y in items]].to_numpy()[None]
        + np.outer(p["L:x"] * df["x"], lam)
    )  # fmt: skip
    cov = p["/var(e.L)"] * np.outer(lam, lam)
    cov += np.diag(p[[f"/var(e.{y})" for y in items]])
    resid = df[items].to_numpy() - mean
    exact = multivariate_normal(np.zeros(3), cov).logpdf(resid).sum()
    assert fit.loglik == pytest.approx(exact, rel=1e-10)
    # and the maximum is the one of the moment-based engine
    ref = sp.path_analysis("L =~ y1 + y2 + y3\nL ~ x", df).params
    ref = ref.set_index(["lhs", "op", "rhs"])["est"]
    assert p["y2:L"] == pytest.approx(ref[("L", "=~", "y2")], abs=1e-5)
    assert p["L:x"] == pytest.approx(ref[("L", "~", "x")], abs=1e-5)


def test_random_intercept_regression_is_mixed_ml(df):
    fit = sp.gsem("r ~ x + A", df, latent="A", group="g")
    ref = sp.mixed(df, "r", ["x"], group="g", method="ml")
    assert fit.loglik == pytest.approx(ref.log_likelihood, rel=1e-8)
    for ours, theirs in (("r:x", "x"), ("r:_cons", "_cons")):
        assert fit.params[ours] == pytest.approx(ref.params[theirs], abs=1e-5)


def test_random_intercept_logit_is_melogit(df):
    fit = sp.gsem("b ~ x + A", df, family="logit", latent="A", group="g", intpoints=7)
    ref = sp.melogit(df, "b", ["x"], group="g", nAGQ=7)
    # melogit places the nodes at the mode, gsem at the mean and variance
    assert fit.params["b:x"] == pytest.approx(ref.params["x"], rel=1e-3)
    assert fit.loglik == pytest.approx(ref.log_likelihood, rel=1e-5)


def test_anchoring_the_variance_or_a_path_is_the_same_fit(df):
    path = sp.gsem("L =~ y1 + y2 + y3", df)
    var = sp.gsem(["L =~ y1 + y2 + y3", "L ~~ 1*L"], df)
    assert var.loglik == pytest.approx(path.loglik, rel=1e-10)
    scale = np.sqrt(path.params["/var(L)"])
    for y in ("y1", "y2", "y3"):
        assert abs(var.params[f"{y}:L"]) == pytest.approx(
            path.params[f"{y}:L"] * scale, rel=1e-5
        )


def test_shared_labels_are_equal_and_nested(df):
    free = sp.gsem("L =~ y1 + y2 + y3", df)
    same = sp.gsem("L =~ y1 + a*y2 + a*y3", df)
    assert same.params["y2:L"] == pytest.approx(same.params["y3:L"], rel=1e-12)
    assert same.n_free == free.n_free - 1
    assert same.loglik < free.loglik


def test_frequency_weights_are_repeated_rows(df):
    long = df.loc[df.index.repeat(df["w"])].reset_index(drop=True)
    a = sp.gsem("L =~ y1 + y2 + y3", df, weights="w", weights_as="frequency")
    b = sp.gsem("L =~ y1 + y2 + y3", long)
    assert a.loglik == pytest.approx(b.loglik, rel=1e-10)
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-6)


def test_sampling_weights_select_the_sandwich(df):
    d = df.assign(v=2.5)
    a = sp.gsem("L =~ y1 + y2 + y3", d, weights="v", weights_as="sampling")
    b = sp.gsem("L =~ y1 + y2 + y3", d, vce="robust")
    assert a.vce == "robust"
    np.testing.assert_allclose(a.params, b.params, atol=1e-6)
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-6)


def test_predictions_and_margins(df):
    fit = sp.gsem(
        ["c ~ x + C(s) + A", "r ~ x + A"],
        df,
        family={"c": "poisson"},
        latent="A",
        group="g",
    )
    p = fit.params
    fixed = fit.predict("fixedonly")["c"]
    marginal = fit.predict("marginal")["c"]
    # a log link with a normal latent variable multiplies the mean by
    # exp(var / 2)
    load = p["c:A"]
    ratio = np.exp(0.5 * load**2 * p["/var(A)"])
    np.testing.assert_allclose(marginal / fixed, ratio, rtol=1e-10)
    me = fit.margins("*", equation="c").set_index("term")
    assert me.loc["x", "estimate"] == pytest.approx((p["c:x"] * marginal).mean())
    assert fit.latent.shape[0] == df["g"].nunique()
    assert list(fit.predict("xb", equation="r").columns) == ["r"]


def test_result_reads_as_text(df):
    fit = sp.gsem("L =~ y1 + y2 + y3", df)
    text = fit.summary()
    assert "Generalized structural equation model" in text
    assert "var(e.y2)" in text
    t = fit.tidy()
    assert {"term", "estimate", "std_error", "p_value"} <= set(t.columns)
    assert fit.aic == pytest.approx(-2 * fit.loglik + 2 * fit.n_free)


@pytest.mark.parametrize(
    "model, kw, error, text",
    [
        ("y1 ~ x", {}, MethodIncompatibility, "no latent variable"),
        ("y1 ~ x + L", {}, MethodIncompatibility, "no latent variable"),
        ("L =~ y1 + nope", {}, MethodIncompatibility, "nope"),
        ("L =~ y1 + y2\ny3 ~ nope", {}, ColumnNotFound, "nope"),
        ("L =~ y1 + y2", {"family": "beta"}, MethodIncompatibility, "family"),
        ("L =~ y1 + y2", {"family": {"q": "logit"}}, MethodIncompatibility, "q"),
        ("L =~ y1 + y2", {"alpha": 2}, MethodIncompatibility, "alpha"),
        ("L =~ y1 + y2", {"intpoints": 0}, MethodIncompatibility, "intpoints"),
        ("L =~ b + y1", {"family": {"y1": "logit"}}, MethodIncompatibility, "y1"),
        (
            ["r ~ A", "A ~ x"],
            {"group": "g", "latent": "A"},
            MethodIncompatibility,
            "varies within",
        ),
        (
            "r ~ x + A",
            {"latent": "A", "group": "g", "weights": "w"},
            MethodIncompatibility,
            "varies within",
        ),
    ],
)
def test_refused_calls(df, model, kw, error, text):
    with pytest.raises(error, match=text):
        sp.gsem(model, df, **kw)


def test_too_few_rows_are_refused(df):
    with pytest.raises(DataInsufficient):
        sp.gsem("L =~ y1 + y2 + y3", df.head(6))


def test_unknown_prediction_is_refused(df):
    fit = sp.gsem("L =~ y1 + y2 + y3", df)
    with pytest.raises(MethodIncompatibility, match="type must be"):
        fit.predict("median")
    with pytest.raises(MethodIncompatibility, match="not a response"):
        fit.predict("mu", equation="x")
