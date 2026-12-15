"""Options added to existing estimators: identities and refusals (the Stata
and R comparisons are in reference_parity)."""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import statspai as sp
from statspai.exceptions import MethodIncompatibility


@pytest.fixture(scope="module")
def d():
    rng = np.random.default_rng(12)
    n = 300
    d = pd.DataFrame({"x": rng.normal(size=n), "z": rng.uniform(0, 2, n)})
    d["g"] = rng.integers(0, 3, n)
    latent = 0.5 + d.x - 0.6 * d.z + 0.4 * (d.g == 1) + 1.3 * rng.normal(size=n)
    d["y"] = latent.clip(0, 2.5)
    d["lo"] = np.floor(latent)
    d["hi"] = d["lo"] + 1
    d["b"] = (latent > 0.3).astype(int)
    d["f"] = (rng.uniform(size=n) < 0.45).astype(int)
    return d


# -- nested models ---------------------------------------------------------


def test_anova_of_two_models_is_the_wald_f(d):
    a, b = sp.regress("y ~ x", data=d), sp.regress("y ~ x + z + C(g)", data=d)
    tab = sp.anova(a, b)
    rss = [((d["y"] - m.fitted_values()) ** 2).sum() for m in (a, b)]
    f = (rss[0] - rss[1]) / 3 / (rss[1] / 295)
    assert tab["F"].iloc[1] == pytest.approx(f, rel=1e-10)
    assert tab["pvalue"].iloc[1] == pytest.approx(stats.f.sf(f, 3, 295), rel=1e-8)


def test_anova_of_likelihood_models_is_the_lr_test(d):
    a, b = sp.logit("b ~ x", data=d), sp.logit("b ~ x + z", data=d)
    lr = 2 * (b.diagnostics["log_likelihood"] - a.diagnostics["log_likelihood"])
    tab = sp.anova(a, b)
    assert tab["pvalue"].iloc[1] == pytest.approx(stats.chi2.sf(lr, 1), rel=1e-7)


def test_anova_refuses_what_is_not_comparable(d):
    a = sp.regress("y ~ x", data=d)
    with pytest.raises(MethodIncompatibility, match="anova"):
        sp.anova(a, 3)
    with pytest.raises(MethodIncompatibility, match="anova"):
        sp.anova(a, sp.logit("b ~ x + z", data=d))
    with pytest.raises(MethodIncompatibility, match="anova"):
        sp.anova(a, sp.regress("y ~ x + z", data=d.iloc[:200]))
    with pytest.raises(MethodIncompatibility, match="anova"):
        sp.anova(a, sp.regress("y ~ z", data=d))


# -- predictions of censored models ----------------------------------------


def test_tobit_predictions_by_simulation(d):
    m = sp.tobit(d, formula="y ~ x + z", ll=0, ul=2.5)
    new = pd.DataFrame({"x": [0.3], "z": [0.8]})
    mu = float(m.predict(new, what="xb")[0])
    draw = mu + m.model_info["sigma"] * np.random.default_rng(0).normal(size=400_000)
    inside = (draw > 0) & (draw < 2.5)
    for what, value, sd in (
        ("ystar", draw.clip(0, 2.5).mean(), draw.clip(0, 2.5).std()),
        ("e", draw[inside].mean(), draw[inside].std()),
        ("pr", inside.mean(), 0.5),
    ):
        got = float(m.predict(new, what=what)[0])
        assert got == pytest.approx(value, abs=4.5 * sd / np.sqrt(inside.sum()))


def test_tobit_prediction_standard_error_is_the_delta_method(d):
    """For xb it is sqrt(x'Vx); sampling from the estimates' normal law gives
    the one of ystar."""
    m = sp.tobit(d, formula="y ~ x + z", ll=0, ul=2.5)
    new = pd.DataFrame({"x": [0.3, -1.0], "z": [0.8, 1.5]})
    p = m.predict(new, what="xb", se=True)
    X = np.column_stack([np.ones(2), new])
    V = m.vcov().loc[["Intercept", "x", "z"], ["Intercept", "x", "z"]].to_numpy()
    np.testing.assert_allclose(p.iloc[:, 1], np.sqrt(np.diag(X @ V @ X.T)), rtol=1e-9)


def test_predict_at_the_sample_and_unseen_level(d):
    m = sp.tobit(d, formula="y ~ x + C(g)", ll=0, ul=2.5)
    np.testing.assert_allclose(
        m.predict(d, what="ystar"), m.predict(what="ystar"), rtol=1e-12
    )
    with pytest.raises(Exception, match="g"):
        m.predict(pd.DataFrame({"x": [0.0], "g": [9]}))
    with pytest.raises(MethodIncompatibility, match="what"):
        m.predict(d, what="median")


def test_intreg_interval_probabilities_add_to_one(d):
    m = sp.intreg(d, "lo", "hi", ["x", "z"])
    new = d[["x", "z"]].head(4)
    total = sum(m.predict(new, what=w) for w in ("pr(.,0)", "pr(0,1)", "pr(1,.)"))
    np.testing.assert_allclose(total, 1.0, rtol=1e-12)


# -- suest over samples, oaxaca means ---------------------------------------


def test_suest_on_disjoint_samples_has_no_cross_covariance(d):
    m = sp.suest(d, ["y ~ x", "y ~ x"], subset=["f == 0", "f == 1"], names=["a", "b"])
    assert np.abs(m.vcov.iloc[:2, 2:].to_numpy()).max() < 1e-15
    diff = m.params.filter(like="x").to_numpy()
    var = np.square(m.std_errors.filter(like="x").to_numpy())
    chi2 = (diff[0] - diff[1]) ** 2 / var.sum()
    assert m.test_equal("x")["chi2"] == pytest.approx(chi2, rel=1e-10)


def test_suest_subset_must_match_the_equations(d):
    with pytest.raises(MethodIncompatibility, match="subset"):
        sp.suest(d, ["y ~ x", "y ~ x"], subset=["f == 0"])


def test_oaxaca_group_means(d):
    """The means are the group averages; with independent groups the variance
    of the difference is the sum of theirs."""
    m = sp.oaxaca(d, "y", "f", ["x", "z"], means="stochastic").group_means
    by = [d.loc[d.f == k, "y"] for k in (0, 1)]
    got = m.iloc[:, 0].to_numpy()
    assert sorted(got[:2]) == pytest.approx(sorted(v.mean() for v in by), rel=1e-12)
    assert got[2] == pytest.approx(got[0] - got[1], rel=1e-9)
    se = m.iloc[:, 1].to_numpy()
    assert se[2] == pytest.approx(np.hypot(se[0], se[1]), rel=1e-9)


# -- bounds, OPG, alpha, rho, bias ------------------------------------------


def test_mle_with_the_estimate_on_a_bound_is_the_fit_with_it_fixed():
    y = np.random.default_rng(0).normal(2.0, 3.0, 200)

    def loglik(t):
        return stats.norm.logpdf(y, t[0], t[1])

    with pytest.warns(UserWarning, match="bound"):
        m = sp.mle(loglik, start={"m": 0.0, "s": 1.0}, upper={"m": 1.0})
    assert m.params["m"] == 1.0
    s = np.sqrt(np.mean((y - 1.0) ** 2))
    assert m.params["s"] == pytest.approx(s, rel=1e-6)
    assert m.std_errors["s"] == pytest.approx(s / np.sqrt(400), rel=1e-4)
    assert np.isnan(m.std_errors["m"])


def test_mle_bounds_refusals():
    y = np.arange(5.0)

    def loglik(t):
        return stats.norm.logpdf(y, t[0], 1.0)

    for kw in (
        dict(lower={"q": 0}),
        dict(lower=3.0, upper=2.0),
        dict(upper={"m": -1.0}),  # the start lies outside
        dict(lower=[0.0, 1.0]),
    ):
        with pytest.raises(MethodIncompatibility, match="mle"):
            sp.mle(loglik, start={"m": 0.0}, **kw)


def test_nls_opg_of_a_linear_model():
    """Scores of y = a + b x under normal errors: x_i e_i / s2."""
    rng = np.random.default_rng(2)
    d = pd.DataFrame({"x": rng.normal(size=80)})
    d["y"] = 1 + 2 * d.x + rng.normal(size=80)
    m = sp.nls("y ~ {a} + {b}*x", d, vce="opg")
    X = np.column_stack([np.ones(80), d.x])
    e = d.y - X @ np.linalg.lstsq(X, d.y, rcond=None)[0]
    S = X * np.asarray(e)[:, None] / np.mean(e**2)
    # the variance is a parameter of the likelihood too
    s4 = (np.asarray(e) ** 2 / np.mean(e**2) - 1) / 2
    J = np.column_stack([S, s4])
    se = np.sqrt(np.diag(np.linalg.inv(J.T @ J)))[:2]
    np.testing.assert_allclose(m.std_errors[["a", "b"]], se, rtol=1e-6)


def test_alpha_pairwise_equals_listwise_without_missing_values():
    rng = np.random.default_rng(1)
    f = rng.normal(size=(60, 1))
    d = pd.DataFrame(f + rng.normal(size=(60, 3)), columns=list("abc"))
    both = [
        sp.cronbach_alpha(d, list("abc"), missing=how)
        for how in ("casewise", "pairwise")
    ]
    assert both[0].alpha == pytest.approx(both[1].alpha, rel=1e-12)
    with pytest.raises(MethodIncompatibility, match="missing"):
        sp.cronbach_alpha(d, list("abc"), missing="some")


def test_spearman_beta_pvalue_is_close_to_the_permutation_law():
    rng = np.random.default_rng(4)
    d = pd.DataFrame({"x": rng.permutation(12), "y": np.arange(12)})
    d.loc[:7, "x"] = np.sort(d.loc[:7, "x"])
    m = sp.spearman(d, "x", "y", pvalue="beta")
    rho = m.estimates["rho"]
    r = np.arange(12) - 5.5
    perm = np.array([rng.permutation(r) @ r for _ in range(60_000)]) / (r @ r)
    exact = np.mean(np.abs(perm) >= abs(rho) - 1e-12)
    assert 0.005 < exact < 0.5
    assert m.pvalue == pytest.approx(exact, abs=0.01)


def test_vector_bootstrap_and_jackknife_have_bias():
    d = pd.DataFrame({"y": np.random.default_rng(0).exponential(size=40)})

    def stat(s):
        return pd.Series({"mean": s["y"].mean(), "var": s["y"].var(ddof=0)})

    b = sp.bootstrap(d, stat, n_boot=200, seed=1)
    np.testing.assert_allclose(
        b.bias[["mean", "var"]],
        (b.replicates.mean() - b.params)[["mean", "var"]],
        rtol=1e-10,
        atol=1e-15,
    )
    j = sp.jackknife(d, stat)
    # exact: the jackknife bias of the plug-in variance is -s2 / n
    assert j.bias["var"] == pytest.approx(-d["y"].var() / 40, rel=1e-9)
    assert j.bias["mean"] == pytest.approx(0.0, abs=1e-12)


def test_no_warning_from_a_plain_interior_fit():
    y = np.random.default_rng(0).normal(2.0, 3.0, 100)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = sp.mle(
            lambda t: stats.norm.logpdf(y, t[0], t[1]),
            start={"m": 0.0, "s": 1.0},
            lower={"s": 1e-6},
        )
    assert m.params["s"] == pytest.approx(y.std(), rel=1e-6)
    assert not m.model_info["at_bound"]
