"""``sp.glm`` beyond the plain fit: HAC kernels, constraints, influence,
Tweedie, user-defined families and links, the canonical negative binomial; and
``sp.gee`` / ``sp.tnbreg`` / ``sp.estat`` options added with them. Known truths
and edge cases; Stata and R are in ``reference_parity/test_glm_gee_b7_parity``.
"""

import numpy as np
import pandas as pd
import pytest

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility


def _data(n=240, seed=12):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame(
        {
            "x1": rng.normal(size=n),
            "x2": rng.random(n),
            "w": rng.integers(1, 4, n),
            "id": np.repeat(np.arange(n // 6), 6),
            "t": np.tile(np.arange(6), n // 6),
        }
    )
    mu = np.exp(0.6 + 0.4 * d.x1 - 0.5 * d.x2)
    d["y"] = rng.poisson(mu * rng.gamma(2.0, 0.5, n))
    d["c"] = rng.gamma(3.0, mu / 3.0)
    d["p"] = np.clip(rng.beta(3 * mu / (1 + mu), 3 / (1 + mu)), 1e-3, 1 - 1e-3)
    return d


# -- HAC ---------------------------------------------------------------------


@pytest.mark.parametrize("kernel", ["bartlett", "parzen", "qs"])
def test_hac_variance_written_out(kernel):
    d = _data()
    L = 5
    fit = sp.glm(
        "y ~ x1 + x2", data=d, family="poisson", robust="hac", lags=L, hac_kernel=kernel
    )
    X, mu = fit.data_info["X"], fit.data_info["fitted_values"]
    S = X * (d.y.to_numpy() - mu)[:, None]

    def weight(j):
        z = j / (L + 1)
        if kernel == "bartlett":
            return max(1 - z, 0)
        if kernel == "parzen":
            return 1 - 6 * z**2 + 6 * z**3 if z <= 0.5 else 2 * max(1 - z, 0) ** 3
        a = 6 * np.pi * z / 5
        return 3 / a**2 * (np.sin(a) / a - np.cos(a))

    M = S.T @ S
    for j in range(1, len(d)):
        C = S[j:].T @ S[:-j]
        M = M + weight(j) * (C + C.T)
    B = np.linalg.inv(X.T @ (mu[:, None] * X))
    np.testing.assert_allclose(fit.std_errors, np.sqrt(np.diag(B @ M @ B)), rtol=1e-9)


def test_hac_kernel_refusals():
    d = _data()
    for opts in (
        dict(robust="hac", lags=2, hac_kernel="triangle"),
        dict(robust="robust", hac_kernel="parzen"),
        dict(robust="hac gallant 3", hac_kernel="qs"),
    ):
        with pytest.raises(MethodIncompatibility):
            sp.glm("y ~ x1", data=d, family="poisson", **opts)


# -- constraints -------------------------------------------------------------


def test_fixing_a_coefficient_is_an_offset():
    d = _data()
    d["part"] = 0.3 * d.x1
    a = sp.glm("y ~ x1 + x2", data=d, family="poisson", constraints="x1 = 0.3")
    b = sp.glm("y ~ x2", data=d, family="poisson", offset="part")
    assert a.params["x1"] == 0.3
    assert a.std_errors["x1"] == 0
    for name in ("Intercept", "x2"):
        assert a.params[name] == pytest.approx(b.params[name], abs=1e-9)
        assert a.std_errors[name] == pytest.approx(b.std_errors[name], rel=1e-8)
    assert a.data_info["df_resid"] == b.data_info["df_resid"]
    assert a.diagnostics["Deviance"] == pytest.approx(b.diagnostics["Deviance"])


def test_equal_slopes_are_a_regression_on_the_sum():
    d = _data()
    d["both"] = d.x1 + d.x2
    for vce in ("nonrobust", "robust"):
        a = sp.glm(
            "c ~ x1 + x2", data=d, family="gamma", link="log", vce=vce,
            constraints=["x1 = x2"], tol=1e-12,
        )  # fmt: skip
        b = sp.glm("c ~ both", data=d, family="gamma", link="log", vce=vce, tol=1e-12)
        # equal up to rounding: the constrained fit maps one parameter back to
        # both slopes by a matrix product, 1 ulp apart on Linux / Windows 3.13
        assert a.params["x1"] == pytest.approx(a.params["x2"], rel=1e-13)
        assert a.params["x1"] == pytest.approx(b.params["both"], abs=1e-9)
        assert a.std_errors["x2"] == pytest.approx(b.std_errors["both"], rel=1e-7)


def test_constraint_already_true_changes_nothing():
    d = _data()
    free = sp.glm("y ~ x1 + x2", data=d, family="poisson", tol=1e-13)
    at = sp.glm(
        "y ~ x1 + x2",
        data=d,
        family="poisson",
        tol=1e-13,
        constraints=f"x1 = {free.params['x1']!r}".replace("np.float64(", "").rstrip(
            ")"
        ),
    )
    np.testing.assert_allclose(at.params, free.params, atol=1e-8)


def test_constraint_refusals():
    d = _data()
    k = dict(data=d, family="poisson")
    for bad in ("x9 = 1", ["x1 = 1", "x1 = 2"], ["x1=0", "x2=0", "Intercept=0"]):
        with pytest.raises(MethodIncompatibility):
            sp.glm("y ~ x1 + x2", constraints=bad, **k)


# -- leverage and scaled residuals -------------------------------------------


def test_influence_of_a_linear_model():
    # hat = diag X(X'X)^-1 X'; Cook's distance = the squared move of the
    # fitted values when the row is left out, over k s^2
    d = _data(60)
    fit = sp.glm("c ~ x1 + x2", data=d)
    X, y = fit.data_info["X"], d.c.to_numpy()
    H = X @ np.linalg.solve(X.T @ X, X.T)
    table = fit.influence()
    np.testing.assert_allclose(table["hat"], np.diag(H), rtol=1e-10)
    s2 = np.sum((y - H @ y) ** 2) / (len(y) - 3)
    for i in (0, 17, 59):
        keep = np.arange(len(y)) != i
        b = np.linalg.lstsq(X[keep], y[keep], rcond=None)[0]
        move = X @ (fit.params.to_numpy() - b)
        assert table["cooksd"].iloc[i] == pytest.approx(move @ move / (3 * s2))
    scaled = (y - H @ y) / np.sqrt(s2 * (1 - np.diag(H)))
    np.testing.assert_allclose(table["standardized_pearson"], scaled, rtol=1e-9)


@pytest.mark.parametrize("family", ["poisson", "gamma"])
def test_influence_of_a_weighted_row_is_that_of_one_copy(family):
    d = _data(84)
    d["y"] = d.y + 0.5 * (family == "gamma")
    long = d.loc[d.index.repeat(d.w)]
    k = dict(family=family, tol=1e-13)
    a = sp.glm("y ~ x1", data=d, weights="w", weights_as="frequency", **k)
    b = sp.glm("y ~ x1", data=long.reset_index(drop=True), **k)
    first = np.r_[0, np.cumsum(d.w)[:-1]]
    ia, ib = a.influence(), b.influence().iloc[first]
    for name in ("hat", "cooksd", "standardized_pearson"):
        np.testing.assert_allclose(ia[name], ib[name], rtol=1e-8)


def test_influence_index_and_bad_option():
    d = _data(60)
    d.loc[4, "x1"] = np.nan
    d.index = [f"r{i}" for i in range(60)]
    fit = sp.glm("y ~ x1", data=d, family="poisson")
    assert list(fit.influence().index) == [f"r{i}" for i in range(60) if i != 4]
    with pytest.raises(MethodIncompatibility):
        fit.residuals("quantile")


# -- Tweedie -----------------------------------------------------------------


def test_tweedie_contains_the_classical_families():
    d = _data()
    k = dict(data=d, link="log", tol=1e-13, information="expected")
    for p, family, y in ((2, "gamma", "c"), (3, "inverse_gaussian", "c")):
        a = sp.glm(f"{y} ~ x1 + x2", family="tweedie", tweedie_power=p, **k)
        b = sp.glm(f"{y} ~ x1 + x2", family=family, **k)
        np.testing.assert_allclose(a.params, b.params, atol=1e-9)
        np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-8)
    a = sp.glm("y ~ x1 + x2", family="tweedie", tweedie_power=1, **k)
    b = sp.glm("y ~ x1 + x2", family="poisson", scale="x2", **k)
    np.testing.assert_allclose(a.params, b.params, atol=1e-9)
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-8)


def test_tweedie_density_is_a_mixture():
    # written out for a few rows: a Poisson number of gamma variables
    from scipy import stats

    from statspai.regression._glm_tweedie import tweedie_log_density

    p, phi, mu = 1.4, 0.7, 2.0
    lam = mu ** (2 - p) / (phi * (2 - p))
    shape, scale = (2 - p) / (p - 1), phi * (p - 1) * mu ** (p - 1)
    y = np.array([0.05, 1.0, 6.0])
    n = np.arange(1, 80)[:, None]
    want = np.sum(
        stats.poisson.pmf(n, lam) * stats.gamma.pdf(y, n * shape, scale=scale), axis=0
    )
    got = np.exp(tweedie_log_density(y, np.full(3, mu), phi, p))
    np.testing.assert_allclose(got, want, rtol=1e-10)
    zero = np.exp(tweedie_log_density(np.zeros(1), np.full(1, mu), phi, p))
    assert zero[0] == pytest.approx(np.exp(-lam), rel=1e-12)


def test_tweedie_refusals():
    d = _data()
    with pytest.raises(MethodIncompatibility, match="power"):
        sp.glm("c ~ x1", data=d, family="tweedie", tweedie_power=0.5)
    with pytest.raises(MethodIncompatibility, match="tweedie"):
        sp.glm("c ~ x1", data=d, family="gamma", tweedie_power=1.5)
    d["neg"] = d.c - 5
    with pytest.raises(MethodIncompatibility):
        sp.glm("neg ~ x1", data=d, family="tweedie", tweedie_power=1.5)


# -- user-defined variance and link ------------------------------------------


def test_custom_family_repeats_a_built_in_one():
    d = _data()
    k = dict(data=d, link="log", tol=1e-12, information="expected")
    fam = sp.custom_family(lambda m: m, bounds=(0, None), dispersion=1.0)
    a = sp.glm("y ~ x1 + x2", family=fam, **k)
    b = sp.glm("y ~ x1 + x2", family="poisson", **k)
    np.testing.assert_allclose(a.params, b.params, atol=1e-9)
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-8)
    # the quasi-deviance by quadrature, zeros included
    assert a.diagnostics["Deviance"] == pytest.approx(
        b.diagnostics["Deviance"], rel=1e-9
    )
    assert np.isnan(a.diagnostics["Log-Likelihood"])
    sq = sp.custom_family(lambda m: m**2, bounds=(0, None))
    a = sp.glm("c ~ x1 + x2", family=sq, **k)
    b = sp.glm("c ~ x1 + x2", family="gamma", **k)
    np.testing.assert_allclose(a.params, b.params, atol=1e-8)
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-7)


def test_custom_link_with_and_without_its_derivative():
    d = _data()
    k = dict(data=d, family="poisson", tol=1e-12)
    parts = (lambda m: np.log(m), lambda e: np.exp(e))
    b = sp.glm("y ~ x1 + x2", **k)
    for link in (
        sp.custom_link(*parts),
        sp.custom_link(*parts, deriv=lambda m: 1 / m),
    ):
        a = sp.glm("y ~ x1 + x2", link=link, **k)
        np.testing.assert_allclose(a.params, b.params, atol=1e-8)
        np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-6)


def test_custom_refusals():
    with pytest.raises(MethodIncompatibility, match="undo"):
        sp.custom_link(np.log, lambda e: e)
    with pytest.raises(MethodIncompatibility, match="deriv"):
        sp.custom_link(np.log, np.exp, deriv=lambda m: m)
    with pytest.raises(MethodIncompatibility):
        sp.custom_family("mu")
    with pytest.raises(MethodIncompatibility, match="empty"):
        sp.custom_family(lambda m: m, bounds=(1, 0))
    with pytest.raises(MethodIncompatibility, match="dispersion"):
        sp.custom_family(lambda m: m, dispersion=-1)
    with pytest.raises(MethodIncompatibility, match="built-in"):
        sp.custom_family(lambda m: m, name="poisson")
    bad = sp.custom_family(lambda m: np.ones(3))
    with pytest.raises(MethodIncompatibility, match="shape"):
        sp.glm("c ~ x1", data=_data(), family=bad)


# -- negative binomial with its canonical link -------------------------------


def test_canonical_link_fit_is_the_joint_maximum():
    d = _data()
    k = dict(data=d, family="negative_binomial", link="nbinomial")
    fit = sp.glm("y ~ x1", **k)
    top = fit.diagnostics["Log-Likelihood"]
    lna, se = fit.model_info["lnalpha"], fit.model_info["lnalpha_se"]
    # the profile log-likelihood in ln(alpha) peaks at the estimate, with
    # curvature 1 / se^2
    h = 0.2 * se
    ll = [
        sp.glm("y ~ x1", nb_alpha=float(np.exp(lna + s)), **k).diagnostics[
            "Log-Likelihood"
        ]
        for s in (-h, h)
    ]
    assert max(ll) < top
    curvature = (2 * top - ll[0] - ll[1]) / h**2
    assert curvature == pytest.approx(1 / se**2, rel=0.02)  # h^2 error


# -- gee, tnbreg, estat ------------------------------------------------------


def test_gee_ar_order_is_bounded_by_the_panel():
    d = _data()
    k = dict(id="id", time="t", family="poisson")
    with pytest.raises((DataInsufficient, MethodIncompatibility)):
        sp.gee("y ~ x1", d, corstr="ar6", **k)
    with pytest.raises(MethodIncompatibility, match="corstr"):
        sp.gee("y ~ x1", d, corstr="ar0", **k)
    a = sp.gee("y ~ x1", d, corstr="ar 2", **k)
    b = sp.gee("y ~ x1", d, corstr="ar(2)", **k)
    np.testing.assert_array_equal(a.params, b.params)


def test_gee_negative_binomial_alpha():
    d = _data()
    k = dict(id="id", time="t", link="log")
    # alpha towards 0 is the Poisson variance
    a = sp.gee("y ~ x1", d, family="negative_binomial", nb_alpha=1e-10, **k)
    b = sp.gee("y ~ x1", d, family="poisson", **k)
    np.testing.assert_allclose(a.params, b.params, atol=1e-8)
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-7)
    with pytest.raises(MethodIncompatibility, match="nb_alpha"):
        sp.gee("y ~ x1", d, family="poisson", nb_alpha=0.5, **k)
    with pytest.raises(MethodIncompatibility, match="nb_alpha"):
        sp.gee("y ~ x1", d, family="negative_binomial", nb_alpha=-1.0, **k)


def test_truncated_nb1_prediction_and_refusal():
    d = _data()
    d = d[d.y > 0]
    fit = sp.tnbreg("y ~ x1", data=d, dispersion="constant")
    delta = fit.model_info["dispersion"]
    assert delta == pytest.approx(np.exp(fit.params["lndelta"]))
    mu = fit.predict(what="n")
    p0 = (1 + delta) ** (-mu / delta)  # Pr(Y = 0) of an NB1
    np.testing.assert_allclose(fit.predict(what="cm"), mu / (1 - p0), rtol=1e-10)
    with pytest.raises(MethodIncompatibility, match="dispersion"):
        sp.tnbreg("y ~ x1", data=d, dispersion="nb3")


def test_poisson_gof_statistics_and_refusals():
    d = _data()
    fit = sp.poisson("y ~ x1", data=d)
    got = sp.estat(fit, "gof", print_results=False)
    mu = fit.predict()
    assert got["pearson"] == pytest.approx(np.sum((d.y - mu) ** 2 / mu))
    ratio = np.where(d.y > 0, d.y * np.log(np.maximum(d.y, 1) / mu), 0)
    assert got["deviance"] == pytest.approx(2 * np.sum(ratio - (d.y - mu)))
    assert got["df"] == len(d) - 2
    with pytest.raises(MethodIncompatibility, match="gof"):
        sp.estat(sp.nbreg("y ~ x1", data=d), "gof")
    with pytest.raises(MethodIncompatibility, match="frequency"):
        sp.estat(
            sp.poisson("y ~ x1", data=d, weights="w", weights_as="sampling"), "gof"
        )


def test_poisson_fit_statistics_count_the_frequencies():
    d = _data()
    long = d.loc[d.index.repeat(d.w)].reset_index(drop=True)
    a = sp.poisson("y ~ x1", data=d, weights="w", weights_as="frequency").diagnostics
    b = sp.poisson("y ~ x1", data=long).diagnostics
    for name in (
        "Deviance",
        "Pearson chi2",
        "Dispersion (Pearson chi2 / df)",
        "Overdispersion test (C-T)",
        "Overdispersion p-value",
    ):
        assert a[name] == pytest.approx(b[name], rel=1e-8), name


def test_grouped_binomial_residuals_count_the_trials():
    """Squared deviance residuals add up to the deviance, and the Pearson
    residual is that of the count of successes."""
    rng = np.random.default_rng(5)
    df = pd.DataFrame({"x": rng.normal(size=80), "n": rng.integers(2, 9, 80)})
    df["s"] = rng.binomial(df["n"], 1 / (1 + np.exp(-0.3 * df["x"])))
    df["f"] = df["n"] - df["s"]
    fit = sp.glm("cbind(s, f) ~ x", data=df, family="binomial")
    mu = np.asarray(fit.fitted_values())
    pearson = fit.residuals("pearson")
    by_hand = (df["s"] - df["n"] * mu) / np.sqrt(df["n"] * mu * (1 - mu))
    np.testing.assert_allclose(pearson, by_hand, rtol=1e-12)
    deviance = fit.diagnostics["Deviance"]
    assert np.sum(fit.residuals("deviance") ** 2) == pytest.approx(deviance, rel=1e-12)
    np.testing.assert_allclose(fit.influence()["pearson"], pearson, rtol=1e-14)


def test_fitted_weights_are_stored_with_the_trials():
    rng = np.random.default_rng(6)
    df = pd.DataFrame({"x": rng.normal(size=60), "s": rng.binomial(5, 0.4, 60)})
    df["f"], df["k"] = 5 - df["s"], 1 + np.arange(60) % 3
    assert sp.glm("s ~ x", df, family="poisson").data_info["fit_weights"] is None
    opts = dict(family="binomial", tol=1e-13)
    fit = sp.glm("cbind(s, f) ~ x", df, weights="k", weights_as="frequency", **opts)
    np.testing.assert_allclose(fit.data_info["fit_weights"], 5 * df["k"])
    # sp.profile_ci reads them: the interval is that of the expanded rows
    long = df.loc[df.index.repeat(df["k"])].reset_index(drop=True)
    want = sp.profile_ci(sp.glm("cbind(s, f) ~ x", long, **opts))
    np.testing.assert_allclose(sp.profile_ci(fit), want, rtol=1e-6)
