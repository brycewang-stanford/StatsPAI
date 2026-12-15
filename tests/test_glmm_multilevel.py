"""Multi-level GLMMs and ordered models against direct integration, dense
linear algebra and exact identities (no external reference needed)."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, special, stats

import statspai as sp
from statspai.exceptions import MethodIncompatibility


@pytest.fixture(scope="module")
def d() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    rater = [0.7, -0.8, 0.2, 0.5, -0.4, -0.3]
    rows = []
    for j in range(24):
        u, s = rng.normal(0, [0.8, 0.4])
        for i in range(rng.integers(2, 5)):
            v = rng.normal(0, 0.7)
            for _ in range(rng.integers(2, 6)):
                x, z = rng.normal(size=2).round(3)
                r = int(rng.integers(0, 6))
                eta = 0.2 + 0.6 * x + u + s * x + v + rater[r]
                lat = 0.6 * eta + np.exp(0.3 * z) * rng.normal()
                rows.append(
                    dict(
                        g=j,
                        c=i,
                        r=r,
                        big=j // 3,
                        x=x,
                        z=z,
                        y=float(rng.uniform() < special.expit(eta)),
                        n=float(rng.poisson(np.exp(0.4 * eta))),
                        o=int(np.searchsorted([-0.6, 0.5], lat)),
                        q=round(eta + rng.normal(), 4),
                    )
                )
    out = pd.DataFrame(rows)
    out["gc"] = out["g"] * 10 + out["c"]  # unique label of the inner group
    return out


def _tree_loglik(d: pd.DataFrame, beta: np.ndarray, var: Any, k: int) -> float:
    """The library's nested rule at given parameters (variances ``var``)."""
    from statspai.multilevel._glmm_problem import FamilyKernel, TreeLikelihood
    from statspai.multilevel.glmm import _resolve_family

    one = np.ones((len(d), 1))
    lik = TreeLikelihood(d, ["g", "c"], [one, one], k)
    s = d.iloc[lik.order]
    kernel = FamilyKernel(
        _resolve_family("binomial"), s["y"].to_numpy(), np.ones(len(s))
    )
    eta = beta[0] + beta[1] * s["x"].to_numpy()
    out = lik.unit_loglik(eta, [np.array([[v]]) for v in var], kernel)
    return float(np.sum(out))


def _brute_force(d: pd.DataFrame, beta: np.ndarray, var: Any) -> float:
    """Trapezoid sums over a fine grid in both random effects."""
    grid = np.linspace(-8.5, 8.5, 601)
    h = grid[1] - grid[0]
    phi = stats.norm.pdf(grid) * h
    total = 0.0
    for _, a in d.groupby("g"):
        log_u = np.zeros(grid.size)
        for _, b in a.groupby("c"):
            eta = (beta[0] + beta[1] * b["x"].to_numpy())[:, None, None]
            eta = eta + np.sqrt(var[0]) * grid[None, :, None]
            eta = eta + np.sqrt(var[1]) * grid[None, None, :]
            ll = b["y"].to_numpy()[:, None, None] * eta - np.logaddexp(0.0, eta)
            log_u += np.log(np.exp(ll.sum(axis=0)) @ phi)
        total += np.log(np.exp(log_u) @ phi)
    return float(total)


def test_nested_quadrature_converges_to_the_integral(d: pd.DataFrame) -> None:
    small = d[d["g"] < 8]
    beta, var = np.array([0.1, 0.5]), (0.7, 0.9)
    truth = _brute_force(small, beta, var)
    err = [abs(_tree_loglik(small, beta, var, k) - truth) for k in (1, 5, 15)]
    assert err[0] > err[1] > err[2]
    assert err[2] < 1e-7


def test_nested_and_crossed_laplace_agree_on_nested_labels(d: pd.DataFrame) -> None:
    """Factors that nest are the same model either way; the two likelihoods
    are computed by different algorithms (tree elimination, sparse LU)."""
    a = sp.melogit(d, "y", ["x"], ["g", "c"])
    b = sp.melogit(d, "y", ["x"], ["g", "gc"], crossed=True)
    assert a.log_likelihood == pytest.approx(b.log_likelihood, abs=1e-9)
    np.testing.assert_allclose(a.params, b.params, rtol=1e-6)
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-5)
    np.testing.assert_allclose(
        list(a.variance_components.values()),
        list(b.variance_components.values()),
        rtol=1e-5,
    )


def test_crossed_laplace_matches_the_dense_formula(d: pd.DataFrame) -> None:
    r = sp.melogit(d, "y", ["x"], ["g", "r"], crossed=True)
    Z = np.hstack([pd.get_dummies(d[c]).to_numpy(dtype=float) for c in ("g", "r")])
    v = list(r.variance_components.values())
    prec = np.repeat([1 / v[0], 1 / v[1]], [d["g"].nunique(), d["r"].nunique()])
    xb = r.params["_cons"] + r.params["x"] * d["x"].to_numpy()
    y = d["y"].to_numpy()

    b = np.zeros(Z.shape[1])
    for _ in range(25):  # Newton to the mode
        mu = special.expit(xb + Z @ b)
        H = Z.T @ ((mu * (1 - mu))[:, None] * Z) + np.diag(prec)
        b = b + np.linalg.solve(H, Z.T @ (y - mu) - prec * b)
    eta = xb + Z @ b
    ll = y @ eta - np.logaddexp(0, eta).sum() - 0.5 * prec @ b**2
    ll += 0.5 * np.log(prec).sum() - 0.5 * np.linalg.slogdet(H)[1]
    assert r.log_likelihood == pytest.approx(ll, abs=1e-9)


@pytest.mark.parametrize(
    "kw", [dict(group=["g", "r"], crossed=True), dict(group=["g", "c"])]
)
def test_gaussian_laplace_is_exact(d: pd.DataFrame, kw: Dict[str, Any]) -> None:
    """With a normal response the approximation is the likelihood itself."""
    a = sp.meglm(d, "q", ["x"], **kw)
    b = sp.mixed(d, "q", ["x"], method="ml", **kw)
    assert a.log_likelihood == pytest.approx(b.log_likelihood, abs=1e-8)
    np.testing.assert_allclose(a.params, b.params, rtol=1e-6)
    for k, v in a.variance_components.items():
        assert v == pytest.approx(b.variance_components[k], rel=1e-5)


def test_results_do_not_depend_on_row_order_or_labels(d: pd.DataFrame) -> None:
    a = sp.melogit(d, "y", ["x"], ["g", "c"], nAGQ=5)
    e = d.sample(frac=1.0, random_state=3)
    e["g"] = "g" + e["g"].astype(str)
    b = sp.melogit(e, "y", ["x"], ["g", "gc"], nAGQ=5)
    assert a.log_likelihood == pytest.approx(b.log_likelihood, abs=1e-9)
    np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-6)
    key = ("c", (3, 1))
    other = ("gc", ("g3", 31))
    np.testing.assert_allclose(a.blups[key], b.blups[other], atol=1e-7)


def test_cluster_on_the_group_is_robust(d: pd.DataFrame) -> None:
    for fit, y in ((sp.mepoisson, "n"), (sp.meologit, "o")):
        a = fit(d, y, ["x"], "g", vce="robust")
        b = fit(d, y, ["x"], "g", cluster="g")
        np.testing.assert_allclose(a.std_errors, b.std_errors, rtol=1e-12)
        assert a._n_clusters == b._n_clusters == d["g"].nunique()
        assert "robust" in a.summary()


def test_random_slope_without_intercept(d: pd.DataFrame) -> None:
    """The likelihood is a product of one-dimensional integrals."""
    r = sp.mepoisson(d, "n", ["x"], "g", x_random=["x"], noconstant=True, nAGQ=15)
    assert list(r.variance_components) == ["var(x|g)"]
    sd = np.sqrt(r.variance_components["var(x|g)"])
    total = 0.0
    for _, a in d.groupby("g"):
        x, n = a["x"].to_numpy(), a["n"].to_numpy()

        def f(u: float) -> float:
            eta = r.params["_cons"] + (r.params["x"] + sd * u) * x
            ll = n @ eta - np.exp(eta).sum() - special.gammaln(n + 1).sum()
            return float(np.exp(ll) * stats.norm.pdf(u))

        total += np.log(integrate.quad(f, -8, 8, epsabs=0, epsrel=1e-10)[0])
    assert r.log_likelihood == pytest.approx(total, abs=1e-7)


# ---------------------------------------------------------------------------
# ordered models with scale and threshold covariates
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def hetero(d: pd.DataFrame) -> Any:
    return sp.meoprobit(
        d,
        "o",
        ["x"],
        "g",
        scale_covariates=["z"],
        threshold_covariates=["r"],
        nAGQ=25,
    )


def test_hetero_ordered_probit_likelihood(d: pd.DataFrame, hetero: Any) -> None:
    """The reported parameters put into ``P(y <= k) = Phi((kappa_k + g_k r -
    x b - u) / exp(d z))`` and integrated numerically."""
    r = hetero
    sd = np.sqrt(r.variance_components["var(_cons|g)"])
    total = 0.0
    for _, a in d.groupby("g"):
        cut = r.thresholds.to_numpy() + np.outer(a["r"], r.threshold_effects["r"])
        cut = np.column_stack([np.full(len(a), -np.inf), cut, np.full(len(a), np.inf)])
        xb = r.params["x"] * a["x"].to_numpy()
        s = np.exp(r.scale_effects["z"] * a["z"].to_numpy())
        at, o = np.arange(len(a)), a["o"].to_numpy()

        def f(u: float) -> float:
            hi = stats.norm.cdf((cut[at, o + 1] - xb - sd * u) / s)
            lo = stats.norm.cdf((cut[at, o] - xb - sd * u) / s)
            return float(np.prod(hi - lo) * stats.norm.pdf(u))

        total += np.log(integrate.quad(f, -8, 8, epsabs=0, epsrel=1e-10)[0])
    assert r.log_likelihood == pytest.approx(total, abs=1e-7)


def test_hetero_ordered_probit_is_a_maximum(d: pd.DataFrame, hetero: Any) -> None:
    """The plain model is nested in it, and is recovered at zero effects."""
    plain = sp.meoprobit(d, "o", ["x"], "g", nAGQ=25)
    assert hetero.n_params == plain.n_params + 3
    assert hetero.log_likelihood > plain.log_likelihood
    # one level through the general code = the one-level code
    same = sp.meoprobit(d, "o", ["x"], "g", cov_type={"g": "unstructured"}, nAGQ=25)
    assert same.log_likelihood == pytest.approx(plain.log_likelihood, abs=1e-9)
    np.testing.assert_allclose(same.thresholds, plain.thresholds, rtol=1e-6)
    np.testing.assert_allclose(same.thresholds_se, plain.thresholds_se, rtol=1e-5)


def test_category_probabilities(d: pd.DataFrame, hetero: Any) -> None:
    p = hetero.predict(d.head(5), include_random=False)
    assert list(p.columns) == [0, 1, 2]
    np.testing.assert_allclose(p.sum(axis=1), 1.0, rtol=1e-12)
    row = d.iloc[2]
    cut = hetero.thresholds.iloc[0] + hetero.threshold_effects["r"].iloc[0] * row["r"]
    z = (cut - hetero.params["x"] * row["x"]) / np.exp(
        hetero.scale_effects["z"] * row["z"]
    )
    assert p.iloc[2, 0] == pytest.approx(stats.norm.cdf(z), rel=1e-12)
    with pytest.raises(MethodIncompatibility, match="category probabilities"):
        hetero.predict(d, se=True)


# ---------------------------------------------------------------------------
# refusals
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kw, match",
    [
        (dict(group=["g", "r"], crossed=True, nAGQ=3), "Laplace"),
        (dict(group=["g", "r"], crossed=True, vce="robust"), "none"),
        (dict(group="g", crossed=True), "two or more"),
        (dict(group="g", cluster="r"), "not nested"),
        (dict(group=["g", "c"], nAGQ=200), "nodes"),
        (dict(group="g", noconstant=True), "no random effect"),
        (dict(group="g", vce="hc1"), "vce must be"),
        (dict(group="g", vce="cluster"), "cluster="),
    ],
)
def test_refusals(d: pd.DataFrame, kw: Dict[str, Any], match: str) -> None:
    for fit, y in ((sp.melogit, "y"), (sp.meologit, "o")):
        with pytest.raises(MethodIncompatibility, match=match) as err:
            fit(d, y, ["x"], **kw)
        assert err.value.recovery_hint


@pytest.mark.parametrize(
    "kw, match",
    [
        (dict(threshold_covariates=["x"]), "not separately identified"),
        (dict(scale_covariates=["one"]), "constant"),
        (dict(scale_covariates=["z"], curvature="expected"), "curvature"),
    ],
)
def test_ordered_model_refusals(
    d: pd.DataFrame, kw: Dict[str, Any], match: str
) -> None:
    with pytest.raises(MethodIncompatibility, match=match):
        sp.meologit(d.assign(one=1.0), "o", ["x"], "g", **kw)


def test_lrtest_refuses_pseudolikelihoods(d: pd.DataFrame) -> None:
    a = sp.melogit(d, "y", ["x"], "g", vce="robust")
    b = sp.melogit(d, "y", ["x", "z"], "g", vce="robust")
    with pytest.raises(MethodIncompatibility, match="pseudolikelihood"):
        sp.lrtest(a, b)
