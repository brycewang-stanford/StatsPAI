"""Bayesian choice, mixture and scale-usage models against exact answers:
quadrature over a grid, enumeration of all partitions, closed forms.

Bounds on a difference of posterior means are written as multiples of the
Monte Carlo standard error of the run (the ``mcse`` column), computed with the
fixed seed of the test."""

import math

import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

import statspai as sp
from statspai.exceptions import (
    AssumptionWarning,
    DataInsufficient,
    MethodIncompatibility,
)
from statspai.mcmc._core import rtruncnorm
from statspai.mcmc._mnp_long import _ghk
from statspai.mcmc._mvn_core import NormalMixture
from statspai.mcmc._scale_core import (
    ScalePrior,
    ScaleSampler,
    curvature_range,
    cutpoints,
)
from statspai.mcmc.nonhomothetic import NonhomotheticModel, attainable_utility

pytestmark = pytest.mark.filterwarnings(
    "ignore::statspai.exceptions.AssumptionWarning",
    "ignore::statspai.exceptions.ConvergenceWarning",
)


def summary(draws):
    s = sp.mcmc_summary(draws)
    return s.assign(mcse=s["sd"] / np.sqrt(s["ess"]))


def long_choices(n, J, beta, seed, per=1, sd=0.0):
    """n decision makers, ``per`` cases each, J alternatives, price and size."""
    rng = np.random.default_rng(seed)
    m = n * per
    d = pd.DataFrame(
        {
            "person": np.repeat(np.arange(n), per * J),
            "case": np.repeat(np.arange(m), J),
            "alt": np.tile(list("abcd")[:J], m),
            "price": rng.normal(size=m * J),
            "size": rng.normal(size=m * J),
            "income": np.repeat(rng.normal(size=m), J),
        }
    )
    b = beta[0] + sd * rng.standard_normal(n)
    u = b[d["person"]] * d["price"] + beta[1] * d["size"] + rng.gumbel(size=m * J)
    d["pick"] = (u == u.groupby(d["case"]).transform("max")).astype(int)
    return d


# ------------------------------------------------------- conditional logit


@pytest.fixture(scope="module")
def choices():
    return long_choices(150, 3, (-1.0, 0.5), 3)


def test_clogit_posterior_equals_quadrature(choices):
    fit = sp.bayes_clogit(
        choices,
        "pick",
        "price",
        chid="case",
        alt="alt",
        constants=False,
        prior_mean=0.5,
        prior_var=0.04,
        draws=8000,
        seed=1,
    )
    b = np.linspace(-1.6, 0.4, 2001)
    X = choices["price"].to_numpy().reshape(-1, 3)
    own = X[choices["pick"].to_numpy().reshape(-1, 3) == 1]
    ll = (b[:, None] * own - special.logsumexp(b[:, None, None] * X, axis=2)).sum(1)
    lp = ll + stats.norm.logpdf(b, 0.5, 0.2)
    w = np.exp(lp - lp.max())
    mean = (b * w).sum() / w.sum()
    sd = math.sqrt(((b - mean) ** 2 * w).sum() / w.sum())
    row = fit.table.loc["price"]
    assert abs(row["mean"] - mean) < 4 * row["mcse"]
    assert row["sd"] == pytest.approx(sd, rel=0.06)
    # marginal likelihood: Chib-Jeliazkov against the same grid
    exact = lp.max() + math.log(w.sum() * (b[1] - b[0]))
    assert fit.log_marginal_likelihood() == pytest.approx(exact, abs=0.05)


def test_clogit_mode_is_maximum_likelihood_under_a_flat_prior(choices):
    kw = dict(chid="case", alt="alt", case_vars="income")
    fit = sp.bayes_clogit(
        choices, "pick", ["price", "size"], prior_var=1e10, draws=200, seed=1, **kw
    )
    ml = sp.clogit(
        data=choices,
        y="pick",
        x=["price", "size"],
        group="case",
        alt="alt",
        case_vars=["income"],
    )
    mode, cov = fit._model.mode()
    np.testing.assert_allclose(np.sort(mode), np.sort(ml.params), atol=1e-6)
    np.testing.assert_allclose(
        np.sort(np.sqrt(np.diag(cov))), np.sort(ml.std_errors), rtol=1e-5
    )


def test_clogit_probabilities_by_hand(choices):
    fit = sp.bayes_clogit(
        choices, "pick", ["price"], chid="case", alt="alt", draws=300, seed=1
    )
    d = fit.draws
    X = choices["price"].to_numpy().reshape(-1, 3)
    eta = d["price"].to_numpy()[:, None, None] * X
    eta[:, :, 1] += d["b:Intercept"].to_numpy()[:, None]
    eta[:, :, 2] += d["c:Intercept"].to_numpy()[:, None]
    p = special.softmax(eta, axis=2)
    np.testing.assert_allclose(fit.predict(), p.mean(0).ravel(), rtol=1e-10)
    hit = choices["pick"].to_numpy().reshape(-1, 3) == 1
    np.testing.assert_allclose(fit.log_lik(), np.log(p[:, hit]), rtol=1e-9)
    # a set without alternative b: the rest share its probability
    two = choices[choices["alt"] != "b"]
    q = fit.predict(two, what="draws")
    want = p[:, :, [0, 2]] / p[:, :, [0, 2]].sum(axis=2, keepdims=True)
    np.testing.assert_allclose(q, want.reshape(len(d), -1), rtol=1e-10)


def test_clogit_refuses_what_it_cannot_identify(choices):
    kw = dict(chid="case", alt="alt", draws=50, seed=1)
    with pytest.raises(MethodIncompatibility):
        sp.bayes_clogit(choices, "pick", ["price", "income"], **kw)
    with pytest.raises(DataInsufficient):
        sp.bayes_clogit(choices.assign(pick=0), "pick", ["price"], **kw)
    with pytest.raises(MethodIncompatibility, match="chid"):
        sp.bayes_clogit(choices, "pick", ["price"], alt="alt")


# ------------------------------------------------------ multinomial probit


def test_ghk_equals_the_orthant_probability():
    S = np.array([[1.0, 0.4], [0.4, 1.5]])
    eta = np.array([[0.3, 0.0, -0.4], [1.2, 0.0, 0.5]])  # base in the middle
    u = np.random.default_rng(0).random((40000, 2, 1))
    p = _ghk(eta, S, [0, 2], 1, u)
    # base chosen: both differences below zero
    want = [
        stats.multivariate_normal.cdf(-e[[0, 2]], mean=np.zeros(2), cov=S) for e in eta
    ]
    np.testing.assert_allclose(p[:, 1], want, atol=2e-3)
    M = np.array([[-1.0, 0.0], [-1.0, 1.0]])  # first chosen: -w1 < 0, w3 - w1 < 0
    want = [
        stats.multivariate_normal.cdf(
            [e[0], e[0] - e[2]], mean=np.zeros(2), cov=M @ S @ M.T
        )
        for e in eta
    ]
    np.testing.assert_allclose(p[:, 0], want, atol=2e-3)


def test_probit_long_form_with_case_variables_is_the_wide_model(choices):
    """With case variables only both layouts describe the same model."""
    n = choices["case"].nunique()
    rng = np.random.default_rng(5)
    inc = rng.normal(size=n)
    U = np.column_stack([np.zeros(n), 0.2 + 0.9 * inc, -0.3 * inc])
    pick = (U + rng.normal(size=(n, 3)) / math.sqrt(2)).argmax(axis=1)
    wide = pd.DataFrame({"y": pick, "income": inc})
    long = pd.DataFrame(
        {
            "case": np.repeat(np.arange(n), 3),
            "alt": np.tile(np.arange(3), n),
            "income": np.repeat(inc, 3),
        }
    )
    long["y"] = (long["alt"] == np.repeat(pick, 3)).astype(int)
    kw = dict(draws=4500, burnin=1000, seed=1, sigma_prior=(6, 6 * np.eye(2)))
    a = sp.bayes_mnprobit("y ~ income", wide, **kw)
    b = sp.bayes_mnprobit(
        "y ~ 1", long, chid="case", alt="alt", case_vars=["income"], base=0, **kw
    )
    slope_a = a.draws[[c for c in a.draws if "income" in c]]
    slope_b = b.draws[[c for c in b.draws if "income" in c]]
    ta, tb = (
        f.table.loc[s.columns, ["mean", "mcse"]].to_numpy()
        for f, s in ((a, slope_a), (b, slope_b))
    )
    z = (ta[:, 0] - tb[:, 0]) / np.hypot(ta[:, 1], tb[:, 1])
    assert np.abs(z).max() < 4


def test_probit_wide_form_refuses_long_arguments(choices):
    with pytest.raises(MethodIncompatibility):
        sp.bayes_mnprobit("pick ~ price", choices, case_vars=["income"], draws=50)


# ------------------------------------------- mixtures of multivariate normals


def _partitions(n):
    def rec(i, lab, m):
        if i == n:
            yield tuple(lab)
            return
        for k in range(m + 1):
            yield from rec(i + 1, lab + [k], max(m, k + 1))

    yield from rec(0, [], 0)


def _log_marginal(x, m0, a, nu, V):
    """Normal-inverse-Wishart marginal likelihood of one cluster."""
    n, p = x.shape
    xb = x.mean(axis=0)
    S = V + (x - xb).T @ (x - xb) + a * n / (a + n) * np.outer(xb - m0, xb - m0)
    out = -0.5 * n * p * math.log(math.pi) + 0.5 * p * math.log(a / (a + n))
    out += special.multigammaln(0.5 * (nu + n), p) - special.multigammaln(0.5 * nu, p)
    out += 0.5 * nu * np.linalg.slogdet(V)[1]
    return out - 0.5 * (nu + n) * np.linalg.slogdet(S)[1]


@pytest.mark.parametrize("dp", [True, False])
def test_mixture_visits_partitions_with_their_exact_probability(dp):
    rng = np.random.default_rng(0)
    n, p, cap = 6, 2, 7 if dp else 3
    alpha = 0.8 if dp else 0.7
    x = rng.normal(size=(n, p)) * [1, 2] + np.where(np.arange(n) < 3, 1.5, -1)[:, None]
    m0, a, nu = np.array([0.2, -0.1]), 0.3, 4.0
    V = np.array([[1.0, 0.3], [0.3, 2.0]])
    lp = {}
    for z in _partitions(n):
        c = np.bincount(z)
        if len(c) > cap:
            continue
        val = sum(
            _log_marginal(x[np.array(z) == k], m0, a, nu, V) for k in range(len(c))
        )
        if dp:
            val += len(c) * math.log(alpha) + special.gammaln(c).sum()
        else:
            val += (special.gammaln(alpha + c) - special.gammaln(alpha)).sum()
            val += math.lgamma(cap + 1) - math.lgamma(cap - len(c) + 1)
        lp[z] = val
    v = np.array(list(lp.values()))
    exact = special.softmax(v)
    mix = NormalMixture(p, cap, dp, alpha, m0, a, nu, V)
    mix.start(x, 3)
    R, count = 15000, dict.fromkeys(lp, 0)
    for _ in range(R):
        mix.sweep(rng, x)
        first = {}
        count[tuple(first.setdefault(s, len(first)) for s in mix.z)] += 1
    freq = np.array([count[z] for z in lp]) / R
    # expected total variation distance of R independent draws
    noise = 0.5 * np.sqrt(2 / np.pi * exact * (1 - exact) / R).sum()
    assert 0.5 * np.abs(freq - exact).sum() < 1.6 * noise


@pytest.fixture(scope="module")
def two_groups():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(80, 2)) + np.repeat([[-3, 0], [3, 50]], 40, axis=0)
    return pd.DataFrame(x * [1, 10], columns=["a", "b"])


def test_one_component_is_the_conjugate_normal_model(two_groups):
    x = two_groups.to_numpy()
    n, nu, a = len(x), 6.0, 0.5
    V, m0 = np.diag([4.0, 300.0]), np.array([1.0, 5.0])
    fit = sp.bayes_mvn_mixture(
        two_groups,
        components=1,
        prior_mean=m0,
        mean_precision=a,
        scale_prior=(nu, V),
        draws=4000,
        burnin=0,
        seed=1,
    )
    xb = x.mean(axis=0)
    S = V + (x - xb).T @ (x - xb) + a * n / (a + n) * np.outer(xb - m0, xb - m0)
    cov = S / (nu + n - 3)
    t = fit.table["mean"]
    e = fit.table["mcse"]
    want = {"mean(a)": (n * xb + a * m0)[0] / (n + a), "var(b)": cov[1, 1]}
    want.update({"mean(b)": (n * xb + a * m0)[1] / (n + a), "cov(a,b)": cov[0, 1]})
    for name, value in want.items():
        assert abs(t[name] - value) < 4 * e[name], name


def test_mixture_density_is_a_density(two_groups):
    fit = sp.bayes_mvn_mixture(two_groups, components="dp", draws=400, seed=1)
    grid = np.linspace(-12, 12, 1201)
    f = fit.density(pd.DataFrame({"a": grid}))["density"].to_numpy()
    assert (f.sum() * 0.02) == pytest.approx(1.0, abs=5e-3)
    # joint integrated over b equals the marginal of a
    b = np.linspace(-200, 700, 3001)
    joint = fit.density(pd.DataFrame({"a": np.full(len(b), 3.0), "b": b}))["density"]
    at3 = fit.density(pd.DataFrame({"a": [3.0]}))["density"].iloc[0]
    assert joint.sum() * 0.3 == pytest.approx(at3, rel=5e-3)
    cluster = np.asarray(fit.model_info["cluster"])
    assert len(set(cluster[:40])) == 1 and len(set(cluster[40:])) == 1
    assert cluster[0] != cluster[-1]


def test_mixture_does_not_depend_on_the_units(two_groups):
    kw = dict(components="dp", learn_base=True, draws=200, burnin=50, seed=1)
    one = sp.bayes_mvn_mixture(two_groups, **kw).draws
    two = sp.bayes_mvn_mixture(two_groups * [1024.0, 1.0], **kw).draws
    np.testing.assert_allclose(two["mean(a)"], 1024 * one["mean(a)"], rtol=1e-6)
    np.testing.assert_array_equal(two["n_clusters"], one["n_clusters"])


@pytest.mark.parametrize("components", [3, "dp"])
def test_mixture_continues_exactly(two_groups, components):
    kw = dict(components=components, burnin=50, seed=4)
    rest = {key: v for key, v in kw.items() if key not in ("burnin", "seed")}
    whole = sp.bayes_mvn_mixture(two_groups, draws=120, **kw).draws
    part = sp.bayes_mvn_mixture(two_groups, draws=50, **kw)
    more = sp.bayes_mvn_mixture(two_groups, draws=70, continue_from=part, **rest)
    np.testing.assert_allclose(more.draws, whole, rtol=1e-8)


# ------------------------------------------------- hierarchical Bayes logit


def _hierarchical_truth(d, dist, a, nu, V, n_units):
    """Posterior by quadrature with one random coefficient, one component:
    b_i ~ N(mu, s2), mu | s2 ~ N(0, s2 / a), s2 ~ IG(nu / 2, V / 2)."""
    b = np.linspace(-9, 7, 401)
    c = np.exp(b) if dist == "lognormal" else b
    X = d["price"].to_numpy().reshape(-1, 3)
    own = X[d["pick"].to_numpy().reshape(-1, 3) == 1]
    ll = c[:, None] * own - special.logsumexp(c[:, None, None] * X, axis=2)
    ll = ll.reshape(len(b), n_units, -1).sum(axis=2)  # grid x units
    mu, ls = np.linspace(-5, 4, 73), np.linspace(-2.2, 2.2, 45)  # ls = ln s
    M, S = np.meshgrid(mu, np.exp(ls), indexing="ij")
    L = np.exp(ll - ll.max(axis=0))
    f = stats.norm.pdf(b[:, None, None], M, S)  # grid x mu x s
    unit = np.einsum("gi,gms->ims", L, f) * (b[1] - b[0])
    lp = np.log(unit).sum(axis=0)
    lp += stats.norm.logpdf(M, 0, S / math.sqrt(a))
    lp += stats.invgamma.logpdf(S**2, nu / 2, scale=V / 2) + 2 * np.log(S)
    w = np.exp(lp - lp.max())
    w /= w.sum()
    top = np.einsum("gi,gms,g->ims", L, f, c) * (b[1] - b[0])
    return (M * w).sum(), (S * w).sum(), ((top / unit) * w).sum(axis=(1, 2))


@pytest.mark.parametrize("dist", ["normal", "lognormal"])
def test_hierarchical_logit_equals_quadrature(dist):
    d = long_choices(8, 3, (-0.8 if dist == "normal" else 0.9, 0.0), 2, per=6, sd=0.6)
    fit = sp.bayes_mixlogit(
        d,
        "pick",
        "case",
        x_random=["price"],
        random_dist={"price": dist},
        alt="alt",
        panel_id="person",
        mean_precision=0.2,
        scale_prior=(5.0, 2.0),
        draws=6000,
        burnin=1500,
        seed=1,
    )
    mu, sd, units = _hierarchical_truth(d, dist, 0.2, 5.0, 2.0, 8)
    tab = fit.table
    mean_name = [c for c in tab.index if c.startswith("mean_")][0]
    sd_name = [c for c in tab.index if c.startswith("sd_")][0]
    assert abs(tab.loc[mean_name, "mean"] - mu) < 4 * tab.loc[mean_name, "mcse"]
    assert abs(tab.loc[sd_name, "mean"] - sd) < 4 * tab.loc[sd_name, "mcse"]
    draws = fit.unit_coefficients(what="draws")[:, :, 0]
    s = summary(pd.DataFrame(draws))
    z = (s["mean"].to_numpy() - units) / s["mcse"].to_numpy()
    assert np.abs(z).max() < 4.5


@pytest.fixture(scope="module")
def panel():
    return long_choices(40, 3, (-1.0, 0.5), 7, per=8, sd=0.7)


@pytest.fixture(scope="module")
def hb(panel):
    return sp.bayes_mixlogit(
        panel,
        "pick",
        "case",
        x_fixed=["size"],
        x_random=["price"],
        alt="alt",
        panel_id="person",
        unit_regressors=None,
        draws=600,
        burnin=800,
        seed=1,
    )


def test_hierarchical_logit_predicts_by_hand(panel, hb):
    b = hb.unit_coefficients(what="draws")[:, panel["person"].iloc[::24], 0]
    b = b[:, np.repeat(np.arange(40), 8)]
    X = panel["price"].to_numpy().reshape(-1, 3)
    W = panel["size"].to_numpy().reshape(-1, 3)
    eta = b[:, :, None] * X + hb.draws["size"].to_numpy()[:, None, None] * W
    p = special.softmax(eta, axis=2)
    np.testing.assert_allclose(hb.predict(), p.mean(0).ravel(), rtol=1e-9)
    # population shares of one product line: integrate over b per draw
    one = panel.iloc[:3].assign(person=999, case=999)
    share = hb.predict(one, population=True)
    mu = hb.draws["mean_price"].to_numpy()
    sd = hb.draws["sd_price"].to_numpy()
    z, w = np.polynomial.hermite_e.hermegauss(31)
    bg = mu[:, None] + sd[:, None] * z
    e = bg[:, :, None] * X[0] + hb.draws["size"].to_numpy()[:, None, None] * W[0]
    want = np.einsum("sgj,g->j", special.softmax(e, axis=2), w / w.sum()) / len(mu)
    # 600 draws x 100 simulated persons: standard error below 0.002
    np.testing.assert_allclose(share, want, atol=0.008)
    assert share.sum() == pytest.approx(1.0)
    # a person who was not in the sample has the population's average
    many = pd.concat([one.assign(person=1000 + i, case=1000 + i) for i in range(200)])
    new = hb.predict(many).to_numpy().reshape(-1, 3).mean(axis=0)
    np.testing.assert_allclose(new, want, atol=0.015)


def test_hierarchical_logit_agrees_with_simulated_maximum_likelihood(panel, hb):
    ml = sp.mixlogit(
        panel,
        "pick",
        "case",
        x_fixed=["size"],
        x_random=["price"],
        panel_id="person",
        alt="alt",
        n_draws=200,
    )
    size = [c for c in ml.params.index if "size" in c][0]
    # the prior is worth little against 320 choices: within one posterior sd
    assert abs(hb.params["size"] - ml.params[size]) < hb.table.loc["size", "sd"]


@pytest.mark.parametrize("components", [1, "dp"])
def test_hierarchical_logit_continues_exactly(panel, components):
    d = panel[panel["person"] < 12]
    kw = dict(
        x_random=["price", "size"],
        alt="alt",
        panel_id="person",
        components=components,
        burnin=60,
        seed=3,
    )
    rest = {key: v for key, v in kw.items() if key not in ("burnin", "seed")}
    whole = sp.bayes_mixlogit(d, "pick", "case", draws=100, **kw)
    part = sp.bayes_mixlogit(d, "pick", "case", draws=40, **kw)
    rest["id"] = rest.pop("panel_id")  # the house name of the same argument
    more = sp.bayes_mixlogit(d, "pick", "case", draws=60, continue_from=part, **rest)
    np.testing.assert_allclose(more.draws, whole.draws, rtol=1e-8)


def test_hierarchical_logit_refuses_reused_case_numbers(panel):
    d = panel.assign(case=panel["case"] % 8)
    with pytest.raises(MethodIncompatibility, match="unique over the panel"):
        sp.bayes_mixlogit(
            d, "pick", "case", x_random=["price"], alt="alt", panel_id="person"
        )
    with pytest.raises(MethodIncompatibility):
        sp.bayes_mixlogit(
            panel, "pick", "case", x_random=["price"], alt="alt", learn_base=True
        )


# ------------------------------------------------------ IV with DP errors


@pytest.fixture(scope="module")
def skewed_iv():
    rng = np.random.default_rng(1)
    n = 300
    z, v, e = rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)
    u1 = np.exp(0.9 * v) - math.exp(0.405)
    u2 = np.exp(0.9 * (0.7 * v + 0.7 * e)) - math.exp(0.405)
    d = z + u1
    return pd.DataFrame({"y": 1 + d + u2, "d": d, "z": z})


def test_iv_with_dp_errors_is_sharper_under_skewed_errors(skewed_iv):
    kw = dict(draws=1500, burnin=500, seed=1)
    normal = sp.bayes_ivreg("y ~ (d ~ z)", skewed_iv, **kw).table.loc["d"]
    dp = sp.bayes_ivreg("y ~ (d ~ z)", skewed_iv, errors="dp", **kw).table.loc["d"]
    assert dp["sd"] < 0.75 * normal["sd"]
    assert dp["lower"] < 1.0 < dp["upper"]


def test_iv_with_dp_errors_continues_exactly_and_checks_input(skewed_iv):
    d = skewed_iv.iloc[:80]
    kw = dict(errors="dp", burnin=30, seed=2)
    rest = {key: v for key, v in kw.items() if key not in ("burnin", "seed")}
    whole = sp.bayes_ivreg("y ~ (d ~ z)", d, draws=80, **kw)
    part = sp.bayes_ivreg("y ~ (d ~ z)", d, draws=30, **kw)
    more = sp.bayes_ivreg("y ~ (d ~ z)", d, draws=50, continue_from=part, **rest)
    np.testing.assert_allclose(more.draws, whole.draws, rtol=1e-8)
    with pytest.raises(MethodIncompatibility):
        sp.bayes_ivreg("y ~ (d ~ z)", d, errors="t")


# ------------------------------------------------------------- scale usage


@pytest.mark.parametrize("k", [5, 7, 10])
def test_cut_points_keep_sum_and_sum_of_squares(k):
    d = np.arange(1, k) + 0.5
    for e in (-0.02, 0.0, 0.03):
        c = cutpoints(k, e)[1:-1]
        assert c.sum() == pytest.approx(d.sum())
        assert (c**2).sum() == pytest.approx((d**2).sum())
        assert (np.diff(c) > 0).all()
        np.testing.assert_allclose(np.diff(c, 2), 2 * e, atol=1e-10)


def test_curvature_step_leaves_its_conditional_invariant():
    """``e`` given everything but the latent ratings, with independent items:
    the likelihood is a product of normal interval probabilities."""
    rng = np.random.default_rng(0)
    n, p, k = 60, 3, 6
    tau, ls = rng.normal(0, 0.7, n), rng.normal(0.1, 0.3, n)
    mu, var = np.array([2.5, 3.0, 4.0]), np.array([1.0, 2.0, 1.5])
    sd = np.exp(ls)[:, None] * np.sqrt(var)
    mean = mu + tau[:, None]
    x = np.searchsorted(cutpoints(k, 0.05)[1:-1], mean + sd * rng.normal(size=(n, p)))
    x = x + 1
    span = curvature_range(k, 0.1)
    s = ScaleSampler(
        x, k, ScalePrior(mu, np.eye(p), 6.0, np.eye(p), 20.0, np.eye(2), span)
    )
    s.start()
    s.mu, s.tau, s.ls, s.Sigma = mu, tau, ls, np.diag(var)
    s.steps["e"] = 0.03
    Q = np.diag(1 / var)
    draws = np.empty(8000)
    for r in range(len(draws)):
        s.y = rtruncnorm(rng, mean, sd, s.cut[x - 1], s.cut[x])
        s._curvature(rng, Q, None)
        draws[r] = s.e
    grid = np.linspace(span[0], span[1], 401)[1:-1]
    lp = np.empty(len(grid))
    for g, e in enumerate(grid):
        c = cutpoints(k, e)
        pr = special.ndtr((c[x] - mean) / sd) - special.ndtr((c[x - 1] - mean) / sd)
        lp[g] = np.log(pr).sum()
    w = special.softmax(lp)
    m = (w * grid).sum()
    sd_e = math.sqrt((w * (grid - m) ** 2).sum())
    row = summary(pd.DataFrame({"e": draws})).loc["e"]
    assert abs(row["mean"] - m) < 4 * row["mcse"]
    assert row["sd"] == pytest.approx(sd_e, rel=0.06)


@pytest.fixture(scope="module")
def ratings():
    rng = np.random.default_rng(4)
    n, p = 200, 8
    tau, sig = rng.normal(0, 1.0, n), np.exp(rng.normal(0.0, 0.35, n))
    mu = np.linspace(3.0, 5.0, p)
    y = mu + tau[:, None] + sig[:, None] * rng.normal(size=(n, p))
    d = pd.DataFrame(np.clip(np.round(y), 1, 7).astype(int))
    d.columns = [f"q{j}" for j in range(p)]
    return d, tau, sig


def test_scale_usage_recovers_location_and_spread(ratings):
    d, tau, sig = ratings
    fit = sp.bayes_scale_usage(d, k=7, draws=600, burnin=600, seed=1)
    r = fit.respondents
    assert np.corrcoef(r["tau"], tau)[0, 1] > 0.9
    assert np.corrcoef(r["sigma"], sig)[0, 1] > 0.6
    shares = fit.rating_shares()
    seen = shares["observed"].groupby(level="item").sum()
    np.testing.assert_allclose(seen, 1.0)
    # an observed share has a standard error of up to 0.035 (200 respondents),
    # and the largest of 56 differences is looked at
    assert (shares["predicted"] - shares["observed"]).abs().max() < 0.11


def test_scale_usage_tells_when_the_prior_decides(ratings):
    with pytest.warns(AssumptionWarning, match=r"of var\(ln_sigma\)"):
        fit = sp.bayes_scale_usage(ratings[0].iloc[:20], k=7, draws=150, seed=1)
    # posterior scale of an inverse Wishart: prior scale 8.5 plus the squares
    share = fit.model_info["prior_share"]["var(ln_sigma)"]
    assert share == pytest.approx(8.5 / 37 / fit.params["var(ln_sigma)"])


def test_scale_usage_continues_exactly_and_checks_ratings(ratings):
    d = ratings[0].iloc[:50]
    kw = dict(k=7, burnin=40, seed=5)
    rest = {key: v for key, v in kw.items() if key not in ("burnin", "seed")}
    whole = sp.bayes_scale_usage(d, draws=60, **kw)
    part = sp.bayes_scale_usage(d, draws=20, **kw)
    more = sp.bayes_scale_usage(d, draws=40, continue_from=part, **rest)
    np.testing.assert_allclose(more.draws, whole.draws, rtol=1e-8)
    with pytest.raises(MethodIncompatibility):
        sp.bayes_scale_usage(d + 0.5, k=7)
    with pytest.raises(MethodIncompatibility):
        sp.bayes_scale_usage(d, k=3)


# ---------------------------------------------------- non-homothetic logit


@pytest.fixture(scope="module")
def trips():
    rng = np.random.default_rng(0)
    n = 250
    d = pd.DataFrame(
        {
            "trip": np.repeat(np.arange(n), 2),
            "brand": np.tile(["x", "y"], n),
            "inc": np.repeat(rng.normal(size=n), 2),
            "price": np.exp(rng.normal(0, 0.4, 2 * n)),
        }
    )
    alpha, kappa = np.tile([0.0, 0.4], n), np.tile([-1.0, 1.0], n)
    c = alpha + d["inc"] - np.log(d["price"])
    u = 2.0 * (c - special.wrightomega(c + kappa)) + rng.gumbel(size=2 * n)
    d["buy"] = (u == u.groupby(d["trip"]).transform("max")).astype(int)
    return d


def _nh_model(d):
    lp = np.log(d["price"].to_numpy().reshape(-1, 2))
    chosen = d["buy"].to_numpy().reshape(-1, 2).argmax(axis=1)
    E = d["inc"].to_numpy()[::2, None]
    return lp, chosen, E


def test_attainable_utility_solves_the_budget_equation():
    a, k = np.array([0.0, 0.5, -1.0]), np.array([-30.0, 0.0, 2.0])
    E, lp = np.array([0.3, 4.0]), np.random.default_rng(0).normal(size=(2, 3))
    c = a + E[:, None] - lp
    lnu = c - special.wrightomega(c + k)
    np.testing.assert_allclose(lnu + np.exp(k) * np.exp(lnu), c, atol=1e-12)
    got = attainable_utility(a, k, E, lp)
    assert any(np.allclose(g, lnu, atol=1e-10) for g in got)


def test_nonhomothetic_gradient_and_posterior(trips):
    fit = sp.bayes_nhlogit(
        trips,
        "buy",
        "price",
        "inc",
        chid="trip",
        alt="brand",
        kappa_prior=(0.0, 1.0),
        draws=2500,
        burnin=800,
        seed=1,
    )
    mdl = fit._nh["model"]
    assert isinstance(mdl, NonhomotheticModel)
    u = mdl.to_u(fit.draws.to_numpy())
    at = u.mean(axis=0)
    grad = mdl.density(at)[1]
    h = 1e-5
    num = [
        (mdl.log_kernel(at + h * e) - mdl.log_kernel(at - h * e)) / (2 * h)
        for e in np.eye(len(at))
    ]
    np.testing.assert_allclose(grad, num, rtol=1e-5, atol=1e-5)
    # importance sampling from a t distribution fitted to the draws
    rng = np.random.default_rng(3)
    q = stats.multivariate_t(at, 1.3 * np.cov(u.T), df=5, seed=rng)
    prop = q.rvs(10000)
    lw = np.array([mdl.log_kernel(v) for v in prop]) - q.logpdf(prop)
    w = special.softmax(lw)
    ess = 1 / (w**2).sum()
    assert ess > 500
    m = w @ prop
    se = np.sqrt(((w**2)[:, None] * (prop - m) ** 2).sum(axis=0))
    s = summary(pd.DataFrame(u))
    z = (s["mean"].to_numpy() - m) / np.hypot(se, s["mcse"].to_numpy())
    assert np.abs(z).max() < 4


def test_nonhomothetic_is_the_ordinary_logit_without_rotation(trips):
    """With exp(kappa) -> 0 utility is ln E - ln p + alpha: the conditional
    logit in the log price with coefficient -tau."""
    lp, chosen, E = _nh_model(trips)
    c = np.array([0.0, 0.4]) + E - lp
    tau = 1.7
    k = np.full(2, -40.0)
    v = tau * (c - special.wrightomega(c + k))
    logit = tau * (np.array([0.0, 0.4]) - lp)
    np.testing.assert_allclose(
        special.log_softmax(v, axis=1), special.log_softmax(logit, axis=1), atol=1e-10
    )
    fit = sp.bayes_nhlogit(
        trips, "buy", "price", "inc", chid="trip", alt="brand", draws=50, burnin=50
    )
    mdl = fit._nh["model"]
    theta = np.r_[0.4, k, 1.0, math.log(tau)]
    rows = np.arange(len(chosen))
    want = special.log_softmax(logit, axis=1)[rows, chosen].sum()
    assert mdl.log_lik(theta) == pytest.approx(want, abs=1e-8)


def test_hmc_leaves_a_narrow_tail():
    """A point of a 1.60 chain that repeated it 343 times: the step size of
    the bulk is too long there. From it, every trajectory used to be
    rejected; short steps have to get the chain back."""
    from pathlib import Path

    from statspai.mcmc._hmc import hmc_chain, hmc_state

    path = Path(__file__).parent / "reference_parity/_fixtures/bayescomp_brands.csv"
    fit = sp.bayes_nhlogit(
        pd.read_csv(path),
        "buy",
        "price",
        "income",
        chid="trip",
        alt="brand",
        prior_var=4.0,
        kappa_prior=(-0.5, 1.0),
        log_tau_prior=(0.5, 0.25),
        draws=1500,
        burnin=500,
        seed=2,
    )
    mdl = fit._nh["model"]
    u = mdl.to_u(fit.draws.to_numpy())
    tail = np.array([0.3985, 3.1757, -2.5549, -1.0223, 1.558, 0.448, np.log(2.98)])
    moved = []
    for seed in range(3):
        state = {**hmc_state(tail, np.cov(u.T)), "step": 0.6}
        out, _, _ = hmc_chain(np.random.default_rng(seed), mdl.density, state, 0, 300)
        moved.append(len(np.unique(out[:, 0])))
        # back among the draws of the fit in the second half
        assert out[150:, 1].mean() < u[:, 1].max()
    assert min(moved) > 40
