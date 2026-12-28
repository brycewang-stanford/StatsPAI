"""Options of the Bayesian samplers in limits whose answer is known.

* A prior that is sharp next to the data is the posterior: the draws have the
  prior's mean and standard deviation. A variance read as a standard deviation
  or as a precision, or a prior on the wrong coefficient, fails at once.
* A chain in two parts is the chain in one; ``thin=k`` keeps every k-th draw;
  the kept burn-in is reported and changes nothing.
* An option of another model is refused.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

import statspai as sp
from statspai.exceptions import MethodIncompatibility

pytestmark = pytest.mark.filterwarnings("ignore")

M, V = 0.7, 4e-4  # a prior with standard deviation 0.02


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    n = 60
    d = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n)})
    d["y"] = 0.2 * d["x"] + rng.normal(size=n)
    d["y2"] = -0.1 * d["x"] + rng.normal(size=n)
    d["b"] = (d["y"] > 0) * 1
    d["b2"] = (d["y2"] > 0) * 1
    d["c"] = rng.poisson(2, n)
    d["m"] = 5
    d["k"] = rng.binomial(5, 0.4, n)
    d["d"] = d["z"] + rng.normal(size=n)
    d["g"] = np.repeat(np.arange(12), 5)
    d["t"] = np.tile(np.arange(5), 12)
    d["o"] = rng.integers(0, 3, n)
    d["s"] = (rng.normal(size=n) + 0.3 * d["z"] > -0.5) * 1
    d["ys"] = np.where(d["s"] == 1, d["y"], np.nan)
    d["dur"] = rng.exponential(size=n) + 0.01
    d["ev"] = (rng.random(n) < 0.8) * 1
    d["stop"] = d.groupby("g")["dur"].cumsum()
    d["start"] = d["stop"] - d["dur"]
    return d


def _choices():
    rng = np.random.default_rng(1)
    n = 60
    long = pd.DataFrame({"g": np.repeat(np.arange(12), 5), "case": np.arange(n)})
    long = long.merge(pd.DataFrame({"alt": ["a", "b", "c"]}), how="cross")
    long["p"], long["q"] = rng.normal(size=len(long)), rng.normal(size=len(long))
    long["pick"] = (long.groupby("case")["p"].rank() == 1) * 1
    return long


def _methods():
    rng = np.random.default_rng(2)
    m = pd.DataFrame({"id": np.repeat(np.arange(20), 3)})
    m["a"], m["b"] = rng.normal(size=60), rng.normal(size=60)
    return m


# ---------------------------------------------------------------- priors


def _at_the_prior(fit, rows, mean=M, var=V):
    """Draws against the prior: 60 rows of unit-variance data carry an
    information of about 60 against 2500, so the posterior sits within
    2.5 percent of the prior's scale and a few percent of its mean."""
    t = fit.table.loc[rows]
    sd = np.sqrt(np.broadcast_to(var, len(rows)))
    np.testing.assert_allclose(t["sd"], sd, rtol=0.12)
    assert np.all(np.abs(t["mean"] - mean) < 2.0 * sd), t[["mean", "sd"]]


def _betel(data, **kw):
    def moments(p, frame):
        e = frame["y"] - p["a"] - p["b"] * frame["x"]
        return np.column_stack([e, e * frame["x"], e * frame["z"]])

    return sp.betel(moments, data, start={"a": 0.0, "b": 0.2}, **kw)


K = dict(draws=3000, burnin=1000, seed=1)
SHARP = dict(prior_mean=M, prior_var=V)
SHARP_CASES = {
    "sur": lambda d: (
        sp.bayes_sur(["y ~ x", "y2 ~ x + z"], d, **SHARP, **K),
        ["y:x", "y2:z"],
    ),
    "ivreg": lambda d: (
        sp.bayes_ivreg("y ~ x + (d ~ z)", d, first_stage_prior_var=V, **SHARP, **K),
        ["x", "d"],
    ),
    "mvn": lambda d: (
        sp.bayes_mvn("y ~ x", d, id="g", time="t", **SHARP, **K),
        ["x"],
    ),
    "recurrent": lambda d: (
        sp.bayes_recurrent("stop + ev ~ x", d, id="g", entry="start", **SHARP, **K),
        ["x"],
    ),
    "cox": lambda d: (sp.bayes_cox("dur + ev ~ x + z", d, **SHARP, **K), ["x", "z"]),
    "mixed": lambda d: (sp.bayes_mixed("y ~ x", d, group="g", **SHARP, **K), ["x"]),
    "mixed-t": lambda d: (
        sp.bayes_mixed("y ~ x", d, group="g", family="t", dof=9.0, **SHARP, **K),
        ["x"],
    ),
    "mixed-collapsed": lambda d: (
        sp.bayes_mixed("y ~ x", d, group="g", sampler="collapsed", **SHARP, **K),
        ["x"],
    ),
    "mixed-trials": lambda d: (
        sp.bayes_mixed("k ~ x", d, group="g", family="logit", trials="m", **SHARP, **K),
        ["x"],
    ),
    "mixed-slopes-only": lambda d: (
        sp.bayes_mixed(
            "y ~ x", d, group="g", random=["z"], random_intercept=False, **SHARP, **K
        ),
        ["x"],
    ),
}


@pytest.mark.parametrize("name", list(SHARP_CASES))
def test_a_sharp_prior_is_the_posterior(data, name):
    fit, rows = SHARP_CASES[name](data)
    _at_the_prior(fit, rows)


def test_sharp_priors_of_the_selection_model(data):
    fit = sp.bayes_heckman(
        "ys ~ x",
        data,
        select="s ~ x + z",
        prior_mean=M,
        prior_var=V,
        select_prior_mean=-0.3,
        select_prior_var=4 * V,
        rho_prior_var=1e-4,
        **K,
    )
    _at_the_prior(fit, ["x"])
    _at_the_prior(fit, ["select:x", "select:z"], mean=-0.3, var=4 * V)
    # rho has its prior through a transformation that is the identity at zero
    assert fit.table.loc["rho", "sd"] == pytest.approx(0.01, rel=0.15)


def test_sharp_priors_of_the_probit_systems(data):
    """An inverse Wishart prior with a million degrees of freedom holds the
    covariance of the errors at the identity, the scale of the reported
    coefficients, so a sharp prior mean is what is reported."""
    kw = dict(SHARP, sigma_prior=(1e6, 1e6 * np.eye(2)), **K)
    fit = sp.bayes_mvprobit(["b ~ x", "b2 ~ x"], data, **kw)
    _at_the_prior(fit, [r for r in fit.table.index if r.endswith(":x")])
    fit = sp.bayes_mnprobit("o ~ x", data, **kw)
    _at_the_prior(fit, [r for r in fit.table.index if r.endswith(":x")])


def test_sharp_priors_of_the_choice_models():
    choices = _choices()
    fit = sp.bayes_clogit(
        choices, "pick", x=["p", "q"], chid="case", alt="alt", **SHARP, **K
    )
    _at_the_prior(fit, ["p", "q"])
    fit = sp.bayes_mixlogit(
        choices,
        "pick",
        "case",
        x_fixed=["q"],
        x_random=["p"],
        panel_id="g",
        alt="alt",
        constants="fixed",
        base="b",
        fixed_prior=(M, V),
        **K,
    )
    # base="b": its constant is the one left out
    assert not [c for c in fit.table.index if c.endswith("b")], fit.table.index
    _at_the_prior(fit, [c for c in fit.table.index if c[0] in "qac"][:3])


def test_sharp_priors_of_the_method_comparison():
    fit = sp.bayes_method_comparison(
        _methods(), "a", "b", "id", prior_mean=(0.4, 0.9), prior_var=(V, 4 * V), **K
    )
    rows = list(fit.table.index[:2])
    _at_the_prior(fit, rows, mean=np.array([0.4, 0.9]), var=np.array([V, 4 * V]))


def test_prior_degrees_of_freedom_of_the_moment_model(data):
    # A student t prior with few degrees of freedom gives way to the data,
    # one with many holds: the pull shrinks as prior_df falls.
    kw = dict(prior_mean=[3.0, 3.0], prior_var=0.01, **K)
    pull = [float(_betel(data, prior_df=df, **kw).params["b"]) for df in (2.0, 200.0)]
    free = float(_betel(data, prior_var=100.0, **K).params["b"])
    assert abs(pull[0] - free) < abs(pull[1] - free)

    # Centred where the data are and seven times as sharp, the prior is the
    # posterior: a t with scale 0.015 has the sd 0.015 sqrt(df / (df - 2)).
    centre = _betel(data, prior_var=100.0, **K).params.to_numpy()
    kw = dict(prior_mean=centre, prior_var=0.015**2, burnin=2000, seed=1)
    for df in (4.0, 10.0):
        table = _betel(data, prior_df=df, draws=10000, **kw).table
        sd = 0.015 * np.sqrt(df / (df - 2))
        # the sd of a t with 4 degrees of freedom is estimated slowly
        np.testing.assert_allclose(table["sd"], sd, rtol=0.1)


def test_sharp_priors_of_the_means_of_the_random_coefficients():
    """``delta_prior`` holds a precision, ``prior_mean`` the mean of the
    component means, which ``mean_precision`` ties to it."""
    long = _choices()
    long["w"] = long["g"] % 4 - 1.5
    fit = sp.bayes_mixlogit(
        long,
        "pick",
        "case",
        x_random=["p"],
        panel_id="g",
        alt="alt",
        unit_regressors=["w"],
        prior_mean=M,
        mean_precision=1e6,
        delta_prior=(-0.3, 1 / V),
        **K,
    )
    _at_the_prior(fit, ["p:w"], mean=-0.3)
    # sd of the mean: that of the coefficients over a thousand
    assert fit.params["mean_p"] == pytest.approx(M, abs=0.01)


def test_priors_of_the_volatility_model_in_the_mean():
    rng = np.random.default_rng(4)
    x = rng.normal(size=150)
    y = 0.1 * x + 0.5 * rng.normal(size=150)
    frame = pd.DataFrame({"y": y, "x": x})
    kw = dict(draws=1500, burnin=500, seed=2)
    fit = sp.stochvol("y", frame, covariates=["x"], beta_prior=(M, 1e-6), **kw)
    assert fit.params["x"] == pytest.approx(M, abs=0.005)
    assert fit.table.loc["x", "sd"] == pytest.approx(1e-3, rel=0.15)
    fit = sp.stochvol("y", frame, in_mean=True, in_mean_prior=(M, 1e-6), **kw)
    name = [c for c in fit.table.index if "mean" in c or "exp" in c or "vol" in c]
    row = fit.table.loc[name[0]]
    assert row["mean"] == pytest.approx(M, abs=0.005)
    assert row["sd"] == pytest.approx(1e-3, rel=0.15)


def test_scale_prior_of_the_volatility_is_a_variance():
    """sigma_prior=B is a half-normal prior with variance B (sigma^2 / B is a
    chi-square with one degree of freedom). Sixty returns say little about a
    volatility of 0.1, so mean and sd are the prior's: sqrt(B 2 / pi) and
    sqrt(B (1 - 2 / pi)). B read as a standard deviation would give 0.016."""
    y = np.random.default_rng(0).normal(size=60)
    fit = sp.stochvol(y, sigma_prior=0.02, draws=20000, burnin=2000, seed=1)
    row = fit.table.loc["sigma"]
    assert row["mean"] == pytest.approx(np.sqrt(0.04 / np.pi), rel=0.05)
    assert row["sd"] == pytest.approx(np.sqrt(0.02 * (1 - 2 / np.pi)), rel=0.05)


def test_group_variances_under_a_sharp_prior(data):
    # Inverse gamma(n0/2, n0 s0/2) with n0 large puts every group variance at s0
    fit = sp.bayes_mixed(
        "y ~ x",
        data,
        group="g",
        error_variance="group",
        group_variance_prior=(20000.0, 0.49),
        draws=1500,
        burnin=500,
        seed=1,
    )
    np.testing.assert_allclose(fit.group_sigma2.iloc[:, 0], 0.49, rtol=0.02)


def test_prior_scale_of_the_semiparametric_model(data):
    kw = dict(draws=1500, burnin=500, seed=1)
    fit = sp.semiparametric_bayes("y ~ x", data, prior_sd=0.02, **kw)
    _at_the_prior(fit, ["Intercept", "x"], mean=0.0)
    # the baseline posterior is a second table, not another posterior
    alone = sp.semiparametric_bayes("y ~ x", data, prior_sd=0.02, baseline=False, **kw)
    assert "baseline_posterior" in fit.diagnostics_info
    np.testing.assert_allclose(alone.params, fit.params, atol=0.01)


def test_samplers_of_a_nonlinear_model_have_one_target(data):
    priors = {k: "normal(0, sd=5)" for k in "ab"}
    priors["sigma"] = "half_cauchy(0, 2)"

    def kernel(t, d):
        return float(
            stats.norm.logpdf(d["y"], t["a"] + t["b"] * d["x"], t["sigma"]).sum()
        )

    exact = sp.bayes_quadrature(
        kernel, {"a": 0.0, "b": 0.0, "sigma": 1.0}, data, priors=priors
    ).table
    for sampler, draws in (("rwm", 6000), ("nuts", 250), ("hmc", 250), ("griddy", 250)):
        fit = sp.bayes_nl(
            "y ~ {a} + {b} * x",
            data,
            priors,
            sampler=sampler,
            draws=draws,
            burnin=300,
            seed=4,
        )
        t = fit.table.loc[exact.index]
        z = (t["mean"] - exact["mean"]) / t["mcse"]
        assert np.abs(z).max() < 4.5, sampler
        # 250 draws: a relative error of an sd of 5 to 9 percent
        np.testing.assert_allclose(t["sd"], exact["sd"], rtol=0.3, err_msg=sampler)


def test_error_variance_prior_of_the_trees(data):
    # sigma^2 ~ nu lambda / chi2(nu), P(sigma < s_ols) = q: with nu large the
    # prior is a point at s_ols^2 qchisq(1 - q, nu) / nu
    X = np.column_stack([np.ones(len(data)), data["x"], data["z"]])
    rss = np.linalg.lstsq(X, data["y"], rcond=None)[1][0]
    for q in (0.1, 0.9):
        fit = sp.bart(
            "y ~ x + z", data, nu=1e5, q=q, n_trees=20, draws=200, burnin=50, seed=1
        )
        point = rss / (len(data) - 3) * stats.chi2.ppf(1 - q, 1e5) / 1e5
        assert fit.params["sigma"] == pytest.approx(np.sqrt(point), rel=1e-3)


def test_size_limits_of_the_trees(data):
    kw = dict(draws=100, burnin=200, seed=1)
    # four well separated steps need four leaves; depth one allows two
    rng = np.random.default_rng(3)
    steps = pd.DataFrame({"x": np.repeat(np.arange(4.0), 25)})
    steps["y"] = 10.0 * steps["x"] + 0.1 * rng.normal(size=100)
    free = sp.bart("y ~ x", steps, n_trees=1, k=0.5, **kw)
    stump = sp.bart("y ~ x", steps, n_trees=1, k=0.5, max_depth=1, **kw)
    assert free.params["leaves_per_tree"] == pytest.approx(4.0, abs=0.1)
    assert stump.params["leaves_per_tree"] == pytest.approx(2.0, abs=1e-12)
    kw["n_trees"] = 20
    # one cutpoint, the median: a function with two values
    two = sp.bart("y ~ x", data, numcut=1, **kw).fitted["mean"]
    below = data["x"] <= data["x"].median()
    assert np.ptp(two[below]) < 1e-9 and np.ptp(two[~below]) < 1e-9


def test_probit_tree_against_its_exact_posterior():
    # One tree on one 0/1 regressor: a root, or two leaves, whose values are
    # N(0, tau^2); the likelihood of a leaf is one integral over its value.
    x = np.repeat([0.0, 1.0], [14, 11])
    y = np.r_[np.repeat([0.0, 1.0], [10, 4]), np.repeat([0.0, 1.0], [3, 8])]
    base, k = 0.6, 1.5
    centre, tau = stats.norm.ppf(y.mean()), 3.0 / k
    grid = np.linspace(-9 * tau, 9 * tau, 20001)
    prior = stats.norm.pdf(grid, 0.0, tau) * (grid[1] - grid[0])

    def leaf(rows):
        hit = stats.norm.cdf(centre + grid)
        ones, zeros = y[rows].sum(), (1 - y[rows]).sum()
        w = prior * hit**ones * (1 - hit) ** zeros
        return w.sum(), (w @ hit) / w.sum()

    whole, p = leaf(x >= 0)
    (left, p0), (right, p1) = leaf(x == 0), leaf(x == 1)
    split = base * left * right / (base * left * right + (1 - base) * whole)
    want = split * np.array([p0, p1]) + (1 - split) * p
    fit = sp.bart(
        "y ~ x",
        pd.DataFrame({"y": y, "x": x}),
        family="binary",
        n_trees=1,
        k=k,
        base=base,
        min_leaf=1,
        draws=40000,
        burnin=500,
        seed=1,
    )
    got = fit.fitted["mean"].to_numpy()[[0, -1]]
    # 40,000 autocorrelated draws of a probability with sd 0.12
    np.testing.assert_allclose(got, want, atol=0.01)
    assert fit.params["leaves_per_tree"] - 1 == pytest.approx(split, abs=0.02)


def test_target_group_and_effect_scale_of_the_causal_forest(data):
    d = data.assign(w=(data["z"] + 0.8 * data["x"] > 0) * 1)
    kw = dict(draws=60, burnin=60, chains=2, n_trees_control=20, seed=2)
    fits = {
        e: sp.bart_causal(d, "y", "w", ["x", "z"], estimand=e, **kw)
        for e in ("ATE", "ATT", "ATC")
    }
    tau = np.asarray(fits["ATE"].tau_draws, dtype=float)
    w = d["w"].to_numpy()
    for name, rows in (("ATE", w >= 0), ("ATT", w == 1), ("ATC", w == 0)):
        np.testing.assert_allclose(
            fits[name].draws, tau[:, rows].mean(axis=1), rtol=1e-5
        )
    # an effect scale near zero is a model without an effect
    none = sp.bart_causal(d, "y", "w", ["x", "z"], sd_moderate=1e-4, **kw)
    assert np.abs(none.draws).max() < 0.01 * d["y"].std()


@pytest.mark.parametrize("method", ["bcf", "bart"])
def test_propensity_score_among_the_regressors_of_the_forest(data, monkeypatch, method):
    """The score is one more column of the outcome forest: none is added by
    'none', a stated one by an array or a column name. Any other word is a
    column that is not there."""
    from statspai.mcmc import causal_bart

    widths = []

    class Seen(causal_bart._Forest):
        def __init__(self, xcut, *args, **kwargs):
            widths.append(xcut.shape[1])
            super().__init__(xcut, *args, **kwargs)

    monkeypatch.setattr(causal_bart, "_Forest", Seen)
    d = data.assign(w=(data["z"] + 0.8 * data["x"] > 0) * 1)
    d["score"] = special.expit(0.4 * d["x"] + 0.6 * d["z"])
    kw = dict(method=method, draws=20, burnin=20, chains=1, seed=2)

    def run(propensity):
        widths.clear()
        fit = sp.bart_causal(d, "y", "w", ["x", "z"], propensity=propensity, **kw)
        return fit.draws, widths[0]

    base = 2 if method == "bcf" else 3  # the single forest holds the treatment
    column, k = run("score")
    assert k == base + 1
    np.testing.assert_array_equal(column, run(d["score"].to_numpy())[0])
    assert run("none")[1] == base
    with pytest.raises(MethodIncompatibility, match="column 'bart' not found"):
        run("bart")


# ---------------------------------------------------------- chain controls


def _two_normals(t):
    return float(stats.norm.logpdf(t, [1.0, -1.0], [1.0, 2.0]).sum())


def _custom(data, **kw):
    return sp.bayes_custom(_two_normals, [0.0, 0.0], **kw)


CONTROLS = {
    "custom": _custom,
    "recurrent": lambda d, **kw: sp.bayes_recurrent(
        "stop + ev ~ x", d, id="g", entry="start", **kw
    ),
    "cox": lambda d, **kw: sp.bayes_cox("dur + ev ~ x", d, **kw),
    "betel": _betel,
    "gam": lambda d, **kw: sp.bayes_gam("y ~ x + s(z)", d, **kw),
    "nl": lambda d, **kw: sp.bayes_nl(
        "y ~ {a} + {b} * x",
        d,
        priors={
            "a": "normal(0, sd=5)",
            "b": "normal(0, sd=5)",
            "sigma": "half_cauchy(0, 2)",
        },
        **kw,
    ),
    "heckman": lambda d, **kw: sp.bayes_heckman("ys ~ x", d, select="s ~ x + z", **kw),
    "mvn": lambda d, **kw: sp.bayes_mvn("y ~ x", d, id="g", time="t", **kw),
    "ordered-treatment": lambda d, **kw: sp.bayes_ordered_treatment(
        "y ~ x", "o ~ x + z", d, outcome_model="normal", **kw
    ),
    "mvn-mixture": lambda d, **kw: sp.bayes_mvn_mixture(d, ["x", "z"], **kw),
    "ivreg": lambda d, **kw: sp.bayes_ivreg("y ~ x + (d ~ z)", d, **kw),
    "apc": lambda d, **kw: sp.bayes_apc(d, "c", "t", "g", **kw),
    "clogit": lambda d, **kw: sp.bayes_clogit(
        _choices(), "pick", x=["p", "q"], chid="case", alt="alt", **kw
    ),
    "mixlogit": lambda d, **kw: sp.bayes_mixlogit(
        _choices(), "pick", "case", x_random=["p"], panel_id="g", alt="alt", **kw
    ),
    "method": lambda d, **kw: sp.bayes_method_comparison(
        _methods(), "a", "b", "id", **kw
    ),
}


# Not here: the mixtures and sp.bayes_shrink. They draw what a kept row reports
# (component parameters, the intercept) from the chain's own generator, so a
# thinned chain is another chain of the same law, not every k-th draw.
THINNED = {k: v for k, v in CONTROLS.items() if k != "mvn-mixture"}
THINNED.update(
    {
        "sur": lambda d, **kw: sp.bayes_sur(["y ~ x", "y2 ~ x + z"], d, **kw),
        "mvprobit": lambda d, **kw: sp.bayes_mvprobit(["b ~ x", "b2 ~ x"], d, **kw),
        "mnprobit": lambda d, **kw: sp.bayes_mnprobit("o ~ x", d, **kw),
        "stochvol": lambda d, **kw: sp.stochvol("y", d, **kw),
        "arima": lambda d, **kw: sp.bayes_arima(d["y"], order=(1, 0, 0), **kw),
        "mixed": lambda d, **kw: sp.bayes_mixed("y ~ x", d, group="g", **kw),
        "semiparametric": lambda d, **kw: sp.semiparametric_bayes("y ~ x", d, **kw),
        "regress": lambda d, **kw: sp.bayes_regress("b ~ x", d, model="logit", **kw),
    }
)


@pytest.mark.parametrize("name", list(THINNED))
def test_thinning_keeps_every_kth_draw(data, name):
    run = THINNED[name]
    full = run(data, draws=60, burnin=40, seed=3)
    thin = run(data, draws=20, burnin=40, thin=3, seed=3)
    a, b = full.draws.to_numpy(), thin.draws.to_numpy()
    hits = [np.allclose(b, a[start::3], rtol=1e-12) for start in range(3)]
    assert sum(hits) == 1


@pytest.mark.parametrize("name", list(CONTROLS))
def test_keeping_the_burnin_and_a_second_chain_leave_the_first_alone(data, name):
    run = CONTROLS[name]
    one = run(data, draws=30, burnin=40, seed=3)
    kept = run(data, draws=30, burnin=40, seed=3, keep_burnin=True)
    np.testing.assert_array_equal(one.draws.to_numpy(), kept.draws.to_numpy())
    two = run(data, draws=30, burnin=40, seed=3, chains=2)
    assert len(two.draws) == 60
    first, second = two.draws.to_numpy()[:30], two.draws.to_numpy()[30:]
    assert not np.allclose(first, second)


@pytest.mark.parametrize("name", list(CONTROLS))
def test_a_continued_chain_goes_on_from_the_first(data, name):
    run = CONTROLS[name]
    first = run(data, draws=30, burnin=40, seed=3)
    again = run(data, draws=30, burnin=0, continue_from=first)
    got = again.draws.to_numpy()
    assert len(got) == 60
    np.testing.assert_array_equal(got[:30], first.draws.to_numpy())
    info = again.model_info["continued"]
    assert (info["draws_before"], info["draws_added"]) == (30, 30)
    if info["exact"]:
        # the generator is taken over as well: one long chain, up to the
        # rounding of a mode that the second run finds again (1e-8 seen)
        whole = run(data, draws=60, burnin=40, seed=3).draws.to_numpy()
        np.testing.assert_allclose(got, whole, rtol=1e-6, atol=1e-9)
    else:
        # a sampler that draws its proposals in one block says so
        twice = run(data, draws=30, burnin=0, continue_from=first)
        np.testing.assert_array_equal(got, twice.draws.to_numpy())


# ------------------------------------------------- options of another model

IDLE = {
    "quantile": lambda d: sp.bayes_regress("y ~ x", d, quantile=0.3),
    "scale": lambda d: sp.bayes_regress("y ~ x", d, scale=1.0),
    "upper": lambda d: sp.bayes_regress("y ~ x", d, upper=1.0),
    "lower": lambda d: sp.bayes_regress("b ~ x", d, model="probit", lower=0.0),
    "dof": lambda d: sp.bayes_regress("y ~ x", d, dof=9.0),
    "size_prior": lambda d: sp.bayes_regress(
        "c ~ x", d, model="poisson", size_prior=(1.0, 1.0)
    ),
    "cut_prior_var": lambda d: sp.bayes_regress("y ~ x", d, cut_prior_var=4.0),
    "acat cut_prior_var": lambda d: sp.bayes_regress(
        "o ~ x", d, model="acat", cut_prior_var=4.0
    ),
    "written cut_prior_var": lambda d: sp.bayes_regress(
        "o ~ x", d, model="ologit", cut_prior="normal(0, sd=2)", cut_prior_var=4.0
    ),
    "logit sigma2_prior": lambda d: sp.bayes_regress(
        "b ~ x", d, model="logit", sigma2_prior=(3.0, 1.0)
    ),
    "scale_prior": lambda d: sp.bayes_regress("y ~ x", d, scale_prior=(3.0, 1.0)),
    "fixed scale_prior": lambda d: sp.bayes_regress(
        "y ~ x", d, model="quantile", scale=1.0, scale_prior=(3.0, 1.0)
    ),
    "variance_link": lambda d: sp.bayes_regress("y ~ x", d, variance_link="square"),
    "ar_start": lambda d: sp.bayes_regress("y ~ x", d, ma=1, ar_start="conditional"),
    "probit tune": lambda d: sp.bayes_regress("b ~ x", d, model="probit", tune=2.0),
    "mixed sigma2_prior": lambda d: sp.bayes_mixed(
        "b ~ x", d, group="g", family="logit", sigma2_prior=(3.0, 1.0)
    ),
    "ties": lambda d: sp.bayes_cox(
        "dur + ev ~ x", d, baseline="piecewise", ties="breslow"
    ),
    "frailty_prior": lambda d: CONTROLS["recurrent"](
        d, frailty=False, frailty_prior=("half_normal", 2.0)
    ),
    "treatment sigma2_prior": lambda d: sp.bayes_ordered_treatment(
        "o ~ x", "b ~ x + z", d, sigma2_prior=(3.0, 1.0)
    ),
    "drift": lambda d: CONTROLS["apc"](d, order=1, drift="period"),
    "apc prior_var": lambda d: CONTROLS["apc"](d, prior_var=2.0),
    "slack_prior_var": lambda d: _betel(d, slack_prior_var=2.0),
    "mean_prior": lambda d: sp.bayes_arima(
        "y", d, order=(1, 0, 0), constant=False, mean_prior=(1.0, 1.0)
    ),
    "alpha": lambda d: CONTROLS["mixlogit"](d, alpha=3.0),
    "base": lambda d: CONTROLS["mixlogit"](d, base="b"),
    "delta_prior": lambda d: CONTROLS["mixlogit"](d, delta_prior=(1.0, 1.0)),
    "fixed_prior": lambda d: CONTROLS["mixlogit"](d, fixed_prior=(1.0, 1.0)),
    "custom tune": lambda d: _custom(d, sampler="nuts", tune=0.3),
    "adapt": lambda d: _custom(d, sampler="nuts", adapt=False),
    "grid_points": lambda d: _custom(d, grid_points=9),
    "target_accept": lambda d: _custom(d, target_accept=0.6),
    "max_treedepth": lambda d: _custom(d, sampler="hmc", max_treedepth=3),
    "g": lambda d: sp.bma("y ~ x + z", d, g="uip"),
    "scale_random": lambda d: sp.bf_anova("y ~ x", d, scale_random=0.5),
    "scale_covariate": lambda d: sp.bf_anova("y ~ x", d, scale_covariate="wide"),
    "mixed dof": lambda d: sp.bayes_mixed("y ~ x", d, group="g", dof=9.0),
    "nl dof": lambda d: CONTROLS["nl"](d, dof=9.0),
    "lam": lambda d: sp.bayes_shrink("y ~ x + z", d, prior="ssvs", lam=1.0),
    "lam_prior": lambda d: sp.bayes_shrink(
        "y ~ x + z", d, lam=1.0, lam_prior=(2.0, 1.0)
    ),
    "spike_sd": lambda d: sp.bayes_shrink("y ~ x + z", d, spike_sd=0.1),
    "slab_sd": lambda d: sp.bayes_shrink("y ~ x + z", d, slab_sd=3.0),
    "inclusion": lambda d: sp.bayes_shrink("y ~ x + z", d, inclusion=0.2),
    "slab_df": lambda d: sp.bayes_shrink(
        "y ~ x + z", d, prior="horseshoe", slab_df=9.0
    ),
    "in_mean_prior": lambda d: sp.stochvol("y", d, in_mean_prior=(0.0, 1.0)),
    "beta_prior": lambda d: sp.stochvol("y", d, beta_prior=(0.0, 1.0)),
    "cuts": lambda d: CONTROLS["recurrent"](d, cuts=[1.0, 2.0]),
    "gam trials": lambda d: sp.bayes_gam("y ~ s(x)", d, trials="m"),
    "gam exposure": lambda d: sp.bayes_gam("y ~ s(x)", d, exposure="m"),
    "gam family_prior": lambda d: sp.bayes_gam(
        "c ~ s(x)", d, family="poisson", family_prior=("gamma", 1.0, 1.0)
    ),
    "inla trials": lambda d: sp.inla("y ~ x", d, trials="m"),
    "inla exposure": lambda d: sp.inla("k ~ x", d, family="binomial", exposure="m"),
    "q": lambda d: sp.bart("b ~ x", d, family="binary", q=0.5),
    "nu": lambda d: sp.bart("b ~ x", d, family="binary", nu=9.0),
    "sd_control": lambda d: sp.bart_causal(
        d, "y", "s", ["x"], method="bart", sd_control=1.0
    ),
    "sd_moderate": lambda d: sp.bart_causal(
        d, "y", "s", ["x"], method="bart", sd_moderate=2.0
    ),
}


@pytest.mark.parametrize("name", list(IDLE))
def test_an_option_the_model_would_not_read_is_refused(data, name):
    option = name.split()[-1]
    with pytest.raises(MethodIncompatibility, match=f"{option}=") as caught:
        IDLE[name](data)
    assert caught.value.recovery_hint
    assert option in caught.value.diagnostics["idle_options"]


def test_the_defaults_and_the_right_model_are_not_refused(data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kw = dict(draws=20, burnin=10, seed=1)
        sp.bayes_regress("y ~ x", data, quantile=0.5, dof=5.0, **kw)
        sp.bayes_regress("y ~ x", data, model="t", dof=9.0, **kw)
        sp.bayes_regress("y ~ x", data, model="quantile", quantile=0.3, scale=1.0, **kw)
        sp.bayes_regress("y ~ x", data, model="tobit", upper=1.0, **kw)
        sp.bayes_shrink("y ~ x + z", data, prior="pointmass", inclusion=0.2, **kw)
        sp.stochvol("y", data, in_mean=True, beta_prior=(0.0, 1.0), **kw)
        sp.bayes_regress("b ~ x", data, model="logit", tune=2.0, **kw)
        sp.bayes_regress("y ~ x", data, model="skewnormal", sigma2_prior=(3, 1), **kw)
        sp.bayes_regress("o ~ x", data, model="oprobit", cut_prior_var=4.0, **kw)
        sp.bayes_mixed(
            "c ~ x",
            data,
            group="g",
            family="poisson",
            obs_error=True,
            sigma2_prior=(6.0, 2.0),
            **kw,
        )


# ------------------------------------------- clusters of a Dirichlet process


def _partitions(n):
    """Every partition of n observations, as labels in order of appearance."""
    out = [(0,)]
    for _ in range(n - 1):
        out = [p + (v,) for p in out for v in range(max(p) + 2)]
    return np.array(out)


def _cluster_counts(parts, log_block, alpha_grid=None, alpha=1.0, prior=None):
    """Exact law of the number of clusters, and the mean concentration."""
    ks = parts.max(axis=1) + 1
    base = np.zeros(len(parts))
    for j, p in enumerate(parts):
        for v in range(ks[j]):
            idx = np.flatnonzero(p == v)
            base[j] += special.gammaln(len(idx)) + log_block(idx)
    if alpha_grid is None:
        joint = (base + ks * np.log(alpha))[:, None]
        alpha_grid = np.array([alpha])
    else:
        n, a = parts.shape[1], alpha_grid
        joint = base[:, None] + ks[:, None] * np.log(a) + prior(a)
        joint = joint + special.gammaln(a) - special.gammaln(a + n)
    w = np.exp(joint - joint.max())
    w /= w.sum()
    share = np.array([w[ks == k].sum() for k in range(1, ks.max() + 1)])
    return share, float(w.sum(axis=0) @ alpha_grid)


@pytest.mark.parametrize("cap", [2, 3])
def test_the_cap_of_the_mixture_is_the_most_clusters_a_draw_has(cap):
    """Under a cap the target is the process on the partitions with at most
    that many clusters."""
    rng = np.random.default_rng(2)
    y = np.r_[rng.normal(-1.5, 0.6, 3), rng.normal(1.5, 0.6, 3)]
    b0, B0, a0, d0 = 0.2, 4.0, 5.0, 3.0

    def block(idx):
        m = len(idx)
        shape = d0 / a0 * (np.eye(m) + B0)
        return stats.multivariate_t(np.full(m, b0), shape, df=a0).logpdf(y[idx])

    share, _ = _cluster_counts(_partitions(6), block, alpha=2.0)
    share = share[:cap] / share[:cap].sum()
    fit = sp.bayes_mixture(
        "y ~ 1",
        pd.DataFrame({"y": y}),
        components="dp",
        alpha=2.0,
        max_components=cap,
        prior_mean=b0,
        prior_scale=B0,
        sigma2_prior=(a0, d0),
        draws=10000,
        burnin=500,
        seed=1,
    )
    got = fit.draws["n_clusters"].value_counts(normalize=True).sort_index()
    assert got.index.max() == cap
    # 10,000 autocorrelated draws of a share: standard error about 0.01
    np.testing.assert_allclose(got.to_numpy(), share, atol=0.04)


def test_cap_and_concentration_of_the_multivariate_mixture():
    rng = np.random.default_rng(5)
    x = np.vstack([rng.normal(-1.2, 0.7, (3, 2)), rng.normal(1.2, 0.7, (3, 2))])
    m0, k0, nu0, V0 = np.zeros(2), 0.5, 5.0, 2.0 * np.eye(2)

    def block(idx):
        s, m = x[idx], len(idx)
        gap = s.mean(axis=0) - m0
        dev = s - s.mean(axis=0)
        V = V0 + dev.T @ dev + k0 * m / (k0 + m) * np.outer(gap, gap)
        return (
            special.multigammaln((nu0 + m) / 2, 2)
            - special.multigammaln(nu0 / 2, 2)
            + nu0 / 2 * np.linalg.slogdet(V0)[1]
            - (nu0 + m) / 2 * np.linalg.slogdet(V)[1]
            + np.log(k0 / (k0 + m))
        )

    kw = dict(
        components="dp",
        prior_mean=m0,
        mean_precision=k0,
        scale_prior=(nu0, V0),
        draws=10000,
        burnin=500,
        seed=1,
    )
    d = pd.DataFrame(x, columns=["u", "v"])
    parts = _partitions(6)
    share, _ = _cluster_counts(parts, block, alpha=2.0)
    fit = sp.bayes_mvn_mixture(d, ["u", "v"], alpha=2.0, max_components=2, **kw)
    got = fit.draws["n_clusters"].value_counts(normalize=True).sort_index()
    assert list(got.index) == [1.0, 2.0]
    # standard error of a share: about 0.01 with the autocorrelation
    np.testing.assert_allclose(got.to_numpy(), share[:2] / share[:2].sum(), atol=0.04)
    # Gamma(shape 3, rate 2) prior of the concentration
    grid = np.linspace(0.002, 14.0, 4000)
    share, mean = _cluster_counts(
        parts, block, grid, prior=stats.gamma(3.0, scale=0.5).logpdf
    )
    fit = sp.bayes_mvn_mixture(d, ["u", "v"], alpha_prior=(3.0, 2.0), **kw)
    t = fit.table
    assert abs(t.loc["alpha", "mean"] - mean) < 4 * t.loc["alpha", "mcse"]
    k = share @ np.arange(1, 7)
    assert abs(t.loc["n_clusters", "mean"] - k) < 4 * t.loc["n_clusters", "mcse"]


@pytest.mark.parametrize("cap", [2, 5])
def test_a_chain_does_not_start_above_the_cap(cap):
    """Seven groups far apart: no cluster empties, so a chain that starts with
    one cluster too many keeps it. The third chain starts with six slices."""
    rng = np.random.default_rng(3)
    x = np.repeat(np.arange(7.0), 12)[:, None] * [30.0, 20.0]
    x = x + rng.normal(0, 0.1, x.shape)
    d = pd.DataFrame(x, columns=["u", "v"])
    kw = dict(components="dp", max_components=cap, draws=100, burnin=50, seed=1)
    tight = (5.0, 0.05 * np.eye(2))
    fit = sp.bayes_mvn_mixture(d, ["u", "v"], scale_prior=tight, chains=3, **kw)
    assert set(fit.draws["n_clusters"]) == {cap}


def test_cap_and_concentration_in_the_models_built_on_the_mixture(data):
    """A Gamma(40000, 20000) prior holds the concentration at 2."""
    kw = dict(draws=300, burnin=200, seed=1)
    choice = dict(x_random=["p"], panel_id="g", alt="alt", components="dp")
    fits = {
        "iv": lambda **o: sp.bayes_ivreg(
            "y ~ x + (d ~ z)", data, errors="dp", **kw, **o
        ),
        "choice": lambda **o: sp.bayes_mixlogit(
            _choices(), "pick", "case", **choice, **kw, **o
        ),
    }
    for name, fit in fits.items():
        row = fit(alpha_prior=(4e4, 2e4)).table.loc["alpha"]
        assert row["mean"] == pytest.approx(2.0, abs=0.004), name
        assert row["sd"] == pytest.approx(0.01, rel=0.2), name
        many = fit(alpha=8.0).draws["n_clusters"].max()
        assert many > 3 >= fit(alpha=8.0, max_components=3).draws["n_clusters"].max()


# ------------------------------------------------- what is kept and labelled


def test_random_constants_are_random_coefficients_of_dummies():
    long = _choices()
    kw = dict(panel_id="g", alt="alt", draws=200, burnin=100, seed=1)
    a = sp.bayes_mixlogit(
        long, "pick", "case", x_random=["p"], constants="random", base="b", **kw
    )
    long["A"], long["C"] = (long["alt"] == "a") * 1.0, (long["alt"] == "c") * 1.0
    b = sp.bayes_mixlogit(long, "pick", "case", x_random=["p", "A", "C"], **kw)
    assert a.draws.shape == b.draws.shape
    np.testing.assert_array_equal(a.draws.to_numpy(), b.draws.to_numpy())


def test_probit_without_constants_takes_dummies_in_their_place():
    long = _choices()
    long["B"], long["C"] = (long["alt"] == "b") * 1.0, (long["alt"] == "c") * 1.0
    kw = dict(chid="case", alt="alt", draws=200, burnin=100, seed=1)
    a = sp.bayes_mnprobit("pick ~ p", long, **kw)
    b = sp.bayes_mnprobit("pick ~ p + B + C", long, constants=False, **kw)
    np.testing.assert_allclose(a.draws, b.draws, rtol=1e-9)
    bare = sp.bayes_mnprobit("pick ~ p", long, constants=False, **kw)
    assert bare.draws.shape[1] == a.draws.shape[1] - 2


def test_keeping_more_of_a_fit_does_not_change_it(data):
    kw = dict(draws=200, burnin=100, seed=1)

    def choice(**o):
        return sp.bayes_mixlogit(
            _choices(),
            "pick",
            "case",
            x_random=["p"],
            panel_id="g",
            alt="alt",
            **kw,
            **o,
        )

    a, b = choice(keep_units=True), choice(keep_units=False)
    pd.testing.assert_frame_equal(a.draws, b.draws)
    assert len(a.unit_coefficients()) and not b.draws.empty
    with pytest.raises(Exception, match="keep_units"):
        b.unit_coefficients()
    a, b = (
        sp.bayes_mixed("y ~ x", data, group="g", keep_random=k, **kw)
        for k in (True, False)
    )
    pd.testing.assert_frame_equal(a.draws, b.draws)


def test_labels_and_paths_of_the_particle_filter():
    def fit(**o):
        return sp.smc_filter(
            np.array([0.2, 0.5, 0.1, -0.3]),
            lambda g, n: g.normal(size=n),
            lambda g, x, t: 0.5 * x + g.normal(size=x.shape),
            lambda yt, x, t: stats.norm.logpdf(yt, x[:, 0]),
            n_particles=500,
            seed=2,
            **o,
        )

    a, b, c = fit(), fit(keep_paths=True), fit(state_names=["level"])
    pd.testing.assert_frame_equal(a.filtered, b.filtered)
    assert a.log_likelihood == b.log_likelihood == c.log_likelihood
    assert "level" in c.filtered.to_string()
    num = lambda f: f.filtered.select_dtypes("number").to_numpy()  # noqa: E731
    np.testing.assert_array_equal(num(a), num(c))


def test_grid_of_the_predictive_density(data):
    fit = {
        g: sp.bayes_mixture(
            "y ~ 1", data, components=2, grid=g, draws=200, burnin=100, seed=1
        )
        for g in (101, 201)
    }
    a, b = fit[101].model_info["density"], fit[201].model_info["density"]
    assert (len(a), len(b)) == (101, 201)
    # every other point of the fine grid is a point of the coarse one
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy()[::2], rtol=1e-10)
