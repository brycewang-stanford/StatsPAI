"""Default Bayes factors: identities, brute force and refusals."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, special, stats

import statspai as sp
from statspai.exceptions import DataInsufficient, MethodIncompatibility
from statspai.mcmc import _jzs as J


def test_noncentral_t_ratio_matches_scipy():
    lam = np.array([-2.0, -0.4, 0.0, 0.7, 3.0])
    for t, nu in ((1.3, 4.0), (-2.5, 17.0), (0.0, 60.0)):
        want = stats.nct.logpdf(t, nu, lam) - stats.t.logpdf(t, nu)
        np.testing.assert_allclose(J.log_nct_ratio(t, nu, lam), want, atol=1e-9)


def test_effect_size_and_g_integrals_agree():
    # the same Bayes factor by integrating over delta and over g
    for t, nu, n in ((0.4, 9.0, 10.0), (-3.2, 40.0, 12.0), (9.0, 200.0, 50.0)):
        one = J.jzs_t(t, nu, n, 0.7)[0]
        two = J.t_effect_grid(t, nu, n, 0.7, -np.inf, np.inf)[3]
        assert one == pytest.approx(two, abs=1e-9)


def test_one_sided_parts_average_to_two_sided():
    rng = np.random.default_rng(3)
    x, y = rng.normal(0.4, 1, 25), rng.normal(0, 1, 25)
    for f, kw in ((sp.bf_ttest, {}), (sp.bf_correlation, {"scale": 1.0})):
        both = f(x, y, **kw).bf10
        pos = f(x, y, alternative="greater", **kw).models["bf"]
        neg = f(x, y, alternative="less", **kw).models["bf"]
        # the prior gives each side one half
        assert 0.5 * pos.sum() == pytest.approx(both, rel=1e-8)
        assert pos.iloc[0] == pytest.approx(neg.iloc[1], rel=1e-8)


def test_interval_and_complement_average_to_two_sided():
    x = np.array([0.8, 1.9, -0.3, 1.1, 2.4, 0.6, 1.5, 0.2])
    out = sp.bf_ttest(x, interval=(-0.3, 0.6), scale=1.0).models["bf"]
    p = stats.cauchy.cdf(0.6) - stats.cauchy.cdf(-0.3)
    total = p * out.iloc[0] + (1 - p) * out.iloc[1]
    assert total == pytest.approx(sp.bf_ttest(x, scale=1.0).bf10, rel=1e-8)


def test_correlation_matches_direct_integration_of_the_likelihood():
    # integrate the bivariate normal likelihood of centred data over the two
    # scales by quadrature, for a grid of correlations
    rng = np.random.default_rng(0)
    x = rng.normal(size=7)
    y = 0.6 * x + rng.normal(size=7)
    x, y = x - x.mean(), y - y.mean()
    sxx, syy, sxy = x @ x, y @ y, x @ y
    m = len(x) - 1

    def lik(rho):
        def f(b, a):
            q = (
                sxx * np.exp(-2 * a)
                - 2 * rho * sxy * np.exp(-a - b)
                + syy * np.exp(-2 * b)
            )
            return np.exp(
                -m * (a + b) - 0.5 * m * np.log(1 - rho**2) - 0.5 * q / (1 - rho**2)
            )

        return integrate.dblquad(f, -3, 5, -3, 5, epsrel=1e-8)[0]

    r = sxy / np.sqrt(sxx * syy)
    for rho in (-0.5, 0.4, 0.8):
        want = np.log(lik(rho) / lik(0.0))
        assert J.log_corr_lik(r, len(x), rho)[0] == pytest.approx(want, abs=1e-6)


def test_contingency_two_by_two_rows_is_a_ratio_of_beta_integrals():
    y = np.array([[9.0, 4.0], [3.0, 11.0]])
    got = sp.bf_contingency(y, sampling="rows").log_bf10
    # two independent uniform success probabilities against a common one
    one = special.betaln(10, 5) + special.betaln(4, 12)
    assert got == pytest.approx(one - special.betaln(13, 16), abs=1e-12)


def test_contingency_from_columns_and_transpose():
    df = pd.DataFrame(
        {"g": list("aaaabbbbbb"), "o": [0, 0, 1, 0, 1, 1, 1, 0, 1, 1]},
        index=np.arange(10) * 3 + 1,
    )
    a = sp.bf_contingency("g", "o", data=df, sampling="rows")
    b = sp.bf_contingency([[3, 1], [1, 5]], sampling="rows")
    c = sp.bf_contingency([[3, 1], [1, 5]], sampling="columns")
    d = sp.bf_contingency([[3, 1], [1, 5]], sampling="rows")
    assert a.log_bf10 == b.log_bf10
    assert c.log_bf10 == pytest.approx(d.log_bf10)  # a symmetric table


@pytest.fixture(scope="module")
def design():
    rng = np.random.default_rng(7)
    n = 36
    df = pd.DataFrame(
        {
            "a": np.tile(["x", "y"], n // 2),
            "b": np.repeat(["p", "q", "r"], n // 3),
            "z": rng.normal(size=n),
        }
    )
    df["y"] = 0.8 * (df["a"] == "x") + 0.5 * df["z"] + rng.normal(size=n)
    return df


def test_anova_with_one_two_level_factor_is_the_two_sample_ttest(design):
    # the contrast is (mu1 - mu2) / sqrt(2), so a scale of r in bf_ttest is
    # r / sqrt(2) here
    f = sp.bf_anova("y ~ a", design, scale_fixed=0.5)
    t = sp.bf_ttest("y", data=design, group="a", scale=np.sqrt(2) * 0.5)
    assert f.log_bf10 == pytest.approx(t.log_bf10, abs=1e-9)


def test_anova_single_covariate_is_the_regression(design):
    f = sp.bf_anova("y ~ z", design, covariates="z")
    r = sp.bf_regression("y ~ z", design)
    assert f.log_bf10 == pytest.approx(r.log_bf10, abs=1e-9)


def test_three_term_quasi_monte_carlo_error_is_honest(design):
    # against plain Monte Carlo over the prior of the g's
    blocks = []
    for v in ("a", "b"):
        codes, lev = pd.factorize(design[v], sort=True)
        blocks.append(np.eye(len(lev))[codes] @ J.contrast(len(lev)))
    blocks.append(J.row_kron(blocks[0], blocks[1]))
    m = J.GModel(design["y"].to_numpy(), blocks, [0.5] * 3)
    v, err = m.log_bf(seed=1)
    rng = np.random.default_rng(0)
    u = -np.log(rng.gamma(0.5, 1 / 0.125, size=(60_000, 3)))
    w = np.exp(m(u) - sum(J.log_ig(u[:, j], 0.5) for j in range(3)))
    se = w.std() / np.sqrt(len(w)) / w.mean()
    assert abs(v - np.log(w.mean())) < 4.5 * np.hypot(se, err)
    assert err < 0.02


def test_hierarchical_models_and_inclusion(design):
    out = sp.bf_anova("y ~ a * b", design)
    assert list(out.models.index) == ["a", "b", "a + b", "a + b + a:b"]
    inc = out.inclusion()
    b = out.models["bf"]
    assert inc.loc["a", "bf"] == pytest.approx((b["a"] + b["a + b"]) / (1 + b["b"]))
    assert inc.loc["a:b", "bf"] == pytest.approx(b["a + b + a:b"] / b["a + b"])
    assert out.bf("a + b", against="b") == pytest.approx(b["a + b"] / b["b"])


def test_posterior_probability(design):
    out = sp.bf_regression("y ~ z", design)
    p = out.posterior_probability(0.5)
    assert p["z"] == pytest.approx(out.bf10 / (1 + out.bf10))
    p = out.posterior_probability([0.2, 0.8])
    assert p["mean only"] == pytest.approx(0.2 / (0.2 + 0.8 * out.bf10))
    with pytest.raises(MethodIncompatibility, match="sum to one"):
        out.posterior_probability([0.2, 0.2])


def test_effect_size_posterior_matches_gibbs():
    # delta | data under the JZS prior, sampled with a different algorithm
    x = np.array([0.8, 1.9, -0.3, 1.1, 2.4, 0.6, 1.5, 0.2, 0.9, 1.2])
    eff = sp.bf_ttest(x).effect.iloc[0]
    rng = np.random.default_rng(1)
    n, r = len(x), np.sqrt(0.5)
    g, s2 = 1.0, 1.0
    keep = np.empty(30_000)
    for i in range(keep.size):
        v = 1 / (n + 1 / g)
        m = rng.normal(v * x.sum(), np.sqrt(v * s2))
        rss = ((x - m) ** 2).sum() + m**2 / g
        s2 = 0.5 * rss / rng.gamma((n + 1) / 2)
        g = 0.5 * (r**2 + m**2 / s2) / rng.gamma(1.0)
        keep[i] = m / np.sqrt(s2)
    batch = keep.reshape(100, -1).mean(axis=1)
    assert abs(keep.mean() - eff["mean"]) < 4 * batch.std() / 10
    assert keep.std() == pytest.approx(eff["sd"], rel=0.03)
    q = np.mean(keep < eff["lower"])
    assert q == pytest.approx(0.025, abs=0.005)


def test_missing_values_are_dropped(design):
    x = np.array([0.8, 1.9, np.nan, 1.1, 2.4, 0.6])
    y = np.array([0.1, 0.9, 0.3, np.nan, 1.0, 0.7])
    a = sp.bf_ttest(x, y, paired=True)
    b = sp.bf_ttest(x[[0, 1, 4, 5]], y[[0, 1, 4, 5]], paired=True)
    assert a.n_obs == 4 and a.log_bf10 == b.log_bf10
    d = design.copy()
    d.loc[0, "z"] = np.nan
    c = sp.bf_regression("y ~ z", d)
    assert c.log_bf10 == sp.bf_regression("y ~ z", design.iloc[1:]).log_bf10


def test_refusals(design):
    with pytest.raises(DataInsufficient, match="do not vary"):
        sp.bf_ttest([1.0, 1.0, 1.0])
    with pytest.raises(DataInsufficient, match="exactly collinear"):
        sp.bf_correlation([1.0, 2, 3, 4], [2.0, 4, 6, 8])
    with pytest.raises(MethodIncompatibility, match="scale must be"):
        sp.bf_ttest([1.0, 2.0, 2.5], scale="huge")
    with pytest.raises(MethodIncompatibility, match="not both"):
        sp.bf_ttest([1.0, 2.0, 2.5], alternative="less", interval=(0, 1))
    with pytest.raises(MethodIncompatibility, match="2 x 2"):
        sp.bf_contingency(np.ones((2, 3)), sampling="hypergeometric")
    with pytest.raises(MethodIncompatibility, match="whole counts"):
        sp.bf_contingency([[0.5, 1], [2, 3]])
    with pytest.raises(MethodIncompatibility, match="36 levels|levels"):
        sp.bf_anova("y ~ z", design.loc[design.index.repeat(2)].assign(z=np.arange(72)))
    d = design.assign(z2=2 * design["z"])
    with pytest.raises(MethodIncompatibility, match="collinear"):
        sp.bf_regression("y ~ z + z2", d)
    with pytest.raises(MethodIncompatibility, match="not in data"):
        sp.bf_anova("y ~ nope", design)
