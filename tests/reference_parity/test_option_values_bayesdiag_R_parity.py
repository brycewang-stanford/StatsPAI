"""Options of the Bayes factors and of the draw diagnostics.

``gelman_rubin(split=True)`` against R ``coda`` on the halved chains and
``psis(r_eff=)`` against R ``loo`` (generator
``_fixtures/_generate_option_values_bayesdiag_R.R``). The named scales, the
directions and ``models="full"`` of the Bayes factors rest on identities and
on the defining integral, computed here with scipy: the default settings are
compared with R ``BayesFactor`` in ``test_bayes_factor_tests_parity.py``.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
REF = json.loads((FIX / "option_values_bayesdiag_R.json").read_text(encoding="utf-8"))
RATIOS = pd.read_csv(FIX / "option_values_bayesdiag_ratios.csv").to_numpy()

SLEEP = json.loads((FIX / "bayes_factor_tests.json").read_text(encoding="utf-8"))
A, B = (np.array(SLEEP["sleep"][k], dtype=float) for k in "xy")
ATT = pd.DataFrame(SLEEP["attitude"])
SCALES = {"medium": np.sqrt(2) / 2, "wide": 1.0, "ultrawide": np.sqrt(2)}


def test_split_gelman_rubin_is_coda_on_the_half_chains():
    df = pd.read_csv(FIX / "option_values_bayesdiag_chains.csv")
    chains = [g.drop(columns="chain").to_numpy() for _, g in df.groupby("chain")]
    out = sp.gelman_rubin(chains, split=True)
    np.testing.assert_allclose(
        out.table[["psrf", "upper"]].to_numpy(), REF["split_psrf"], rtol=1e-10
    )
    # coda multiplies by 1 + 1/parameters where Brooks and Gelman have
    # 1 + 1/chains (test_bayes_mcmc_parity.py); the eigenvalue is the same
    n, m, p = 200, 6, 2
    lam = (out.settings["mpsrf"] ** 2 - (1 - 1 / n)) / (1 + 1 / m)
    coda_value = np.sqrt((1 - 1 / n) + (1 + 1 / p) * lam)
    assert coda_value == pytest.approx(REF["split_mpsrf"], rel=1e-10)


def test_psis_relative_efficiency():
    out = sp.psis(RATIOS, r_eff=REF["r_eff"])
    np.testing.assert_allclose(out.pareto_k, REF["k"], rtol=1e-8)
    np.testing.assert_allclose(out.n_eff, REF["n_eff"], rtol=1e-8)
    np.testing.assert_allclose(out.log_weights[:60], REF["lw"], rtol=1e-8)
    # the option matters: a shorter tail of the first column without it
    assert abs(sp.psis(RATIOS).pareto_k[0] / REF["k"][0] - 1) > 1e-3


def _jzs(t, n, nu, scale, low=-np.inf, high=np.inf):
    """Bayes factor of a Cauchy effect on (low, high) against none."""
    prior = stats.cauchy(scale=scale)
    root = np.sqrt(n)
    centre = t / root

    def f(d):
        return stats.nct.pdf(t, nu, d * root) * prior.pdf(d)

    cuts = [c for c in (centre - 1, centre, centre + 1) if low < c < high]
    edges = [low, *cuts, high]
    area = sum(
        integrate.quad(f, a, b, epsabs=0, epsrel=1e-10, limit=400)[0]
        for a, b in zip(edges, edges[1:])
    )
    return area / (prior.cdf(high) - prior.cdf(low)) / stats.t.pdf(t, nu)


@pytest.mark.parametrize("scale", sorted(SCALES))
@pytest.mark.parametrize("alternative", ["two-sided", "less", "greater"])
def test_ttest_is_the_integral_over_the_prior(scale, alternative):
    x = A - B
    t = x.mean() / (x.std(ddof=1) / np.sqrt(x.size))
    low, high = {
        "two-sided": (-np.inf, np.inf),
        "less": (-np.inf, 0.0),
        "greater": (0.0, np.inf),
    }[alternative]
    want = _jzs(t, x.size, x.size - 1, SCALES[scale], low, high)
    got = sp.bf_ttest(A, B, paired=True, scale=scale, alternative=alternative)
    assert got.models["log_bf"].iloc[0] == pytest.approx(np.log(want), abs=1e-7)


def test_correlation_directions_average_to_the_two_sided_factor():
    # the prior is symmetric, so each direction holds half of its mass
    kw = {"data": ATT, "scale": "wide"}
    two = sp.bf_correlation("rating", "critical", **kw).log_bf10
    one = [
        sp.bf_correlation("rating", "critical", alternative=a, **kw)
        .models["log_bf"]
        .iloc[0]
        for a in ("less", "greater")
    ]
    assert np.logaddexp(*one) - np.log(2) == pytest.approx(two, abs=1e-8)
    assert one[1] > two > one[0]  # the sample correlation is positive


@pytest.mark.parametrize(
    "alternative, interval", [("less", (-1, 0)), ("greater", (0, 1))]
)
def test_correlation_direction_is_the_interval_of_that_side(alternative, interval):
    a = sp.bf_correlation("rating", "critical", data=ATT, alternative=alternative)
    b = sp.bf_correlation("rating", "critical", data=ATT, interval=interval)
    assert a.models["log_bf"].iloc[0] == pytest.approx(
        b.models["log_bf"].iloc[0], abs=1e-10
    )


@pytest.mark.parametrize(
    "scale, number", [("medium", 2**0.5 / 4), ("wide", 0.5), ("ultrawide", 2**0.5 / 2)]
)
def test_regression_scales_and_the_full_model(scale, number):
    formula = "rating ~ complaints + privileges + learning"
    every = sp.bf_regression(formula, ATT, scale=scale).models
    full = sp.bf_regression(formula, ATT, scale=number, models="full").models
    assert len(every) == 7 and len(full) == 1
    want = every.loc["complaints + privileges + learning", "log_bf"]
    assert full["log_bf"].iloc[0] == pytest.approx(want, abs=1e-9)


@pytest.mark.parametrize(
    "option, formula, extra, name, number",
    [
        ("scale_fixed", "len ~ dose", {}, "wide", 2**0.5 / 2),
        ("scale_fixed", "len ~ dose", {}, "ultrawide", 1.0),
        ("scale_covariate", "len ~ supp + dose", {"covariates": "dose"}, "wide", 0.5),
        (
            "scale_covariate",
            "len ~ supp + dose",
            {"covariates": "dose"},
            "ultrawide",
            2**0.5 / 2,
        ),
    ],
)
def test_anova_scales(option, formula, extra, name, number):
    df = pd.DataFrame(SLEEP["tooth"])
    a = sp.bf_anova(formula, df, **{option: name}, **extra).models["log_bf"]
    b = sp.bf_anova(formula, df, **{option: number}, **extra).models["log_bf"]
    default = sp.bf_anova(formula, df, **extra).models["log_bf"]
    np.testing.assert_allclose(a, b, rtol=1e-12)
    assert np.abs(a.to_numpy() - default.to_numpy()).max() > 1e-3
