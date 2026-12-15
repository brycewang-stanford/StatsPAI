"""``sp.bayes_regress`` and ``sp.bayes_ordered_treatment`` against Stata 18.

Same data and priors as the ``bayes:`` / ``bayesmh`` runs of
``_fixtures/_generate_bayes_extensions_stata.do``. Both sides are Markov
chains, so means are compared in combined Monte Carlo standard errors (four),
standard deviations within 6 percent. The ordered-treatment likelihood has no
Monte Carlo error and is evaluated at Stata's maximum likelihood estimates.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
K = dict(draws=10_000, burnin=500, seed=11)


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "bayes_extensions_data.csv")


@pytest.fixture(scope="module")
def stata():
    text = (FIX / "bayes_extensions_stata.csv").read_text(encoding="utf-8")
    rows = {}
    for line in text.splitlines()[2:]:  # header and version
        name, *num = line.rsplit(",", 3)  # /corr(e.d,e.yo) holds a comma
        model, parameter = name.split(",", 1)
        rows[model, parameter] = [float(v) if v.strip() else np.nan for v in num]
    return pd.DataFrame.from_dict(rows, orient="index", columns=["mean", "sd", "mcse"])


CASES = {
    "t_dof": (
        "y ~ x + z",
        dict(
            model="t",
            dof="estimate",
            dof_prior="exponential(mean=25)",
            prior_var=100.0,
            sigma2_prior=(3, 3),
        ),
        {"y:x": "x", "y:z": "z", "y:_cons": "Intercept", "var": "sigma2", "df": "dof"},
    ),
    "normal_priors": (
        "y ~ x + z",
        dict(
            coef_prior={
                "x": "laplace(0, 0.3)",
                "z": "cauchy(0, 0.2)",
                "Intercept": "normal(0, var=25)",
            },
            sigma2_prior=(2, 2),
        ),
        {"y:x": "x", "y:z": "z", "y:_cons": "Intercept", "sigma2": "sigma2"},
    ),
    "logit_priors": (
        "b ~ x",
        dict(
            model="logit",
            # Stata writes the squared scale: t(0, .25, 3)
            coef_prior={"x": "t(3, 0, 0.5)", "Intercept": "flat"},
        ),
        {"b:x": "x", "b:_cons": "Intercept"},
    ),
    "poisson_priors": (
        "c ~ x + z",
        dict(
            model="poisson",
            coef_prior={"*": "laplace(0, 0.1)", "Intercept": "normal(0, var=4)"},
        ),
        {"c:x": "x", "c:z": "z", "c:_cons": "Intercept"},
    ),
    "ologit_cuts": (
        "yo ~ x",
        dict(
            model="ologit",
            prior_var=4.0,
            cut_prior={"cut1": "normal(0, sd=1)", "cut2": "normal(1, sd=0.5)"},
        ),
        {"yo:x": "x", "cut1": "cut1", "cut2": "cut2"},
    ),
    "variance_exp": (
        "y ~ x",
        dict(
            variance="z",
            variance_prior="normal(0, sd=1)",
            prior_var=100.0,
            sigma2_prior=(2, 2),
        ),
        {"y:x": "x", "y:_cons": "Intercept", "g": "lnsigma2:z", "s2": "sigma2"},
    ),
}


@pytest.mark.parametrize("case", CASES)
def test_posterior_matches_stata(data, stata, case):
    formula, kw, names = CASES[case]
    fit = sp.bayes_regress(formula, data, **kw, **K)
    ours, ref = (
        fit.table.loc[list(names.values())],
        stata.loc[[(case, n) for n in names]],
    )
    gap = ours["mean"].to_numpy() - ref["mean"].to_numpy()
    z = gap / np.hypot(ours["mcse"].to_numpy(), ref["mcse"].to_numpy())
    assert np.abs(z).max() < 4.0, z.round(2)
    ratio = ours["sd"].to_numpy() / ref["sd"].to_numpy()
    # the degrees of freedom have a long right tail
    tol = np.where(np.array(list(names)) == "df", 0.12, 0.06)
    assert (np.abs(ratio - 1) < tol).all(), ratio.round(3)


@pytest.mark.parametrize("command", ["eoprobit", "eregress"])
def test_ordered_treatment_likelihood_at_stata_estimates(data, stata, command):
    """Log likelihood of every Stata maximum, and Stata's maximum is ours."""
    s = {p: v for (m, p), v in stata["mean"].items() if m == command}
    ordered = command == "eoprobit"
    eq = "yo" if ordered else "ys"
    fit = sp.bayes_ordered_treatment(
        f"{eq} ~ x",
        "d ~ x + z",
        data,
        outcome_model="ordered" if ordered else "normal",
        draws=20,
        burnin=0,
        seed=1,
    )
    at = {
        f"{eq}:x": s[f"{eq}:x"],
        f"{eq}:d[1]": s[f"{eq}:1.d"],
        f"{eq}:d[2]": s[f"{eq}:2.d"],
        "d:x": s["d:x"],
        "d:z": s["d:z"],
        "d:cut1": s["/d:cut1"],
        "d:cut2": s["/d:cut2"],
        "rho": s[f"/corr(e.d,e.{eq})"],
    }
    if ordered:
        at.update({"yo:cut1": s["/yo:cut1"], "yo:cut2": s["/yo:cut2"]})
    else:
        at.update({"ys:Intercept": s["ys:_cons"], "sigma2": s["/var(e.ys)"]})
    assert set(at) == set(fit.draws.columns)
    theta = np.array([at[c] for c in fit.draws.columns])

    def loglik(v):
        fit.draws.iloc[0] = v
        return float(fit.log_lik(index=[0]).sum())

    assert loglik(theta) == pytest.approx(s["ll"], abs=2e-8)
    for j in range(theta.size):
        step = np.zeros(theta.size)
        step[j] = 1e-3
        up, down = loglik(theta + step), loglik(theta - step)
        # the gradient vanishes there (Stata stops at a scaled gradient of 1e-5)
        assert abs(up - down) / 2e-3 < 1e-3
        assert max(up, down) < s["ll"]
