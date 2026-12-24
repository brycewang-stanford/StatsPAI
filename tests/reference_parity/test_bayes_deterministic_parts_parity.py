"""The parts of the samplers that carry no Monte Carlo error, against R.

``bayes_mvn``, ``bayes_heckman``, ``bayes_recurrent``, ``bayes_garch``,
``bayes_gam``, ``bayes_apc``, ``bayes_regress``, ``bayes_dfm`` and
``bayes_vecm`` are compared with other samplers up to simulation error
elsewhere. Here their likelihoods and conditional posterior moments are
evaluated at stated parameters and equal R's to rounding, and the ANOVA Bayes
factors, simulated in ``BayesFactor``, equal their integrals over the ``g``'s
computed in R by cubature (``_fixtures/_generate_bayes_deterministic_R.R``).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import statspai as sp

FIX = Path(__file__).parent / "_fixtures"
REF = json.loads((FIX / "bayes_deterministic_R.json").read_text(encoding="utf-8"))
SHORT = dict(draws=60, burnin=60, seed=1)


def _fit(name, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the chain is only a vehicle here
        return getattr(sp, name)(*args, **{**SHORT, **kw})


def _same(got, want, rtol=1e-10):
    np.testing.assert_allclose(got, np.asarray(want, dtype=float), rtol=rtol)


def _at(fit, values):
    """The result with its first draw replaced by the stated parameters."""
    for name, value in values.items():
        fit.draws.iloc[0, fit.draws.columns.get_loc(name)] = value
    return fit


def test_repeated_measures_likelihood():
    wide = pd.read_csv(FIX / "bayes_mvn_data.csv")
    d = wide.melt(["id", "x"], ["y1", "y2", "y3"], "k", "y")
    d["t"] = d["k"].str[1].astype(int) - 1
    fit, ref = _fit("bayes_mvn", "y ~ t + x", d, id="id", time="t"), REF["mvn"]
    values = dict(zip(["Intercept", "t", "x"], ref["b"]))
    values.update(
        {f"Sigma[{i},{j}]": ref["S"][i][j] for i in range(3) for j in range(i, 3)}
    )
    _same(_at(fit, values).log_lik(index=[0])[0], ref["loglik"])


def test_sample_selection_likelihood():
    d, ref = pd.read_csv(FIX / "bayes_heckman_data.csv"), REF["heckman"]
    fit = _fit("bayes_heckman", "y ~ x", d, select="s ~ x + z")
    names = ["Intercept", "x", "select:Intercept", "select:x", "select:z"]
    values = dict(zip(names, ref["b"] + ref["g"]), sigma=ref["sigma"], rho=ref["rho"])
    _same(_at(fit, values).log_lik(index=[0])[0], ref["loglik"])


def test_recurrent_events_likelihood():
    d, ref = pd.read_csv(FIX / "bayes_recurrent_data.csv"), REF["recurrent"]
    fit = _fit("bayes_recurrent", "stop + event ~ x", d, id="id", entry="start")
    lik = fit._parts["lik"]
    _same(lik.logp(np.array(ref["eta"]), np.log([ref["shape"]])), ref["loglik"])


def test_garch_likelihood():
    y = pd.read_csv(FIX / "bayes_garch_dem2gbp.csv")["y"].to_numpy()
    fit = _fit(
        "bayes_garch", y, p=1, q=1, mean=False, dist="t", presample="zero"
    )  # fmt: skip
    theta = np.array(REF["garch"]["theta"])
    _same(fit._model.log_likelihood(theta), REF["garch"]["loglik"])


@pytest.mark.parametrize("family, y", [("poisson", "y"), ("binomial", "b")])
def test_additive_model_likelihood(family, y):
    raw = json.loads((FIX / "bayes_gam_data.json").read_text(encoding="utf-8"))
    d = pd.DataFrame({k: raw[k] for k in ("x", "z", "y", "b")})
    fit = _fit("bayes_gam", f"{y} ~ z + s(x, k=8)", d, family=family)
    eta = np.array(REF["gam"]["eta"])
    _same(fit._parts.lik.logp(eta, fit._theta[0]), REF["gam"][family])


def test_age_period_cohort_likelihood():
    raw = json.loads((FIX / "bayes_apc_R.json").read_text(encoding="utf-8"))
    fit = _fit(
        "bayes_apc", pd.DataFrame(raw["data"]), "y", "a", "p", exposure="n"
    )  # fmt: skip
    _, _, _, lik, theta = fit._rates
    _same(lik.logp(np.array(REF["apc"]["eta"]), theta[0]), REF["apc"]["loglik"])


def test_regression_likelihood_with_t_errors():
    ref = REF["regress"]
    d = pd.DataFrame({"y": ref["y"], "x": ref["x"]})
    fit = _fit("bayes_regress", "y ~ x", d, model="t", dof=ref["df"])
    _same(fit._model.log_lik(np.array([*ref["b"], ref["s2"]])), ref["loglik"])


class _NoNoise:
    """A generator whose normal draws are zero: a draw is then the mean."""

    def __init__(self):
        self._rng = np.random.default_rng(0)
        self.silent = True

    def standard_normal(self, size=None):
        if self.silent:
            return np.zeros(size)
        return self._rng.standard_normal(size)

    def __getattr__(self, name):
        return getattr(self._rng, name)


def test_factor_model_smoothed_factors():
    """KFAS's smoothed state: the mean of the block draw of the factors,
    with a missing entry and a missing date."""
    from statspai.timeseries.bayes_factor_model import FactorSampler

    ref = REF["dfm"]
    Y = np.array(ref["Y"], dtype=float)
    assert np.isnan(Y).sum() == 6
    pair = (0.0, 1.0)
    sampler = FactorSampler(
        Y, 2, 2, loading_prior=pair, coef_prior=pair, idio_prior=(1.0, 1.0),
        factor_prior=(1.0, 1.0), initial_var=None,
    )  # fmt: skip
    f = sampler.factors(
        _NoNoise(),
        np.array(ref["Lam"]),
        np.array([ref["P1"], ref["P2"]]),
        np.array(ref["s2"]),
        np.array(ref["q2"]),
    )
    np.testing.assert_allclose(f, ref["zero"], rtol=1e-8, atol=1e-12)


def test_cointegration_conditional_means():
    """The conditional means of the loadings with the short run, and of the
    space given the loadings, from the full Kronecker systems in R."""
    from statspai.timeseries._bayes_vecm_core import kls_sweep

    ref = {k: np.array(v, dtype=float) for k, v in REF["vecm"].items()}
    prior = {
        "P_inv": np.eye(3),
        "nu": float(ref["nu"]),
        "g_prec": float(ref["g_prec"]),
        "df": 5.0,
        "S0": np.eye(3),
    }
    beta, alpha, gamma, _ = kls_sweep(
        _NoNoise(), ref["dY"], ref["L"], ref["Z"], ref["beta"].reshape(3, 1),
        ref["Sigma"], prior,
    )  # fmt: skip
    np.testing.assert_allclose(gamma, ref["Gamma"], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(alpha @ beta.T, ref["Pi"], rtol=1e-8, atol=1e-10)


def test_anova_bayes_factors_are_the_integrals():
    raw = json.loads((FIX / "bayes_factor_tests.json").read_text(encoding="utf-8"))
    df, ref = pd.DataFrame(raw["tooth"]), REF["anova"]
    got = sp.bf_anova("len ~ supp + dose", df).models["log_bf"]
    want = [ref["supp"], ref["dose"], ref["both"]]
    _same(got.to_numpy(), want, rtol=1e-6)
    slope = sp.bf_anova("len ~ supp + dose", df, covariates="dose", models="full")
    _same(slope.models["log_bf"].iloc[0], ref["covariate"], rtol=1e-6)
