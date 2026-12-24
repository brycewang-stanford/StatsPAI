"""Where ``sp.inla`` and R-INLA 25.10.19 differ, which one is right.

Both programs approximate. At fixed hyperparameters their Gaussian
approximation is the same one, and so is the posterior of the hyperparameters;
the gaps of 1 to 3 percent of a posterior sd in ``test_inla_parity.py`` arise
in the step after it. The referee is importance sampling of the exact joint
density (``_generate_parts_m2_inla_exact.py``, and again here on other draws),
which uses no Laplace approximation. ``sp.inla`` is on its side.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import special
from scipy.stats import qmc

import statspai.mcmc.nested_laplace as nested_laplace
from statspai.mcmc._nested_laplace import Explorer, HyperGrid, latent_marginals

from .test_inla_parity import _fit

FIX = Path(__file__).parent / "_fixtures"
MODELS = ["A", "B", "D", "E"]
RNAME = {"simplified": "simplified.laplace"}


@pytest.fixture(scope="module")
def ref():
    return json.loads((FIX / "parts_m2_inla_R.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def coarse():
    return json.loads((FIX / "inla_R.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def exact():
    return json.loads((FIX / "parts_m2_inla_exact.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def data():
    return pd.read_csv(FIX / "inla_data.csv")


@pytest.fixture(scope="module")
def explorers(data):
    """The assembled models, taken from a call of sp.inla."""
    made = {}

    class Keep(Explorer):
        def __init__(self, model):
            super().__init__(model)
            made["last"] = self

    old, nested_laplace.Explorer = nested_laplace.Explorer, Keep
    try:
        for name in MODELS:
            _fit(data, name, integration="eb")
            made[name] = made.pop("last")
    finally:
        nested_laplace.Explorer = old
    return made


def _conditional(ex, theta, strategy):
    """Means and sds of the whole field given ``theta``."""
    d = len(theta)
    one = np.ones(d)
    hg = HyperGrid(
        theta[None], np.zeros(1), np.ones(1), theta, np.eye(d), one, one, 0.0, "eb"
    )
    m = latent_marginals(ex, hg, strategy, np.arange(ex.model.p)).marginals
    return m.mean, m.sd


def _importance(ex, theta, seed, log2n=16, nu=30.0):
    """Exact means and sds of the field given ``theta``."""
    m, ap = ex.model, ex.approx(theta)
    u = np.clip(qmc.Sobol(m.p + 1, seed=seed).random_base2(log2n), 1e-15, 1 - 1e-15)
    e = ap.constrain(ap.factor.scale_normal(special.ndtri(u[:, 1:])))
    e *= np.sqrt(nu / (2 * special.gammaincinv(nu / 2, u[:, 0])))[:, None]
    A = m.A.toarray() if hasattr(m.A, "toarray") else m.A
    _, d2, d3 = m.lik.derivs(ap.eta, theta)
    v = np.einsum("ij,ji->i", A, ap.cov_times(A.T))
    x = ap.mean + 0.5 * ap.cov_times(A.T @ (d3 * v)) + e
    Q, de = m.precision(theta), e @ A.T
    quad = ((e @ Q) * e).sum(axis=1) - (de * de) @ d2
    dim = m.p - (0 if m.C is None else len(m.C))
    lw = np.array([m.lik.logp(eta, theta).sum() for eta in m.offset + x @ A.T])
    lw += -0.5 * ((x @ Q) * x).sum(axis=1) + 0.5 * (nu + dim) * np.log1p(quad / nu)
    w = np.exp(lw - lw.max())
    w /= w.sum()
    mean = w @ x
    return mean, np.sqrt(w @ (x - mean) ** 2)


@pytest.mark.parametrize("name", MODELS)
def test_gaussian_approximation_is_the_same(ref, explorers, name):
    ex = explorers[name]
    for r in ref[name]["gaussian"]:
        theta, field = np.atleast_1d(r["theta"]).astype(float), np.array(r["field"])
        mean, sd = _conditional(ex, theta, "gaussian")
        assert np.abs(sd / field[:, 1] - 1).max() < 1e-5
        gap = np.abs(mean - field[:, 0]) / sd
        assert gap.max() < 1e-5
        # what is left is R-INLA's stopping rule: the score of the field is
        # zero at our mode and not at its
        m = ex.model
        Q = m.precision(theta)

        def score(x):
            g = m.At @ m.lik.derivs(m.offset + m.A @ x, theta)[0] - Q @ x
            return np.linalg.norm(g if m.C is None else g - m.C.T @ (m.C @ g))

        assert score(mean) < 1e-6
        assert score(field[:, 0]) > 100 * score(mean)


@pytest.mark.parametrize("name", MODELS)
def test_posterior_of_the_hyperparameters_is_the_same(ref, explorers, name):
    # the constant of an intrinsic effect differs, so ratios are compared;
    # 1e-7 of the log marginal likelihood
    a, b = ref[name]["gaussian"]
    ours = [
        (lambda ap: ap.log_joint - ap.log_norm)(
            explorers[name].approx(np.atleast_1d(r["theta"]).astype(float))
        )
        for r in (a, b)
    ]
    assert ours[1] - ours[0] == pytest.approx(
        b["mlik"] - a["mlik"], abs=1e-7 * abs(a["mlik"])
    )


@pytest.mark.parametrize("name", MODELS)
def test_exact_marginals_given_the_hyperparameters(ref, explorers, name):
    ex = explorers[name]
    theta = np.atleast_1d(ref[name]["gaussian"][0]["theta"]).astype(float)
    draws = np.array([_importance(ex, theta, seed=s) for s in range(8)])
    mean, sd = draws.mean(axis=0)
    gap = {}
    for st in ("simplified", "laplace"):
        r = np.array(ref[name][RNAME.get(st, st)][0]["field"])
        for who, (m, s) in (("sp", _conditional(ex, theta, st)), ("R", r[:, :2].T)):
            gap[who, st] = np.abs((m - mean) / sd).max(), np.abs(s / sd - 1).max()
    # our simplified Laplace has the exact means, R-INLA's is up to 0.067 sd off
    assert gap["sp", "simplified"][0] < 0.007
    assert gap["R", "simplified"][0] > 2 * gap["sp", "simplified"][0]
    # and our full Laplace has the exact sds, R-INLA's are 0.5 to 1.5% too small
    assert gap["sp", "laplace"][1] < 0.004
    assert gap["R", "laplace"][1] > 1.5 * gap["sp", "laplace"][1]


@pytest.mark.parametrize("name", MODELS)
def test_exact_posterior_of_the_field(ref, coarse, exact, data, name):
    e = exact[name]
    mean, sd = np.array(e["mean"]), np.array(e["sd"])
    assert max(e["mc_mean"], e["mc_sd"]) < 0.006

    def gaps(m, s):
        return np.abs((m - mean) / sd).max(), np.abs(s / sd - 1).max()

    def stack(r):
        return np.vstack([np.array(r["fixed"])] + [np.array(z) for z in r["random"]])

    f = _fit(data, name)
    t = pd.concat([f.table, *f.effects.values()])
    own = gaps(t["mean"].to_numpy(), t["sd"].to_numpy())
    r = stack(coarse[name]["simplified.laplace"])
    theirs = gaps(r[:, 0], r[:, 1])
    assert own[0] < 0.012 and own[1] < 0.02
    assert theirs[0] > 2 * own[0] and theirs[1] > 1.3 * own[1]
    # the default run of R-INLA, and one on a finer and wider grid
    f = _fit(data, name, strategy="laplace")
    k = len(f.table)
    m, s = f.table["mean"].to_numpy(), f.table["sd"].to_numpy()
    ours = np.abs(s / sd[:k] - 1).max()
    assert np.abs((m - mean[:k]) / sd[:k]).max() < 0.008 and ours < 0.006
    for r in (stack(coarse[name]["laplace"]), np.array(ref[name]["fine"]["field"])):
        assert np.abs(r[:k, 1] / sd[:k] - 1).max() > 1.5 * ours
    assert f.log_marginal_likelihood == pytest.approx(e["log_ml"], abs=0.06)
