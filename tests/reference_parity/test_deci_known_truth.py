"""``sp.deci`` against known truths (needs PyTorch; no R or Stata reference).

DECI fits a neural additive-noise model and a posterior over graphs by
stochastic gradient steps. Its reference implementation is Python only
(Microsoft's ``causica``), there is no R or Stata implementation, and the
training is random by construction, so the evidence is recovery of a
structural model whose answers are known in closed form:

    a ~ U(-2, 2)
    b = sin(1.5 a) + 0.7 e_b
    c = b^2 + 0.6 a + 0.4 e_c

* the graph is ``a -> b``, ``a -> c``, ``b -> c`` and nothing else (the
  mechanisms are nonlinear, so the direction of every edge is identified);
* the noise standard deviations are 0.7 and 0.4;
* ``E[c | do(b = 1)] - E[c | do(b = 0)] = 1^2 - 0^2 = 1``, the same for
  ``do(b = -1)``, and 4 for ``do(b = 2)``: the effect is even and not
  linear in the dose, which a linear model on the same graph cannot return;
* an intervention on ``b`` leaves its cause ``a`` where it was.

Tolerances are those of one training run at 700 observations and are
stated at each assertion; the seed is fixed, the result is the same on
repeated runs on one machine and may move in the last digits across
BLAS / PyTorch builds, which the tolerances absorb.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import statspai as sp

pytest.importorskip("torch")


@pytest.fixture(scope="module")
def fit():
    rng = np.random.default_rng(3)
    n = 700
    # the noise of b is wide enough for every value of b to occur with
    # every value of a
    a = rng.uniform(-2, 2, n)
    b = np.sin(1.5 * a) + 0.7 * rng.normal(size=n)
    c = b**2 + 0.6 * a + 0.4 * rng.normal(size=n)
    # columns in reverse causal order, so the answer is not the input order
    return sp.deci(pd.DataFrame({"c": c, "b": b, "a": a}), steps=200, n_starts=1)


def test_graph_is_the_structural_one(fit):
    assert {e[:2] for e in fit.edges} == {("a", "b"), ("a", "c"), ("b", "c")}
    # the augmented Lagrangian has driven the cycle penalty to zero
    assert fit.model_info["h_value"] <= 1e-3
    P = fit.edge_probability.to_numpy()
    # one choice per pair: the two directions' probabilities sum to at most 1
    assert np.all(P + P.T <= 1 + 1e-6)


def test_noise_scales(fit):
    # 10% of the true value: the sampling error of a standard deviation at
    # n = 700 is 2.7%, the rest is the network's fit of the mean
    assert fit.noise_sd["b"] == pytest.approx(0.7, rel=0.10)
    assert fit.noise_sd["c"] == pytest.approx(0.4, rel=0.10)


def test_interventional_effects(fit):
    # E[c | do(b)] = b^2 + 0.6 E[a] = b^2. Tolerance 0.25 on a truth of 1
    # (and 0.8 on 4, where b = 2 is beyond the 95th percentile of the
    # data): Monte Carlo over 1,000 draws of noise with SD 0.7 gives 0.03,
    # the rest is extrapolation error of the fitted mean function.
    assert fit.average_effect("c", "b") == pytest.approx(1.0, abs=0.25)
    assert fit.average_effect("c", "b", treated=2.0) == pytest.approx(4.0, abs=0.8)
    # the effect is even in the dose: do(b = -1) also raises c by 1
    assert fit.average_effect("c", "b", treated=-1.0) == pytest.approx(1.0, abs=0.25)
    # b does not cause a: exactly no effect, whatever the noise
    assert fit.average_effect("a", "b") == pytest.approx(0.0, abs=1e-6)
    draw = fit.interventional({"b": 0.5}, n=50, seed=1)
    assert draw["b"].to_numpy() == pytest.approx(0.5, abs=1e-6)
