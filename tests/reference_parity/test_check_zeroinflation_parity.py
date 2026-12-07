"""sp.check_zeroinflation against R performance / MASS and Stata 18.

Data: 300 Poisson counts with 25% extra zeros, simulated with a fixed seed
(written to CSV for the reference runs).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import statspai as sp


def _zero_inflated() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    n = 300
    x = np.round(rng.normal(size=n), 3)
    y = rng.poisson(np.exp(0.8 + 0.4 * x)) * (rng.uniform(size=n) > 0.25)
    return pd.DataFrame({"y": y, "x": x})


def test_check_zeroinflation_poisson_matches_performance():
    d = _zero_inflated()
    out = sp.check_zeroinflation(sp.poisson("y ~ x", data=d))
    # R performance 0.16.0: check_zeroinflation(glm(y ~ x, family = poisson))
    # -> observed 106, predicted 63 (rounded); sum(dpois(0, fitted(m)))
    # = 62.7110059223355
    assert out["observed_zeros"] == 106
    assert round(out["predicted_zeros"]) == 63
    assert out["predicted_zeros"] == pytest.approx(62.7110059223355, rel=1e-8)
    assert out["ratio"] == pytest.approx(62.7110059223355 / 106, rel=1e-8)
    assert out["verdict"] == "underfitting zeros"


def test_check_zeroinflation_negbin_closed_form():
    d = _zero_inflated()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        nb2 = sp.check_zeroinflation(sp.nbreg("y ~ x", data=d))
        nb1 = sp.check_zeroinflation(sp.nbreg("y ~ x", data=d, dispersion="constant"))
    # R MASS: nb <- glm.nb(y ~ x); sum(dnbinom(0, size = nb$theta,
    #   mu = fitted(nb))) = 94.7075844452782
    assert nb2["predicted_zeros"] == pytest.approx(94.7075844452782, rel=1e-7)
    # Stata 18: nbreg y x, dispersion(constant); predict p0, pr(0);
    #   summarize p0 -> r(sum) 93.6061361258 (1e-7: Stata's ml tolerance)
    assert nb1["predicted_zeros"] == pytest.approx(93.6061361258, rel=1e-7)
    assert nb1["model"] == "NB1" and nb2["model"] == "NB2"
