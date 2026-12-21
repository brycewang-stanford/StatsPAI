"""``sp.policy_weight_prte`` and ``sp.policy_weight_marginal`` with
``propensity=`` against Stata ``mtefe`` and R ``localIV``.

Both builders take the sample's propensity scores and return the weight
the references compute from them. The references were run as black boxes
on ``_fixtures/bayes1_mte.csv``:

* Stata 18 MP, ``mtefe`` 20190513 (``_generate_bayes1_mtefe_Stata.do``,
  ``_generate_dec22_policy_mtefe_Stata.do``): ``e(weightsprte)`` for
  ``prte(p + 0.1)`` and ``prte(p - 0.1)``, and ``e(weightsmprte1)`` to
  ``e(weightsmprte3)`` after a probit and a logit first stage, at the
  support points 0.01, ..., 0.99.
* R ``localIV`` 0.3.2 (``_generate_dec22_policy_localIV_R.R``):
  ``ace(mod, "mprte", policy = )`` for five policies, with the MTE of each
  unit at its own covariates and score.

What is compared is the weight, not the MTE: the references' own MTE
(``localIV``) or no MTE at all (``mtefe``'s weight matrices) enter, so the
comparison isolates the weight definition.

Conventions, each pinned below:

* ``mtefe`` stores masses on its support points; StatsPAI returns a
  density in ``u``. ``mtefe``'s MPRTE masses are StatsPAI's weight times
  the step (0.01) times ``n / n_support`` (``n_support`` = scores on the
  support, 396 of 400 here), its PRTE masses StatsPAI's weight divided by
  the 99 support points.
* For a logit first stage ``mtefe`` evaluates the logistic density at
  ``invlogit(u)`` in the numerator of MPRTE1 (its normalising constant
  uses the density at the index, ``mean p (1 - p)``). StatsPAI keeps
  ``f_V(F_V^{-1}(u)) = u (1 - u)``; that function passed as a callable
  ``policy`` reproduces ``mtefe``'s weights up to their normalisation.
* ``localIV`` drops the units whose score lies outside the range of its
  MTE estimate (4 of 400); with those scores left out of ``propensity``
  the observation weights reproduce ``ace()``.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.special import expit

import statspai as sp

_FIX = pathlib.Path(__file__).parent / "_fixtures"
P = pd.read_csv(_FIX / "dec22_policy_mtefe_Stata_p.csv")
W = pd.read_csv(_FIX / "dec22_policy_mtefe_Stata_w.csv")
PRTE = pd.read_csv(_FIX / "bayes1_mtefe_Stata_w.csv")
PRTE_P = pd.read_csv(_FIX / "bayes1_mtefe_Stata_p.csv")["p"].to_numpy()
LIV = json.loads((_FIX / "dec22_policy_localIV_R.json").read_text(encoding="utf-8"))
U = W["support"].to_numpy()
STEP = 0.01


def _n_support(p):
    return int(((p > U[0] - STEP / 2) & (p <= U[-1] + STEP / 2)).sum())


def test_fixtures_are_the_ones_the_generators_wrote():
    meta = (_FIX / "dec22_policy_mtefe_Stata_meta.txt").read_text(encoding="utf-8")
    assert "mtefe 20190513" in meta
    assert LIV["meta"]["localIV"] == "0.3.2"
    assert LIV["meta"]["first_stage"] == "binomial probit"
    np.testing.assert_array_equal(U, W["support_logit"].to_numpy())
    np.testing.assert_allclose(U, np.arange(1, 100) / 100, rtol=0, atol=1e-15)
    for col in ("p_probit", "p_logit"):
        p = P[col].to_numpy()
        # no score sits on a bin edge, where the convention for ties would
        # matter
        edges = np.round(U - STEP / 2, 3)
        assert np.abs(p[:, None] - edges[None, :]).min() > 1e-6


@pytest.mark.parametrize(
    "policy, col", [("index", "m1"), ("additive", "m2"), ("proportional", "m3")]
)
def test_mprte_weights_match_mtefe_probit(policy, col):
    p = P["p_probit"].to_numpy()
    w = sp.policy_weight_marginal(propensity=p, policy=policy, link="probit")
    assert w.policy_weight_info["mtefe"] == f"mprte{col[1]}"
    got = w(U) * STEP * p.size / _n_support(p)
    # observed 1e-14 relative
    np.testing.assert_allclose(
        got, W[f"{col}_probit"].to_numpy(), rtol=1e-9, atol=1e-15
    )


@pytest.mark.parametrize("policy, col", [("additive", "m2"), ("proportional", "m3")])
def test_mprte_weights_match_mtefe_logit(policy, col):
    p = P["p_logit"].to_numpy()
    w = sp.policy_weight_marginal(propensity=p, policy=policy)
    got = w(U) * STEP * p.size / _n_support(p)
    np.testing.assert_allclose(got, W[f"{col}_logit"].to_numpy(), rtol=1e-9, atol=1e-15)


def test_mtefe_logit_mprte1_uses_the_density_at_invlogit_u():
    """Pinned reference divergence: with the function mtefe evaluates,
    the normalised weights agree to 1e-9; StatsPAI's index weight uses the
    logistic density at logit(u) and differs."""
    p = P["p_logit"].to_numpy()
    ref = W["m1_logit"].to_numpy()

    def mtefe_lambda(x):
        return stats.logistic.pdf(expit(x))

    pinned = sp.policy_weight_marginal(propensity=p, policy=mtefe_lambda)(U)
    np.testing.assert_allclose(pinned / pinned.sum(), ref / ref.sum(), rtol=1e-9)
    # mtefe's normalising constant is the mean density at the index,
    # mean p (1 - p), the one StatsPAI uses
    np.testing.assert_allclose(
        ref,
        mtefe_lambda(U) * W["m2_logit"].to_numpy() / np.mean(p * (1 - p)),
        rtol=1e-9,
        atol=1e-15,
    )
    # StatsPAI's index weight is a different function of u
    ours = sp.policy_weight_marginal(propensity=p, policy="index", link="logit")(U)
    assert np.max(np.abs(ours / ours.sum() - ref / ref.sum())) > 1e-3


@pytest.mark.parametrize("shift, col", [(0.1, "w_up"), (-0.1, "w_down")])
def test_prte_weight_matches_mtefe(shift, col):
    w = sp.policy_weight_prte(shift, propensity=PRTE_P)
    assert w.policy_weight_info["kind"] == "chv_prte"
    got = w(PRTE["support"].to_numpy()) / 99
    # counts of scores in an interval over n |shift|; observed 2e-13
    np.testing.assert_allclose(got, PRTE[col].to_numpy(), rtol=1e-9, atol=1e-15)
    # the same numbers as the kernel builder with the kernel switched off
    kde = sp.policy_weight_observed_prte(PRTE_P, shift, bw_method=1e-7)
    np.testing.assert_allclose(
        w(PRTE["support"].to_numpy()), kde(PRTE["support"].to_numpy()), rtol=1e-9
    )


_LAMBDAS = {
    "additive": "additive",
    "proportional": "proportional",
    "one_minus_p": lambda q: 1.0 - q,
    "below_quarter": lambda q: (q < 0.25).astype(float),
    "index_probit": "index",
}


@pytest.mark.parametrize("name", sorted(_LAMBDAS))
def test_observation_weights_reproduce_localIV_mprte(name):
    ps = np.asarray(LIV["ps"], dtype=float)
    mte = np.array([np.nan if v is None else v for v in LIV["mte"]], dtype=float)
    ok = np.isfinite(mte)
    assert (~ok).sum() == 4
    w = sp.policy_weight_marginal(propensity=ps[ok], policy=_LAMBDAS[name])
    got = float(w.observation_weights @ mte[ok])
    # observed 3e-15 relative
    assert got == pytest.approx(LIV["ace_mprte"][name], rel=1e-9, abs=1e-12)


def test_grid_weight_and_observation_weights_describe_one_measure():
    """The grid density and the observation weights are two forms of
    lambda(p) dF_P(p) / E[lambda(P)]: on cells that tile the unit interval
    the cell masses are the observation weights summed by cell."""
    p = P["p_probit"].to_numpy()
    grid = (np.arange(50) + 0.5) / 50  # cells (k/50, (k+1)/50]
    w = sp.policy_weight_marginal(propensity=p, policy="proportional")
    masses = w(grid) * (1 / 50)
    cell = np.ceil(p * 50).astype(int) - 1
    by_cell = np.bincount(cell, weights=w.observation_weights, minlength=50)
    lam_ratio = grid[cell] / p  # lambda at the cell centre over lambda(p)
    # with lambda(u) = u evaluated at the centre, the mass of a cell is the
    # observation weights times lambda(centre) / lambda(p_i)
    expected = np.bincount(
        cell, weights=w.observation_weights * lam_ratio, minlength=50
    )
    np.testing.assert_allclose(masses, expected, rtol=1e-12, atol=1e-15)
    assert by_cell.sum() == pytest.approx(1.0, abs=1e-12)
